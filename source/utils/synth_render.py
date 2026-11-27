"""Drawing for synthetic OCR data: font bank, text-line masks, backgrounds, light degradations.

Only Pillow + numpy + fontTools are used. Text is shaped by Pillow's raqm/HarfBuzz layout, which is what makes
Bengali conjuncts form; `bengali_shaping_available()` reports whether this Pillow build has it.

Fonts are validated up front with fontTools:
  * a font must contain every code point of the text it is asked to draw, otherwise the image would show
    "tofu" boxes while the label names real letters (a silent label error), and
  * a Bengali font should carry Bengali shaping tables (GSUB script 'bng2'/'beng'); without them conjuncts and
    vowel signs are not composed. Legacy ANSI fonts such as SutonnyMJ have no Bengali code points and are
    rejected by the first rule.
"""
import hashlib
import io
import math
import re
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, features

from source.constants.ocr_constants import FONT_EXTENSIONS, GSUB_BENGALI_TAGS, HASANTA, NUKTA, ZWJ, ZWNJ
from source.utils.synth_text import (
    BN_CONSONANTS,
    BN_DIGITS,
    BN_INDEPENDENT_VOWELS,
    BN_MODIFIERS,
    BN_VOWEL_SIGNS,
)
from source.utils.text.unicode_text import is_bengali

# Code points a Bengali font must carry to be used for Bengali text (everything the grapheme generator emits).
BN_CORE = {ord(c) for c in BN_CONSONANTS + BN_VOWEL_SIGNS + BN_INDEPENDENT_VOWELS + BN_MODIFIERS + BN_DIGITS
           + [HASANTA, NUKTA]}
ASCII_CORE = set(range(0x21, 0x7F))
_NO_GLYPH_NEEDED = {ord(ZWJ), ord(ZWNJ)}  # joiners are control characters, fonts usually have no glyph for them


def bengali_shaping_available():
    return bool(features.check("raqm") and features.check("harfbuzz"))


# Words that only name a weight/width/style variant of a family ("NotoSansBengali_SemiCondensed-ExtraBold").
_STYLE_WORDS = {"regular", "bold", "italic", "light", "medium", "thin", "black", "semi", "extra", "demi", "book",
                "heavy", "narrow", "condensed", "oblique", "normal", "variablefont", "wdth", "wght", "ultra", "unicode"}


def family_of(stem):
    """Family key of a font file name: style words removed, case and separators ignored.
    'NotoSansBengali_SemiCondensed-ExtraBold' -> 'notosansbengali', 'Atma Light' -> 'atma'."""
    tokens = []
    for chunk in re.split(r"[-_\s,]+", stem):
        tokens += re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", chunk)
    kept = [t.lower() for t in tokens if t.lower() not in _STYLE_WORDS]
    return "".join(kept) or stem.lower()


class FontInfo:
    def __init__(self, path, cmap, has_bn, has_latin, shaping, note=""):
        self.path = str(path)
        self.name = Path(path).stem
        self.family = family_of(self.name)
        self.cmap = cmap
        self.has_bn = has_bn        # carries every code point in BN_CORE AND draws them as distinct, non-blank glyphs
        self.has_latin = has_latin  # TRUSTED Latin: printable ASCII present and the font is known to draw real Latin
        self.shaping = shaping      # has a Bengali GSUB script
        self.note = note
        self.bn_ok = False          # set by scan_fonts: usable for Bengali text under the active policy


def _bengali_renders(path):
    """True if the font really draws the Bengali consonants: no blank glyphs and (almost) all shapes distinct."""
    font = ImageFont.truetype(str(path), 40)
    shapes, blank = set(), 0
    for c in BN_CONSONANTS:
        m = Image.new("L", (140, 140), 0)
        ImageDraw.Draw(m).text((20, 20), c, font=font, fill=255)
        if m.getbbox() is None:
            blank += 1
        else:
            shapes.add(m.tobytes())
    return blank <= 1 and len(shapes) >= 26


def inspect_font(path, trusted_latin=False):
    """FontInfo for one file, or raises (any exception means 'unusable').

    Latin is only trusted for fonts that ALSO carry real Unicode Bengali, or that sit in synth.latin_fonts_dir. Legacy
    ANSI/Bijoy fonts (SutonnyMJ and its many relatives) put Bengali-shaped glyphs on the ASCII codes: using one for
    "Hello 2024" would draw Bengali letters under an English label.
    """
    tt = TTFont(str(path), lazy=True, fontNumber=0)
    cmap = set((tt.getBestCmap() or {}).keys())
    if not cmap:
        raise ValueError("no Unicode cmap")
    shaping = False
    if "GSUB" in tt:
        tags = {r.ScriptTag for r in tt["GSUB"].table.ScriptList.ScriptRecord}
        shaping = bool(tags & set(GSUB_BENGALI_TAGS))
    tt.close()
    ImageFont.truetype(str(path), 32)  # Pillow must be able to open it as well
    has_bn, note = BN_CORE <= cmap, ""
    if has_bn and not _bengali_renders(path):
        has_bn, note = False, "Bengali code points are present but the glyphs render blank or identical"
    ascii_ok = ASCII_CORE <= cmap
    return FontInfo(path, cmap, has_bn, ascii_ok and (has_bn or trusted_latin), shaping, note)


def scan_fonts(fonts_dir, require_shaping, latin_dir=None, exclude=(), dedupe=True):
    """Returns (usable FontInfo list, rejected [(path, reason)], skipped [path]).

    fonts_dir   Bengali (and Latin-capable Unicode Bengali) fonts. Subfolders are searched; hidden folders (.git) are not.
    latin_dir   optional folder of plain Latin fonts; trusted for Latin text only.
    exclude     case-insensitive name fragments to drop (decorative fonts you do not want).
    dedupe      keep one copy of byte-identical files so a duplicated font is not over-sampled.
    """
    good, rejected, skipped, seen = [], [], [], {}
    excl = [e.lower() for e in exclude]
    for root_dir, trusted in ((fonts_dir, False), (latin_dir, True)):
        if not root_dir or not Path(root_dir).is_dir():
            continue
        root = Path(root_dir)
        for f in sorted(p for p in root.rglob("*") if p.is_file()
                        and not any(part.startswith(".") for part in p.relative_to(root).parts)):
            if f.suffix.lower() == ".ttc":
                skipped.append(f)
                continue
            if f.suffix.lower() not in FONT_EXTENSIONS:
                continue
            if any(e in f.stem.lower() for e in excl):
                rejected.append((f, "excluded by synth.exclude_fonts"))
                continue
            digest = hashlib.md5(f.read_bytes()).hexdigest() if dedupe else None
            if digest in seen:
                rejected.append((f, f"byte-identical to {seen[digest]} (kept once)"))
                continue
            try:
                info = inspect_font(f, trusted)
            except Exception as e:  # noqa: BLE001 - any parsing failure just means "not usable"
                rejected.append((f, f"cannot be opened ({type(e).__name__}: {e})"))
                continue
            info.bn_ok = info.has_bn and (info.shaping or not require_shaping)
            if not (info.bn_ok or info.has_latin):
                if info.note:
                    why = info.note
                elif info.has_bn and not info.shaping:
                    why = "has Bengali glyphs but no Bengali shaping table (conjuncts would not form); " \
                          "set synth.require_shaping: false to allow it"
                else:
                    why = ("no Unicode Bengali code points: probably a legacy ANSI/Bijoy font whose ASCII codes draw "
                           "Bengali shapes, so it is not used even for English (put real Latin fonts in latin_fonts_dir)")
                rejected.append((f, why))
                continue
            good.append(info)
            if digest:
                seen[digest] = f.name  # only a font that was KEPT claims its content (a rejected copy must not hide a good one)
    return good, rejected, skipped


def _run_class(c):
    if is_bengali(c) or c in (ZWJ, ZWNJ, "।", "॥"):
        return "bn"
    if c.isalpha():
        return "latin"
    return None


def split_runs(text):
    """Split a line into script runs [(text, 'bn'|'latin')]. Spaces, digits and punctuation join their neighbour."""
    classes = [_run_class(c) for c in text]
    first = next((k for k in classes if k), "latin")
    cur = first
    for i, k in enumerate(classes):
        if k is None:
            classes[i] = cur
        else:
            cur = k
    runs = []
    for c, k in zip(text, classes):
        if runs and runs[-1][1] == k:
            runs[-1][0] += c
        else:
            runs.append([c, k])
    return [(t, k) for t, k in runs]


class FontBank:
    def __init__(self, fonts_dir, require_shaping, latin_dir=None, exclude=(), dedupe=True):
        self.fonts, self.rejected, self.skipped = scan_fonts(fonts_dir, require_shaping, latin_dir, exclude, dedupe)
        self._pil = {}

    @classmethod
    def from_cfg(cls, cfg):
        """Build from the synth config section (paths are workspace-relative)."""
        from source.utils.common import abs_path
        latin = abs_path(cfg["latin_fonts_dir"]) if cfg.get("latin_fonts_dir") else None
        return cls(abs_path(cfg["fonts_dir"]), cfg["require_shaping"], latin, cfg.get("exclude_fonts") or (),
                   cfg.get("dedupe_fonts", True))

    def pil(self, info, size):
        key = (info.path, size)
        if key not in self._pil:
            self._pil[key] = ImageFont.truetype(info.path, size)
        return self._pil[key]

    @staticmethod
    def pick(fonts, rng):
        """Random font with every FAMILY equally likely, then a random member of it. Without this a family shipped as
        100 weight/width files (Noto) would supply most of the images."""
        by_family = {}
        for f in fonts:
            by_family.setdefault(f.family, []).append(f)
        return rng.choice(by_family[rng.choice(sorted(by_family))])

    def pick_any(self, rng):
        return self.pick(self.fonts, rng)

    def covering(self, text):
        """Fonts that carry every code point of `text` (and are Bengali-capable if the text has Bengali)."""
        need = {ord(c) for c in text} - _NO_GLYPH_NEEDED
        need_bn = any(is_bengali(c) for c in text)
        return [f for f in self.fonts if need <= f.cmap and (f.bn_ok or not need_bn)]

    def plan(self, text, rng, prefer=None):
        """[(run_text, FontInfo)] covering `text`, or None if no font combination can draw it.

        One font for the whole line when possible (this is what most real documents look like); otherwise one
        font per script run, as an application's font fallback would do.
        """
        whole = self.covering(text)
        if whole:
            return [(text, prefer if prefer in whole else self.pick(whole, rng))]
        plan = []
        for run, _ in split_runs(text):
            cands = self.covering(run)
            if not cands:
                return None
            plan.append((run, self.pick(cands, rng)))
        return plan


# ---------------------------------------------------------------------------------------- text-line mask
def _draw_plan(draw, plan, bank, size, x, base_y):
    """Draw a font plan [(run, FontInfo)] left to right from (x, base_y); returns the x after the last run."""
    for run, info in plan:
        f = bank.pil(info, size)
        draw.text((x, base_y), run, font=f, fill=255, anchor="ls")
        x += f.getlength(run)
    return x


def _clipped(box, width, height):
    return box[0] <= 0 or box[1] <= 0 or box[2] >= width or box[3] >= height


def draw_mask(plan, bank, size):
    """Render a planned line to an 'L' ink mask cropped tight to the ink.

    Returns (mask, baseline_offset) where baseline_offset is the distance from the mask's top edge to the
    text baseline, or None if the line is empty or clipped by the drawing canvas (rejected by the caller).
    """
    total = sum(bank.pil(info, size).getlength(run) for run, info in plan)
    margin = size
    width, height, base_y = int(total + 2 * margin) + 2, int(3 * size), int(2 * size)
    mask = Image.new("L", (width, height), 0)
    _draw_plan(ImageDraw.Draw(mask), plan, bank, size, float(margin), base_y)
    box = mask.getbbox()
    if box is None or _clipped(box, width, height):
        return None
    return mask.crop(box), base_y - box[1]


def draw_word_line(tokens, bank, size, rng, prefer=None):
    """Render a line token by token and keep the tight ink box of every token.

    tokens: [(text, gap_before)] with gap_before "space" or "tight" (see synth_text.tokenize).
    Returns (mask, baseline_offset, boxes) or None, where boxes[i] = (x0, y0, x1, y1) is the tight INK box of token i in
    the coordinates of the returned cropped mask. Because the box comes from the rendered pixels, it includes the
    headline (matra) and every mark below the baseline.
    """
    plans = []
    for text, _ in tokens:
        plan = bank.plan(text, rng, prefer)
        if plan is None:
            return None
        plans.append(plan)
    space = bank.pil(plans[0][0][1], size).getlength(" ") or size * 0.3
    margin, base_y = size, int(2 * size)
    xs, x = [], float(margin)
    for i, (plan, (_, gap)) in enumerate(zip(plans, tokens)):
        if i:
            x += space * rng.uniform(1.0, 1.6) if gap == "space" else size * rng.uniform(0.0, 0.08)
        xs.append(x)
        x += sum(bank.pil(info, size).getlength(run) for run, info in plan)
    width, height = int(x + margin) + 2, int(3 * size)
    mask = Image.new("L", (width, height), 0)
    d = ImageDraw.Draw(mask)
    raw_boxes = []
    for plan, x0 in zip(plans, xs):
        _draw_plan(d, plan, bank, size, x0, base_y)
        adv = sum(bank.pil(info, size).getlength(run) for run, info in plan)
        scratch = Image.new("L", (int(adv + 2 * margin) + 2, height), 0)  # this token alone, to measure its own ink
        _draw_plan(ImageDraw.Draw(scratch), plan, bank, size, float(margin), base_y)
        sb = scratch.getbbox()
        if sb is None or _clipped(sb, scratch.width, scratch.height):
            return None
        shift = x0 - margin
        raw_boxes.append((sb[0] + shift, sb[1], sb[2] + shift, sb[3]))
    box = mask.getbbox()
    if box is None or _clipped(box, width, height):
        return None
    boxes = [(int(round(a - box[0])), int(round(b - box[1])), int(round(c - box[0])), int(round(e - box[1])))
             for a, b, c, e in raw_boxes]
    return mask.crop(box), base_y - box[1], boxes


# ---------------------------------------------------------------------------------------- colours / backgrounds
def _clip(v):
    return int(max(0, min(255, v)))


def luminance(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _base_color(rng):
    r = rng.random()
    if r < 0.55:
        return tuple(rng.randint(225, 255) for _ in range(3))
    if r < 0.75:
        b = rng.randint(170, 235)
        return tuple(_clip(b + rng.randint(-25, 25)) for _ in range(3))
    if r < 0.90:
        return tuple(rng.randint(15, 110) for _ in range(3))
    return tuple(rng.randint(60, 200) for _ in range(3))


def pick_fg(bg_rgb, rng):
    """Text colour with strong luminance contrast against the background colour."""
    for _ in range(10):
        if luminance(bg_rgb) > 140:
            fg = tuple(rng.randint(0, 90) for _ in range(3))
        else:
            fg = tuple(rng.randint(180, 255) for _ in range(3))
        if abs(luminance(fg) - luminance(bg_rgb)) >= 100:
            return fg
    return (0, 0, 0) if luminance(bg_rgb) > 140 else (255, 255, 255)


def load_backgrounds(folder):
    root = Path(folder) if folder else None
    if not root or not root.is_dir():
        return []
    return [p for p in sorted(root.rglob("*")) if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp")]


def make_background(w, h, rng, np_rng, bg_files, share=0.3):
    """Returns (RGB image, mean colour). A random crop of a photo/scan from backgrounds_dir is used with probability
    `share` (default 0.3) when any exist; otherwise a procedural background is drawn."""
    if bg_files and rng.random() < share:
        try:
            with Image.open(rng.choice(bg_files)) as im:
                im = im.convert("RGB")
                if im.width < w or im.height < h:
                    s = max(w / im.width, h / im.height)
                    im = im.resize((math.ceil(im.width * s), math.ceil(im.height * s)))
                x, y = rng.randint(0, im.width - w), rng.randint(0, im.height - h)
                img = im.crop((x, y, x + w, y + h))
            mean = tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(axis=0))
            return img, mean
        except Exception:  # noqa: BLE001 - an unreadable background file is not worth failing the sample
            pass
    base = _base_color(rng)
    kind = rng.random()
    if kind < 0.5:
        return Image.new("RGB", (w, h), base), base
    arr = np.empty((h, w, 3), dtype=np.float32)
    if kind < 0.7:  # gradient
        delta = np.array([rng.randint(-35, 35) for _ in range(3)], dtype=np.float32)
        if rng.random() < 0.5:  # left-to-right
            ramp = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
        else:                   # top-to-bottom
            ramp = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        arr[:] = np.array(base, dtype=np.float32) + ramp * delta
    else:  # paper-like grain
        noise = np_rng.normal(0, rng.uniform(3, 8), (h, w, 1)).astype(np.float32)
        arr[:] = np.array(base, dtype=np.float32) + noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    if kind >= 0.7:
        img = img.filter(ImageFilter.GaussianBlur(0.8))
    return img, base


# ---------------------------------------------------------------------------------------- degradations
# Noise presets. Each effect fires independently with probability `p`; the ranges are drawn uniformly per image.
# "medium" is the default. PaddleOCR's own RecAug/RecConAug add geometric and colour augmentation on top at training
# time, so these presets only cover photometric damage (print, scan and camera defects), never geometry: a rotation
# here would invalidate detection polygons.
NOISE_LEVELS = {
    "off":    None,
    "mild":   dict(p=0.30, blur=(0.3, 0.8), noise=(2, 6), scale=(0.70, 0.90), jpeg=(55, 92), contrast=(0.85, 1.10),
                   shadow=0.0, motion=0.0, speckle=0.0, bleed=0.0, fade=0.0),
    "medium": dict(p=0.45, blur=(0.3, 1.2), noise=(3, 12), scale=(0.55, 0.85), jpeg=(35, 90), contrast=(0.75, 1.15),
                   shadow=0.20, motion=0.08, speckle=0.10, bleed=0.15, fade=0.10),
    "heavy":  dict(p=0.65, blur=(0.6, 1.8), noise=(8, 26), scale=(0.40, 0.75), jpeg=(15, 70), contrast=(0.55, 1.10),
                   shadow=0.45, motion=0.25, speckle=0.35, bleed=0.30, fade=0.30),
}


def _line_kernel(rng):
    """5x5 line kernel for directional (motion) blur: horizontal, vertical or one of the diagonals."""
    k = [0] * 25
    kind = rng.choice(["h", "v", "d1", "d2"])
    for i in range(5):
        idx = {"h": 2 * 5 + i, "v": i * 5 + 2, "d1": i * 5 + i, "d2": i * 5 + (4 - i)}[kind]
        k[idx] = 1
    return ImageFilter.Kernel((5, 5), k, scale=5)


def degrade(img, rng, np_rng, prob, level="medium"):
    """Photometric damage at a chosen strength. `prob` is the chance an image is touched at all; `level` is one of
    NOISE_LEVELS and sets how many effects fire and how strong they are."""
    cfg = NOISE_LEVELS[level]
    if cfg is None or rng.random() >= prob:
        return img
    h = img.height
    p = cfg["p"]
    if rng.random() < p:
        hi = min(cfg["blur"][1], max(cfg["blur"][0] + 0.1, h / 30))  # a small crop cannot take a big blur
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(cfg["blur"][0], hi)))
    if rng.random() < cfg["motion"]:
        img = img.filter(_line_kernel(rng))
    if rng.random() < cfg["shadow"]:  # uneven illumination: a smooth dark ramp across the image
        yy, xx = np.mgrid[0:img.height, 0:img.width].astype(np.float32)
        ang = rng.uniform(0, 2 * math.pi)
        ramp = xx * math.cos(ang) + yy * math.sin(ang)
        ramp = (ramp - ramp.min()) / max(1e-6, ramp.max() - ramp.min())
        arr = np.asarray(img).astype(np.float32) * (1 - rng.uniform(0.15, 0.55) * ramp)[..., None]
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    if rng.random() < cfg["bleed"] and h >= 28:  # ink bleed / worn print: thicken or thin the strokes by one pixel
        dark_text = luminance(tuple(np.asarray(img).reshape(-1, 3).mean(axis=0))) > 128
        img = img.filter(ImageFilter.MinFilter(3) if (dark_text == (rng.random() < 0.7)) else ImageFilter.MaxFilter(3))
    if rng.random() < p:
        arr = np.asarray(img).astype(np.float32)
        sigma = rng.uniform(*cfg["noise"])
        shape = arr.shape if rng.random() < 0.3 else arr.shape[:2] + (1,)  # per-channel colour noise or grey noise
        img = Image.fromarray(np.clip(arr + np_rng.normal(0, sigma, shape), 0, 255).astype(np.uint8), "RGB")
    if rng.random() < cfg["speckle"]:  # salt-and-pepper dust
        arr = np.asarray(img).copy()
        n = int(arr.shape[0] * arr.shape[1] * rng.uniform(0.0005, 0.01 if cfg["speckle"] < 0.2 else 0.02))
        ys, xs = np_rng.integers(0, arr.shape[0], n), np_rng.integers(0, arr.shape[1], n)
        arr[ys, xs] = np_rng.choice([0, 255], size=(n, 1))
        img = Image.fromarray(arr, "RGB")
    if rng.random() < p * 0.7:  # low resolution: shrink then enlarge
        f = rng.uniform(*cfg["scale"])
        small = img.resize((max(8, int(img.width * f)), max(8, int(img.height * f))), Image.BILINEAR)
        img = small.resize(img.size, Image.BILINEAR)
    if rng.random() < p:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(*cfg["jpeg"]))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    if rng.random() < p:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(*cfg["contrast"]))
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.80, 1.18))
    if rng.random() < cfg["fade"]:  # faded print: pull everything toward the mean colour
        mean = Image.new("RGB", img.size, tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(axis=0)))
        img = Image.blend(img, mean, rng.uniform(0.2, 0.5))
    return img


# ---------------------------------------------------------------------------------------- polygon maths
def rotate_points(points, angle_deg, old_size, new_size):
    """Map points through PIL's Image.rotate(angle, expand=True) (counter-clockwise, about the centre)."""
    a = math.radians(angle_deg)
    cos, sin = math.cos(a), math.sin(a)
    cx, cy = old_size[0] / 2, old_size[1] / 2
    ncx, ncy = new_size[0] / 2, new_size[1] / 2
    out = []
    for x, y in points:
        dx, dy = x - cx, y - cy
        out.append((ncx + dx * cos + dy * sin, ncy - dx * sin + dy * cos))
    return out
