"""check.py: is the data in the right format? Two modes, both read-only (nothing is written, nothing is deleted).

  python -m source.core.check inputs [--target 100000]    # BEFORE generating: are fonts / corpus / backgrounds usable?
  python -m source.core.check run <run-name or path>      # AFTER generating: do the label files follow the PaddleOCR format?

Exit code 0 = no ERROR (warnings are allowed), 1 = at least one ERROR, 2 = the check could not start.

`inputs` looks at the three folders you fill (names come from cfg_synth.yml):
    synth.corpus_dir       *.txt, UTF-8, one sentence per line     -> encoding, blank / duplicate / foreign-character lines,
                                                                     Bengali / English / mixed split, how often lines would repeat
    synth.fonts_dir        *.ttf / *.otf                           -> how many are usable, how many families, why others are rejected
    synth.backgrounds_dir  optional photos / scans                 -> readable, big enough
`run` checks a finished run folder against what PaddleOCR reads:
    rec_*.txt          <image path><TAB><text>                      one line per crop, text normalized, length within the CTC limit
    det_*.txt          <image path><TAB>[{"transcription": str, "points": [[x, y] x 4]}, ...]
    det_*_pages.txt    <image path><TAB><JSON string>               pages made with synth.det.boxes: false (no coordinates)
    manifest.json      checksums of the label files, normalization, geometry
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import yaml
from PIL import Image

from source.constants.ocr_constants import MANIFEST_NAME
from source.utils.common import abs_path, describe, load_master
from source.utils.synth_text import line_kind
from source.utils.text.unicode_text import fits_ctc, has_foreign_chars, normalize_label

BYTES_PER_REC_CROP = 17_000      # measured: 170 MB for 10,500 crops
BYTES_PER_DET_PAGE = 150_000     # estimate only (JPEG pages of 640-1280 px); not measured at scale
MAX_REUSE_OK = 5                 # a corpus line used more than this many times on average is "repeated a lot"
FOREIGN_SHARE_WARN = 0.10


class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def ok(self, msg):
        print(f"  [ OK ] {msg}")

    def info(self, msg):
        print(f"  [info] {msg}")

    def warn(self, msg):
        self.warnings.append(msg)
        print(f"  [WARN] {msg}")

    def error(self, msg):
        self.errors.append(msg)
        print(f"  [FAIL] {msg}")

    def finish(self):
        print()
        if self.errors:
            print(f"CHECK FAILED: {len(self.errors)} error(s), {len(self.warnings)} warning(s)")
            for e in self.errors[:20]:
                print(f"  - {e}")
            return 1
        print(f"CHECK PASSED: 0 errors, {len(self.warnings)} warning(s)")
        return 0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ inputs
def check_corpus(rep, cfg, target):
    print("Corpus")
    root = abs_path(cfg["corpus_dir"])
    if not root.is_dir():
        rep.error(f"corpus folder does not exist: {root}  (create it and put *.txt files in it: UTF-8, one sentence per line)")
        return
    files = sorted(root.rglob("*.txt"))
    if not files:
        rep.error(f"no *.txt file in {root}")
        return
    nukta = cfg["nukta_form"]
    kinds, lengths, seen = collections.Counter(), [], set()
    blank = dup = foreign = headings = short = 0
    total = 0
    for f in files:
        try:
            with open(f, "r", encoding="utf-8-sig", errors="strict") as fh:
                for raw in fh:
                    total += 1
                    line = normalize_label(raw, nukta)
                    if not line:
                        blank += 1
                        continue
                    if line.startswith("=") and line.endswith("="):
                        headings += 1
                        continue
                    kind = line_kind(line)
                    if kind is None:
                        short += 1                      # digits / punctuation only: the generator makes numeric text itself
                        continue
                    if has_foreign_chars(line):
                        foreign += 1
                        continue
                    if line in seen:
                        dup += 1
                        continue
                    seen.add(line)
                    kinds[kind] += 1
                    lengths.append(len(line))
        except UnicodeDecodeError as e:
            rep.error(f"{f.name} is not valid UTF-8 (byte {e.start}); re-save it as UTF-8")
    usable = sum(kinds.values())
    print(f"  {len(files)} file(s), {total:,} lines read, {usable:,} usable distinct lines "
          f"(bengali {kinds['bengali']:,}, english {kinds['english']:,}, mixed {kinds['mixed']:,})")
    print(f"  skipped: blank {blank:,}, duplicates {dup:,}, wiki headings {headings:,}, no letters {short:,}, "
          f"foreign characters {foreign:,}")
    if lengths:
        print("  line length in characters: " + describe(lengths))
    if usable == 0:
        rep.error("the corpus has no usable line")
        return
    if foreign / max(1, total) > FOREIGN_SHARE_WARN:
        rep.warn(f"{foreign / total:.0%} of the lines contain characters outside the dictionary set (Arabic, CJK, ...) and are dropped")
    # Weight each active stage by its requested training count for the corpus reuse estimate.
    from source.core.gen_synthetic import resolve_stages
    mix = collections.Counter()
    for stage in resolve_stages(cfg):
        settings = cfg[stage]
        weights = settings.get("language_percent", cfg["text_mix"])
        total_weight = sum(weights.values())
        if total_weight > 0:
            for kind, weight in weights.items():
                mix[kind] += settings["count"] * weight / total_weight
    for kind in ("bengali", "english"):
        if mix.get(kind, 0) > 0 and kinds[kind] == 0:
            rep.error(f"text_mix.{kind} > 0 but the corpus has no {kind} line: add some, or set that weight to 0")
    if mix.get("mixed", 0) > 0 and kinds["mixed"] == 0 and not (kinds["bengali"] and kinds["english"]):
        rep.error("text_mix.mixed > 0 but the corpus has neither mixed lines nor both Bengali and English lines")
    for kind in ("english", "mixed"):
        if mix.get(kind, 0) > 0 and kinds[kind] < 1000:
            rep.warn(f"only {kinds[kind]} {kind} line(s) for the requested language mix: English text will repeat a lot "
                     "(add English or mixed Bengali-English lines)")
    corpus_share = sum(mix.get(k, 0) for k in ("bengali", "english", "mixed")) / max(1e-9, sum(mix.values()))
    train_lines = usable * (1 - cfg["val_percent"] / 100)
    reuse = target * corpus_share / max(1.0, train_lines)
    msg = (f"target {target:,} samples -> {target * corpus_share:,.0f} of them draw corpus text from about {train_lines:,.0f} train lines: "
           f"each line is used about {reuse:.1f} times (a random window of words each time, plus font and noise change)")
    if reuse > MAX_REUSE_OK:
        rep.warn(msg + f". More than {MAX_REUSE_OK}: add corpus text before generating this many")
    else:
        rep.ok(msg)


def check_fonts(rep, cfg):
    print("Fonts")
    from source.utils.synth_render import FontBank, bengali_shaping_available
    root = abs_path(cfg["fonts_dir"])
    if not root.is_dir():
        rep.error(f"fonts folder does not exist: {root}  (put .ttf / .otf files in it)")
        return
    if bengali_shaping_available():
        rep.ok("Pillow has raqm: Bengali conjuncts are shaped correctly")
    else:
        rep.error("Pillow has no raqm/HarfBuzz: Bengali conjuncts would be drawn wrong (see README: fribidi fix)")
    n_files = sum(1 for p in root.rglob("*") if p.suffix.lower() in (".ttf", ".otf"))
    bank = FontBank.from_cfg(cfg)
    n_bn = sum(f.bn_ok for f in bank.fonts)
    families = {f.family for f in bank.fonts if f.bn_ok}
    print(f"  {n_files} font file(s) found, {len(bank.fonts)} usable, {n_bn} Bengali-capable, {len(families)} Bengali families, "
          f"{sum(f.has_latin for f in bank.fonts)} trusted for English text")
    reasons = collections.Counter(why.split(" (")[0] for _, why in bank.rejected)
    for why, n in reasons.most_common(5):
        print(f"  rejected {n}: {why}")
    if n_bn == 0:
        rep.error("no usable Bengali font")
    elif len(families) < 10:
        rep.warn(f"only {len(families)} Bengali font families: the recognizer learns the fonts, not the letters. Aim for 10+ families")
    else:
        rep.ok(f"{len(families)} Bengali font families")
    if not any(f.has_latin for f in bank.fonts):
        rep.error("no font that can draw English letters")


def check_backgrounds(rep, cfg):
    print("Backgrounds (optional)")
    folder = cfg.get("backgrounds_dir")
    root = abs_path(folder) if folder else None
    if not root or not root.is_dir():
        rep.info("no backgrounds folder: procedural paper-like backgrounds are used")
        return
    files = [p for p in sorted(root.rglob("*")) if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp")]
    if not files:
        rep.info(f"{root} has no image: procedural backgrounds are used")
        return
    bad, small = [], 0
    for p in files[:500]:
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                if im.width < 640 or im.height < 480:
                    small += 1
        except Exception:                                    # noqa: BLE001 - any unreadable file is reported
            bad.append(p.name)
    print(f"  {len(files)} image(s); checked {min(len(files), 500)}")
    if bad:
        rep.error(f"{len(bad)} unreadable image(s), e.g. {', '.join(bad[:3])}")
    if small:
        rep.warn(f"{small} image(s) are smaller than 640x480 and get enlarged (blurry)")
    if not bad and not small:
        rep.ok("all checked backgrounds open and are large enough")


def check_space(rep, cfg, rc, dc, stages):
    out = abs_path(cfg["output_root"])
    probe = out
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    import shutil
    free = shutil.disk_usage(probe).free
    need = 0
    if "rec" in stages:
        need += (rc["count"] + rc["val_count"]) * BYTES_PER_REC_CROP
    if "det" in stages:
        need += (dc["count"] + dc["val_count"]) * BYTES_PER_DET_PAGE
    msg = f"disk: this run needs about {need / 1e9:.1f} GB (rec {BYTES_PER_REC_CROP // 1000} KB/crop measured, det {BYTES_PER_DET_PAGE // 1000} KB/page estimated); {free / 1e9:.1f} GB free on {probe.drive or probe}"
    (rep.warn if free < 2 * need else rep.ok)(msg)


def run_inputs(args):
    master = load_master(args.config)
    cfg = master["synth"]
    from source.core.gen_synthetic import resolve_stages, validate_cfg
    stages = resolve_stages(cfg)
    rep = Report()
    print(f"Checking the generator inputs for stages {stages} (config: {args.config or 'cfg_synth.yml'})\n")
    problems = validate_cfg(cfg)
    for p in problems:
        rep.error("config: " + p)
    if problems:
        return rep.finish()
    rc, dc = cfg["rec"], cfg["det"]
    target = args.target or sum(cfg[s]["count"] for s in stages)
    check_corpus(rep, cfg, target)
    print()
    check_fonts(rep, cfg)
    print()
    check_backgrounds(rep, cfg)
    print()
    print("Space")
    check_space(rep, cfg, rc, dc, stages)
    return rep.finish()


# ------------------------------------------------------------------------------------------------ run
def _image_size(path):
    with Image.open(path) as im:
        return im.size


def check_label_file(rep, run_dir, name, manifest, sample, deep):
    path = run_dir / name
    prefix = manifest.get("label_prefix", "")
    root = f"{prefix}/{manifest['run']}" if prefix else manifest["run"]
    norm = manifest.get("normalization", "nfc")
    geo = manifest.get("rec_geometry", {})
    max_len = geo.get("max_text_length", 40)
    kind = "rec" if name.startswith("rec_") else "pages" if name.endswith("_pages.txt") else "det"
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    problems = collections.Counter()
    first = {}
    paths, texts, widths = set(), [], []
    n_boxes = n_ignored = narrow = 0
    step = 1 if deep else max(1, len(lines) // sample)

    def bad(what, line_no):
        problems[what] += 1
        first.setdefault(what, line_no)

    for no, line in enumerate(lines, 1):
        if "\t" not in line:
            bad("line has no TAB between image path and label", no)
            continue
        rel, body = line.split("\t", 1)
        if rel in paths:
            bad("image listed twice", no)
        paths.add(rel)
        if not rel.startswith(root + "/"):
            bad(f"image path does not start with '{root}/'", no)
            continue
        img = run_dir / rel[len(root) + 1:]
        if not img.is_file():
            bad("image file is missing", no)
            continue
        size = None
        if (no - 1) % step == 0:
            try:
                size = _image_size(img)
            except Exception:                                # noqa: BLE001
                bad("image cannot be opened", no)
                continue
        if kind == "rec":
            if not body or body != body.strip():
                bad("empty text or text with leading/trailing space", no)
                continue
            if "\t" in body:
                bad("text contains a TAB", no)
            if normalize_label(body, norm) != body:
                bad(f"text is not normalized ({norm}; see unicode_text.normalize_label)", no)
            if len(body) > max_len:
                bad(f"text longer than max_text_length {max_len}", no)
            elif not fits_ctc(body):
                bad("text needs more than 40 CTC time steps", no)
            texts.append(body)
            if size:
                widths.append(size[0] / size[1])
                if size[1] < 8:
                    bad("crop lower than 8 px", no)
                if size[0] < 8:
                    narrow += 1                      # a lone letter such as "I" or a danda is legitimately this narrow
        elif kind == "pages":
            try:
                if not isinstance(json.loads(body), str):
                    bad("page text is not a JSON string", no)
            except json.JSONDecodeError:
                bad("page text is not valid JSON", no)
        else:
            try:
                boxes = json.loads(body)
            except json.JSONDecodeError:
                bad("label is not valid JSON", no)
                continue
            if not isinstance(boxes, list) or not boxes:
                bad("label is not a non-empty list of boxes", no)
                continue
            for b in boxes:
                n_boxes += 1
                pts, tr = b.get("points") if isinstance(b, dict) else None, b.get("transcription") if isinstance(b, dict) else None
                if not isinstance(tr, str) or not tr:
                    bad('box has no "transcription" text', no)
                    continue
                if not (isinstance(pts, list) and len(pts) >= 4 and all(isinstance(p, list) and len(p) == 2 for p in pts)):
                    bad('box "points" is not a list of >= 4 [x, y] pairs', no)
                    continue
                if tr == "###":
                    n_ignored += 1
                elif normalize_label(tr, norm) != tr:
                    bad("box transcription is not normalized", no)
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                if max(xs) - min(xs) < 1 or max(ys) - min(ys) < 1:
                    bad("box has zero width or height", no)
                if size and (min(xs) < -2 or min(ys) < -2 or max(xs) > size[0] + 2 or max(ys) > size[1] + 2):
                    bad("box lies outside the image", no)
    label = {"rec": "recognition", "det": "detection", "pages": "page transcript (no boxes)"}[kind]
    extra = ""
    if kind == "det":
        extra = f", {n_boxes:,} boxes ({n_ignored:,} marked ###)"
    print(f"  {name}: {len(lines):,} {label} samples{extra}; images opened for {len(lines) // step if lines else 0:,} of them")
    if kind == "rec" and widths:
        print("    crop aspect w/h: " + describe(widths))
        wide = sum(w > geo.get("image_width", 320) / max(1, geo.get("image_height", 48)) * 1.5 for w in widths)
        if wide:
            rep.warn(f"{name}: {wide} sampled crops are more than 1.5x wider than the recognition input (they get squeezed)")
    if narrow:
        rep.warn(f"{name}: {narrow} sampled crop(s) are under 8 px wide (single-character crops; they are stretched to the input width)")
    if not lines:
        rep.error(f"{name} is empty")
    for what, n in problems.most_common():
        rep.error(f"{name}: {n:,} x {what} (first at line {first[what]})")
    if not problems and lines:
        rep.ok(f"{name}: format is correct")
    return texts


def run_run(args):
    master = load_master(args.config)
    cfg = master["synth"]
    p = Path(args.run)
    run_dir = p if p.is_dir() else abs_path(cfg["output_root"]) / args.run
    rep = Report()
    print(f"Checking run {run_dir}\n")
    mp = run_dir / MANIFEST_NAME
    if not mp.is_file():
        rep.error(f"{mp} is missing: this is not a finished run")
        return rep.finish()
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    print("Manifest")
    for key in ("schema", "generator_version", "run", "normalization", "label_prefix", "stages", "rec_geometry", "label_files_sha256"):
        if key not in manifest:
            rep.error(f"manifest.json has no '{key}'")
    if rep.errors:
        return rep.finish()
    print(f"  run {manifest['run']}, stages {manifest['stages']}, normalization {manifest['normalization']}, "
          f"unit {manifest.get('unit')}, det boxes {manifest.get('det_boxes')}, generator {manifest['generator_version']}")
    train_texts, val_texts = [], []
    print("\nLabel files")
    for name, recorded in sorted(manifest["label_files_sha256"].items()):
        f = run_dir / name
        if not f.is_file():
            rep.error(f"{name} is listed in the manifest but missing")
            continue
        if sha256_file(f) != recorded:
            rep.error(f"{name} was changed after generation (checksum differs from manifest.json)")
            continue
        texts = check_label_file(rep, run_dir, name, manifest, args.sample, args.deep)
        (train_texts if "_train" in name else val_texts).extend(texts)
    if train_texts and val_texts:
        overlap = len(set(train_texts) & set(val_texts))
        (rep.warn if overlap else rep.ok)(f"{overlap} text(s) appear in both rec_train and rec_val" if overlap else "no text is shared by rec_train and rec_val")
    stages = manifest["stages"]
    for stage in stages:
        if not any(n.startswith(stage + "_") for n in manifest["label_files_sha256"]):
            rep.error(f"stage {stage} is in the manifest but no {stage}_* label file is listed")
    n_failed = 0
    rp = run_dir / "generation_report.txt"
    if rp.is_file():
        for line in rp.read_text(encoding="utf-8").splitlines():
            if "samples that failed all attempts:" in line:
                n_failed += int(line.rsplit(":", 1)[1])
        (rep.warn if n_failed else rep.ok)(f"{n_failed} sample(s) failed all attempts (see generation_report.txt)" if n_failed else "no sample failed")
    print("\nNext: python -m source.core.export_to_trainer --run " + manifest["run"])
    return rep.finish()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="config file (default source/config/cfg_synth.yml)")
    sub = ap.add_subparsers(dest="mode")
    pi = sub.add_parser("inputs", help="check fonts, corpus and backgrounds before generating")
    pi.add_argument("--target", type=int, default=None, help="number of samples you plan to make (default: counts in the config)")
    pr = sub.add_parser("run", help="check a finished run")
    pr.add_argument("run", help="run name under synth.output_root, or a folder path")
    pr.add_argument("--sample", type=int, default=2000, help="open this many images per label file (default 2000)")
    pr.add_argument("--deep", action="store_true", help="open every image (slow for 100k+ samples)")
    args = ap.parse_args()
    if args.mode is None:
        args.mode, args.target = "inputs", None
    try:
        return run_inputs(args) if args.mode == "inputs" else run_run(args)
    except (OSError, KeyError, yaml.YAMLError) as e:
        print(f"ERROR: could not run the check: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
