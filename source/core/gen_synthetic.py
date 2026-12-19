"""Synthetic training data for PaddleOCR: recognition line crops and detection pages (Bengali + English).

Everything is controlled by the `synth:` section of source/config/cfg_synth.yml; flags below only override it.
Inputs you provide (never modified): fonts (.ttf/.otf), a text corpus (.txt, one sentence per line), and optionally
background images. Output goes to a NEW folder <output_root>/<run_name>/ (an existing folder is never touched):

    rec/images/...  rec_train.txt  rec_val.txt        <image path>\\t<text>            (same format as real data)
    det/images/...  det_train.txt  det_val.txt        <image path>\\t[{"transcription", "points"}, ...]
    meta_rec.tsv    generation_report.txt

Image paths in label files are relative to paths.data_dir plus the optional synth.label_prefix, so a finished run can be
copied into the trainer's data folder by source/core/export_to_trainer.py without rewriting any label. Every run also
writes manifest.json (normalization form, unit, punctuation policy, seed, generator version, charset and dictionary hashes).

Usage (from the workspace root):
    python -m source.core.gen_synthetic --check-inputs                 # fonts / corpus report, writes nothing
    python -m source.core.gen_synthetic --stage rec --preview 12       # contact sheet to look at, writes only a PNG
    python -m source.core.gen_synthetic --stage all --run-name synth_v1
"""
import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageChops, ImageDraw, ImageFont

from source.constants.ocr_constants import (
    DEFAULT_PUNCT,
    GENERATOR_VERSION,
    MANIFEST_NAME,
    MANIFEST_SCHEMA,
    DET_MIN_TEXT_SIZE,
    PUNCT_STRIP,
    SYNTH_PUNCT_POLICIES,
    SYNTH_UNITS,
    SYNTH_DET_IMAGE_EXT,
    SYNTH_REC_IMAGE_EXT,
)
from source.core.augmentations import LEVELS, build_pipeline, describe_all, validate_augmentations
from source.utils.common import abs_path, describe, load_master, ROOT
from source.utils.synth_render import (
    FontBank,
    bengali_shaping_available,
    draw_mask,
    draw_word_line,
    make_background,
    pick_fg,
    rotate_points,
    load_backgrounds,
)
from source.utils.synth_text import BN_CONSONANTS, Corpus, TextSampler, join_tokens, line_kind, split_punct, tokenize
from source.utils.text.unicode_text import fits_ctc, normalize_label, slice_names

REC_ATTEMPTS = 10   # fresh texts tried per sample before it is reported as rejected
DET_ATTEMPTS = 3
_STATE = {}         # per-process state, filled by init_state()


# ------------------------------------------------------------------------------------------------ worker state
def bengali_target(count, percent):
    """Round the cumulative target to the nearest sample, with ties going to Bengali."""
    return (count * percent["bengali"] + 50) // 100


def assigned_language(settings, idx):
    percent = settings.get("language_percent")
    if percent is None:
        return None
    # Spread both languages throughout the split. Adjacent differences sum to the exact rounded target.
    return "bengali" if bengali_target(idx + 1, percent) > bengali_target(idx, percent) else "english"


def build_samplers(cfg, corpus, stages):
    """One TextSampler per (stage, split) that will be used. Raises ValueError with a clear message if the corpus
    cannot satisfy text_mix. Built in the MAIN process: an exception inside a Pool initializer makes the pool
    respawn its workers forever."""
    rc, dc = cfg["rec"], cfg["det"]
    out = {}
    for stage, lo, hi in (("rec", rc["chars_min"], rc["chars_max"]), ("det", 1, dc["chars_max"])):
        if stage not in stages:
            continue
        for split, n in (("train", 1), ("val", cfg[stage]["val_count"])):
            if n > 0:
                out[(stage, split)] = TextSampler(corpus, split, cfg[stage].get("language_percent", cfg["text_mix"]), lo, hi)
    return out


def init_state(cfg, bank, samplers, data_dir, out_dir):
    _STATE.update(
        cfg=cfg, bank=bank, data_dir=Path(data_dir), out_dir=Path(out_dir), samplers=samplers,
        bg_files=load_backgrounds(abs_path(cfg["backgrounds_dir"]) if cfg.get("backgrounds_dir") else None),
        bg_share=cfg.get("backgrounds_share", 0.3),
        aug={stage: build_pipeline(cfg, stage) for stage in ("rec", "det")},
    )


def _init_worker(cfg, samplers, data_dir, out_dir):
    init_state(cfg, FontBank.from_cfg(cfg), samplers, data_dir, out_dir)


def _rng(stage, split, idx, attempt):
    cfg = _STATE["cfg"]
    r = random.Random(f"{cfg['seed']}:{stage}:{split}:{idx}:{attempt}")
    return r, np.random.default_rng(r.getrandbits(64))


def _rel(path):
    rel = path.relative_to(_STATE["data_dir"]).as_posix()
    prefix = (_STATE["cfg"].get("label_prefix") or "").strip("/")
    return f"{prefix}/{rel}" if prefix else rel


# ------------------------------------------------------------------------------------------------ recognition
def make_rec(job, keep_image=False):
    """One recognition crop. Retries with fresh text; returns a dict (ok flag, label line pieces, reject counts)."""
    split, idx = job
    st, cfg = _STATE, _STATE["cfg"]
    rc, nukta = cfg["rec"], cfg["nukta_form"]
    sampler, bank = st["samplers"][("rec", split)], st["bank"]
    max_aspect = rc["max_aspect"]
    unit, policy = cfg.get("unit", "line"), cfg.get("punct", DEFAULT_PUNCT)
    punct_only_share = cfg.get("word", {}).get("punct_only_share", 0.0)
    rejects = collections.Counter()
    # The text kind is fixed once per sample; retries redraw text WITHIN that kind. Redrawing the kind on every
    # attempt would drift the mix toward kinds that fail less often (e.g. away from 'mixed').
    language = assigned_language(rc, idx)
    kind = language or sampler.choose_kind(random.Random(f"{cfg['seed']}:rec:{split}:{idx}:kind"))
    for attempt in range(REC_ATTEMPTS):
        rng, np_rng = _rng("rec", split, idx, attempt)
        if unit == "word":
            text, kind_used = sampler.sample_word(rng, kind, policy, 0 if language else punct_only_share)
            if not text:
                rejects["no_word_of_this_kind"] += 1
                continue
        else:
            text, _ = sampler.sample(rng, kind)
            kind_used = kind
        text = normalize_label(text, nukta)
        size = rng.randint(*rc["font_size"])
        pad_f = (rng.uniform(0.05, 0.9), rng.uniform(0.05, 0.35))
        while text:
            if language and line_kind(text) != language:
                rejects["language_mismatch"] += 1
                break
            if len(text) > rc["chars_max"]:
                rejects["too_long"] += 1
                break
            if not fits_ctc(text):
                rejects["ctc_unalignable"] += 1
                break
            plan = bank.plan(text, rng)
            if plan is None:
                rejects["no_font_covers_text"] += 1
                break
            drawn = draw_mask(plan, bank, size)
            if drawn is None:
                rejects["empty_or_clipped"] += 1
                break
            mask = drawn[0]
            px, py = int(pad_f[0] * mask.height), max(1, int(pad_f[1] * mask.height))
            if unit == "word":
                px = max(px, 4)  # a lone danda or comma would otherwise give a crop only a few pixels wide
            w, h = mask.width + 2 * px, mask.height + 2 * py
            if w / h > max_aspect:
                words = text.split(" ")
                if len(words) < 2:
                    rejects["too_wide_single_word"] += 1
                    break
                text = " ".join(words[:-1])  # drop the last word and draw again
                if kind == "mixed" and line_kind(text) != "mixed":
                    rejects["mixed_lost_a_script_while_trimming"] += 1
                    break
                continue
            bg, mean = make_background(w, h, rng, np_rng, st["bg_files"], st["bg_share"])
            bg.paste(pick_fg(mean, rng), (px, py, px + mask.width, py + mask.height), mask)
            ink_box = [(px, py), (px + mask.width, py), (px + mask.width, py + mask.height), (px, py + mask.height)]
            img, _, _ = st["aug"]["rec"].apply(bg, rng, np_rng, ink_box, mean, max_aspect)
            res = {"ok": True, "kind": kind_used, "text": text, "fonts": "+".join(i.name for _, i in plan),
                   "size": size, "w": img.width, "h": img.height, "rejects": dict(rejects)}
            if keep_image:
                res["image"] = img
                return res
            path = st["out_dir"] / "rec" / "images" / f"{idx // 1000:04d}" / f"{split}_{idx:07d}{SYNTH_REC_IMAGE_EXT}"
            path.parent.mkdir(parents=True, exist_ok=True)
            img.save(path)
            res["path"] = _rel(path)
            return res
        else:
            rejects["empty_text"] += 1
    return {"ok": False, "rejects": dict(rejects)}


# ------------------------------------------------------------------------------------------------ detection
def _fit_line(sampler, bank, rng, size, prefer, max_w, nukta, unit="line", policy=DEFAULT_PUNCT, language=None):
    """A rendered text line no wider than max_w: (mask, baseline_offset, text, kind, units) or None.

    units is [(text, (x0, y0, x1, y1))] in mask coordinates: one entry for the whole line (unit "line") or one per token
    (unit "word"). In word mode `text` is the canonical line text, i.e. the tokens re-joined.
    """
    text, kind = sampler.sample(rng, language)
    text = normalize_label(text, nukta)
    if unit == "word":
        tokens = tokenize(text, policy)
        while tokens:
            if language and line_kind(join_tokens(tokens)) != language:
                return None
            drawn = draw_word_line([(t, gap) for t, gap, _ in tokens], bank, size, rng, prefer)
            if drawn is not None and drawn[0].width <= max_w:
                m, off, boxes = drawn
                if m.height < 10 or m.width < 10:
                    return None
                return m, off, join_tokens(tokens), kind, [(t, b) for (t, _, _), b in zip(tokens, boxes)], \
                    [is_p for _, _, is_p in tokens]
            tokens = tokens[:-1]  # too wide (or not drawable): drop the last token and try again
        return None
    while text:
        if language and line_kind(text) != language:
            return None
        plan = bank.plan(text, rng, prefer)
        drawn = draw_mask(plan, bank, size) if plan else None
        if drawn is not None and drawn[0].width <= max_w:
            m, off = drawn
            return (m, off, text, kind, [(text, (0, 0, m.width, m.height))], [False]) \
                if m.height >= 10 and m.width >= 10 else None
        words = text.split(" ")
        if len(words) < 2:
            return None
        text = " ".join(words[:-1])
    return None


def _refresh_boxes(anns, layout_boxes, new_points, size):
    """After a geometric augmentation: write the moved corners back into the labels (4 per box, same order), keep them
    inside the image, and re-decide which boxes are now too small (< DET_MIN_TEXT_SIZE) and must read '###'."""
    width, height = size
    for i, (ann, lb) in enumerate(zip(anns, layout_boxes)):
        pts = [[int(round(min(max(x, 0), width - 1))), int(round(min(max(y, 0), height - 1)))]
               for x, y in new_points[4 * i:4 * i + 4]]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        tiny = min(max(xs) - min(xs), max(ys) - min(ys)) < DET_MIN_TEXT_SIZE
        ann["points"], lb["points"] = pts, pts
        ann["transcription"] = "###" if tiny else lb["text"]
        lb["ignored"] = bool(tiny)


def make_det(job, keep_image=False):
    """One detection page with several text blocks; boxes are the tight ink polygons of each line."""
    split, idx = job
    st, cfg = _STATE, _STATE["cfg"]
    dc, nukta = cfg["det"], cfg["nukta_form"]
    boxes = dc.get("boxes", True)  # False: no polygon is computed or written, only the page text (see synth.det.boxes)
    unit, policy = cfg.get("unit", "line"), cfg.get("punct", DEFAULT_PUNCT)
    sampler, bank = st["samplers"][("det", split)], st["bank"]
    rejects = collections.Counter()
    language = assigned_language(dc, idx)
    for attempt in range(DET_ATTEMPTS):
        rng, np_rng = _rng("det", split, idx, attempt)
        W, H = rng.randint(*dc["image_width"]), rng.randint(*dc["image_height"])
        page, mean = make_background(W, H, rng, np_rng, st["bg_files"], st["bg_share"])
        d = ImageDraw.Draw(page)
        for _ in range(rng.randint(*dc["distractors"])):  # non-text clutter that must NOT be detected
            tone = 1 if sum(mean) / 3 < 128 else -1
            c = tuple(max(0, min(255, int(v + tone * rng.randint(15, 60)))) for v in mean)
            x0, y0 = rng.randint(0, W - 2), rng.randint(0, H - 2)
            x1, y1 = min(W - 1, x0 + rng.randint(5, W // 2)), min(H - 1, y0 + rng.randint(2, H // 3))
            shape = rng.random()
            if shape < 0.4:
                d.line((x0, y0, x1, y1), fill=c, width=rng.randint(1, 4))
            elif shape < 0.8:
                d.rectangle((x0, y0, x1, y1), outline=c, width=rng.randint(1, 3))
            else:
                d.ellipse((x0, y0, x1, y1), outline=c, width=rng.randint(1, 3))
        fg = pick_fg(mean, rng)
        anns, kinds, occupied, margin = [], [], [], 12
        layout_lines, layout_boxes, block_texts = [], [], []
        page_mask = Image.new("L", (W, H), 0)  # ink of all text, in page coordinates (used by tests and previews)
        for block_no in range(rng.randint(*dc["blocks"])):
            size = rng.randint(*dc["font_size"])
            prefer = bank.pick_any(rng)
            lines = [ln for ln in (_fit_line(sampler, bank, rng, size, prefer, W - 2 * margin - 4, nukta, unit, policy, language)
                                   for _ in range(rng.randint(*dc["lines_per_block"]))) if ln]
            if not lines:
                rejects["block_without_lines"] += 1
                continue
            pitch = size * rng.uniform(1.35, 1.9)
            asc = max(ln[1] for ln in lines)
            align = rng.choice(["left"] * 6 + ["center"] * 3 + ["right"])
            bw = max(ln[0].width for ln in lines)
            placed = []
            for i, (m, off, text, kind, units, punct_flags) in enumerate(lines):
                x = {"left": 0, "center": (bw - m.width) // 2, "right": bw - m.width}[align]
                placed.append((x, int(round(asc + i * pitch - off)), m, text, kind, units, punct_flags))
            bh = max(y + m.height for _, y, m, _, _, _, _ in placed) + 1
            blk = Image.new("L", (bw, bh), 0)
            polys, entries = [], []  # entries[i] describes polys[i]: (line index in block, position in line, text, kind, is_punct)
            for li, (x, y, m, text, kind, units, punct_flags) in enumerate(placed):
                blk.paste(ImageChops.lighter(blk.crop((x, y, x + m.width, y + m.height)), m), (x, y))
                for pos, ((utext, (bx0, by0, bx1, by1)), is_p) in enumerate(zip(units, punct_flags)):
                    if not boxes:
                        break
                    polys.append([(x + bx0, y + by0), (x + bx1, y + by0), (x + bx1, y + by1), (x + bx0, y + by1)])
                    entries.append((li, pos, utext, kind, is_p))
            angle = rng.uniform(-dc["max_rotation"], dc["max_rotation"]) if rng.random() < 0.7 else 0.0
            if angle:
                rot = blk.rotate(angle, expand=True, resample=Image.BICUBIC)
                polys = [rotate_points(p, angle, blk.size, rot.size) for p in polys]
            else:
                rot = blk
            rw, rh = rot.size
            if rw > W - 2 * margin or rh > H - 2 * margin:
                rejects["block_larger_than_page"] += 1
                continue
            for _try in range(25):
                x0, y0 = rng.randint(margin, W - rw - margin), rng.randint(margin, H - rh - margin)
                box = (x0 - 6, y0 - 6, x0 + rw + 6, y0 + rh + 6)
                if all(box[2] <= o[0] or box[0] >= o[2] or box[3] <= o[1] or box[1] >= o[3] for o in occupied):
                    break
            else:
                rejects["no_free_space"] += 1
                continue
            occupied.append(box)
            block_texts.append((y0, x0, "\n".join(pl[3] for pl in placed)))  # for the page transcript (top to bottom)
            page.paste(fg if rng.random() < 0.8 else pick_fg(mean, rng), (x0, y0, x0 + rw, y0 + rh), rot)
            page_mask.paste(ImageChops.lighter(page_mask.crop((x0, y0, x0 + rw, y0 + rh)), rot), (x0, y0))
            line_ids = {}
            for li, (_, _, _, ptext, _, _, _) in enumerate(placed):
                line_ids[li] = len(layout_lines)
                layout_lines.append({"id": line_ids[li], "block": block_no, "angle": round(angle, 2), "text": ptext})
            for poly, (li, pos, utext, kind, is_p) in zip(polys, entries):
                pts = [[int(round(px + x0)), int(round(py + y0))] for px, py in poly]
                xs_, ys_ = [p[0] for p in pts], [p[1] for p in pts]
                tiny = min(max(xs_) - min(xs_), max(ys_) - min(ys_)) < DET_MIN_TEXT_SIZE
                # a box under 8 px is ignored by DB training anyway; marking it '###' makes that explicit
                anns.append({"transcription": "###" if tiny else utext, "points": pts})
                kinds.append(kind)
                layout_boxes.append({"line": line_ids[li], "pos": pos, "text": utext, "points": pts,
                                     "punct": bool(is_p), "ignored": bool(tiny)})
        if not block_texts:
            rejects["page_without_text"] += 1
            continue
        box_points = [tuple(pt) for a in anns for pt in a["points"]]  # every corner, 4 per box, so geometry can carry them along
        img, new_points, moved = st["aug"]["det"].apply(page, rng, np_rng, box_points, mean)
        if moved:
            _refresh_boxes(anns, layout_boxes, new_points, img.size)
            page_mask = None  # no longer lines up with the augmented page
        page_text = "\n".join(bt for _, _, bt in sorted(block_texts))
        res = {"ok": True, "w": img.width, "h": img.height, "boxes": len(anns), "kinds": kinds, "rejects": dict(rejects), "page_text": page_text,
               "anns": anns, "layout": {"lines": layout_lines, "boxes": layout_boxes},
               "ignored": sum(a["transcription"] == "###" for a in anns),
               "punct_boxes": sum(b["punct"] for b in layout_boxes),
               "punct_ignored": sum(b["punct"] and b["ignored"] for b in layout_boxes),
               "box_sizes": [(max(p[0] for p in a["points"]) - min(p[0] for p in a["points"]),
                              max(p[1] for p in a["points"]) - min(p[1] for p in a["points"])) for a in anns]}
        if keep_image:
            res["image"] = img
            res["page_mask"] = page_mask
            return res
        path = st["out_dir"] / "det" / "images" / f"{idx // 1000:04d}" / f"{split}_{idx:07d}{SYNTH_DET_IMAGE_EXT}"
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, quality=rng.randint(70, 95))
        res["path"] = _rel(path)
        if boxes:
            res["label"] = json.dumps(anns, ensure_ascii=False)
        res.pop("anns")
        return res
    return {"ok": False, "rejects": dict(rejects)}


def _run_job(args):
    stage, job = args
    return job, (make_rec if stage == "rec" else make_det)(job)


# ------------------------------------------------------------------------------------------------ orchestration
def validate_cfg(cfg):
    problems = []
    if cfg["nukta_form"] not in ("nfc", "precomposed"):
        problems.append("synth.nukta_form must be 'nfc' or 'precomposed'")
    rc, dc = cfg["rec"], cfg["det"]
    if rc["chars_min"] < 1 or rc["chars_max"] < rc["chars_min"]:
        problems.append("synth.rec.chars_min/chars_max are inconsistent")
    if rc["font_size"][0] < 12:
        problems.append("synth.rec.font_size minimum below 12 px makes Bengali marks unreadable")
    if dc["font_size"][0] < 14:
        problems.append("synth.det.font_size minimum below 14 px produces boxes under the 8 px detection limit")
    for sec, c in (("rec", rc), ("det", dc)):
        if "language_percent" in c:
            pct = c["language_percent"]
            if (not isinstance(pct, dict) or set(pct) != {"bengali", "english"}
                    or any(type(v) is not int or not 0 <= v <= 100 for v in pct.values())
                    or sum(pct.values()) != 100):
                problems.append(f"synth.{sec}.language_percent requires bengali and english whole percentages totaling 100")
        if not 0 <= c["augment_prob"] <= 1:
            problems.append(f"synth.{sec}.augment_prob must be within [0, 1]")
        if c["noise_level"] not in LEVELS:
            problems.append(f"synth.{sec}.noise_level must be one of {LEVELS}")
    if cfg.get("unit", "line") not in SYNTH_UNITS:
        problems.append(f"synth.unit must be one of {SYNTH_UNITS}")
    if cfg.get("punct", DEFAULT_PUNCT) not in SYNTH_PUNCT_POLICIES:
        problems.append(f"synth.punct must be one of {SYNTH_PUNCT_POLICIES}")
    if not 0 <= cfg.get("word", {}).get("punct_only_share", 0.0) <= 1:
        problems.append("synth.word.punct_only_share must be within [0, 1]")
    if not 0 <= cfg.get("backgrounds_share", 0.3) <= 1:
        problems.append("synth.backgrounds_share must be within [0, 1]")
    if not isinstance(dc.get("boxes", True), bool):
        problems.append("synth.det.boxes must be true or false")
    problems += validate_augmentations(cfg)
    stages_cfg = cfg.get("stages", {"rec": True, "det": True})
    if not isinstance(stages_cfg, dict) or set(stages_cfg) - {"rec", "det"} or not all(isinstance(v, bool) for v in stages_cfg.values()):
        problems.append("synth.stages must look like {rec: true, det: false}")
    if cfg.get("layout", "run") not in ("run", "flat"):
        problems.append("synth.layout must be 'run' or 'flat'")
    if not 0 <= cfg["val_percent"] < 100:
        problems.append("synth.val_percent must be within [0, 100)")
    return problems


def derive_max_aspect(master, cfg):
    """Widest crop (w/h) kept: the rec input aspect times the tolerated squeeze. See README 'Things that will bite you'."""
    r = master["rec"]
    cfg["rec"]["max_aspect"] = r["image_width"] / r["image_height"] * cfg["rec"]["max_squeeze"]


def print_font_report(bank, out=sys.stdout, max_rows=20):
    w = out.write
    w(f"Pillow raqm/harfbuzz (needed for Bengali conjuncts): {'YES' if bengali_shaping_available() else 'NO'}\n")
    w(f"{'font':36} {'Bengali':8} {'shaping':8} {'Latin':6} status\n")
    for f in bank.fonts[:max_rows]:
        w(f"{f.name[:36]:36} {'yes' if f.has_bn else 'no':8} {'yes' if f.shaping else 'no':8} "
          f"{'yes' if f.has_latin else 'no':6} {'Bengali+Latin' if f.bn_ok and f.has_latin else 'Bengali' if f.bn_ok else 'Latin only'}\n")
    if len(bank.fonts) > max_rows:
        w(f"... and {len(bank.fonts) - max_rows} more usable fonts (use --font-sheet to look at them)\n")
    groups = collections.defaultdict(list)
    for path, why in bank.rejected:
        key = why.split(" (")[0] if why.startswith("cannot be opened") else why
        groups["byte-identical copy of another font (kept once)" if why.startswith("byte-identical") else key].append(path.name)
    for why, names in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        w(f"REJECTED {len(names)} font(s): {why}\n    e.g. {', '.join(names[:5])}\n")
    for path in bank.skipped:
        w(f"SKIPPED  {path.name}: .ttc collections are not supported; extract a single .ttf/.otf\n")
    n_bn = sum(f.bn_ok for f in bank.fonts)
    n_lat = sum(f.has_latin for f in bank.fonts)
    w(f"usable fonts: {len(bank.fonts)}  (Bengali-capable: {n_bn}, trusted for Latin: {n_lat}); "
      f"families: {len({f.family for f in bank.fonts})} (each family is sampled equally often)\n")


FONT_SHEET_TEXT = "অ আ ক্ষ জ্ঞ স্ত্র র্ক ড় য় ২০২৪ Abc"


def make_font_sheets(bank, out_dir, per_page=30):
    """PNG pages listing every usable font with a sample line, to choose fonts for synth.exclude_fonts by eye.
    Returns the written paths. Only files named fonts_NN.png in out_dir are (over)written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    label = ImageFont.load_default()
    paths = []
    fonts = sorted(bank.fonts, key=lambda f: f.name.lower())
    for page, start in enumerate(range(0, len(fonts), per_page), 1):
        chunk = fonts[start:start + per_page]
        sheet = Image.new("RGB", (1000, 44 * len(chunk) + 8), "white")
        d = ImageDraw.Draw(sheet)
        for i, f in enumerate(chunk):
            text = FONT_SHEET_TEXT if f.has_latin else FONT_SHEET_TEXT.replace(" Abc", "")
            d.text((6, i * 44 + 16), f.name[:34], font=label, fill=(200, 0, 0) if not f.has_latin else (0, 0, 0))
            d.text((250, i * 44 + 4), text, font=bank.pil(f, 30), fill="black")
        p = out_dir / f"fonts_{page:02d}.png"
        sheet.save(p)
        paths.append(p)
    return paths


def inputs_report(bank, corpus, cfg, out=sys.stdout):
    print_font_report(bank, out)
    w = out.write
    w(f"corpus files: {len(corpus.files)}  train lines {corpus.size('train')}  val lines {corpus.size('val')}\n")
    w(f"English words available for mixing: {len(corpus.en_words)}\n")
    w(f"corpus lines dropped: {corpus.dropped['heading']} wiki headings, {corpus.dropped['foreign_chars']} lines with characters "
      f"outside the dictionary set (Arabic, CJK, ... see synth.corpus_drop_foreign_chars)\n")
    bg = load_backgrounds(abs_path(cfg["backgrounds_dir"]) if cfg.get("backgrounds_dir") else None)
    w(f"background images: {len(bg)} (procedural backgrounds are used when 0)\n")


def check_inputs(master, cfg, bank, corpus):
    """Hard errors (exit) and warnings about the inputs."""
    errors, warns = [], []
    n_bn = sum(f.bn_ok for f in bank.fonts)
    if n_bn == 0:
        errors.append(f"no Bengali-capable font in {abs_path(cfg['fonts_dir'])} (see --check-inputs for the reasons)")
    elif n_bn < 5:
        warns.append(f"only {n_bn} Bengali font(s); the recognizer will overfit to their shapes. Aim for 10+ families.")
    if not any(f.has_latin for f in bank.fonts):
        errors.append("no font with Latin glyphs; English text cannot be drawn")
    if not bengali_shaping_available():
        errors.append("this Pillow build has no raqm/HarfBuzz layout, so Bengali conjuncts would be drawn wrong. "
                      "Install a Pillow wheel with raqm support (pip wheels include it) or libraqm.")
    return errors, warns


def label_name(cfg, stage, split):
    """Label file of one stage and split. Detection pages made with det.boxes: false carry no polygons, so their file is
    det_<split>_pages.txt (image <TAB> JSON string of the page text), not a PaddleOCR detection label."""
    if stage == "det" and not cfg["det"].get("boxes", True):
        return f"det_{split}_pages.txt"
    return f"{stage}_{split}.txt"


def resolve_stages(cfg, cli_stage=None):
    """Stages to generate: the --stage flag wins, else synth.stages in the config (default both)."""
    if cli_stage:
        return ["rec", "det"] if cli_stage == "all" else [cli_stage]
    enabled = cfg.get("stages", {})
    return [s for s in ("rec", "det") if enabled.get(s, True)]


def build_jobs(stage, counts):
    return [(stage, (split, i)) for split, n in (("train", counts[0]), ("val", counts[1])) for i in range(n)]


def run_jobs(stage, counts, workers, init_args, label):
    jobs = build_jobs(stage, counts)
    results = []
    t0 = time.time()
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None
    if workers <= 1:
        _init_worker(*init_args)
        it = map(_run_job, jobs)
        pool = None
    else:
        pool = mp.Pool(workers, initializer=_init_worker, initargs=init_args)
        it = pool.imap_unordered(_run_job, jobs, chunksize=16)
    if tqdm:
        it = tqdm(it, total=len(jobs), desc=label, unit="img")
    for r in it:
        results.append(r)
    if pool:
        pool.close()
        pool.join()
    results.sort(key=lambda r: (r[0][0] != "train", r[0][1]))
    print(f"{label}: {len(jobs)} jobs in {time.time() - t0:.0f}s")
    return results


def write_labels(out_dir, stage, results, meta_dir):
    counts = {}
    for split in ("train", "val"):
        rows = [r for (sp, _), r in results if sp == split and r["ok"]]
        counts[split] = len(rows)
        if not rows:
            continue
        boxed = stage != "det" or "label" in rows[0]
        name = f"{stage}_{split}.txt" if boxed else f"det_{split}_pages.txt"
        with open(out_dir / name, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                body = r["text"] if stage == "rec" else r["label"] if boxed else json.dumps(r["page_text"], ensure_ascii=False)
                f.write(f"{r['path']}\t{body}\n")
    if stage == "det" and any("label" in r for _, r in results if r["ok"]):
        with open(meta_dir / "det_layout.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for (sp, _), r in results:
                if r["ok"]:
                    f.write(json.dumps({"image": r["path"], **r["layout"]}, ensure_ascii=False) + "\n")
    if stage == "rec":
        with open(meta_dir / "meta_rec.tsv", "w", encoding="utf-8", newline="\n") as f:
            f.write("path\tkind\tfonts\tfont_size\twidth\theight\n")
            for (sp, _), r in results:
                if r["ok"]:
                    f.write(f"{r['path']}\t{r['kind']}\t{r['fonts']}\t{r['size']}\t{r['w']}\t{r['h']}\n")
    return counts


def stage_report(stage, results, counts_req, master, cfg, rep):
    """Append the report lines for one stage; returns a dict of measurements used by punct_policy_notes()."""
    measured = {}
    ok = [r for _, r in results if r["ok"]]
    rej = collections.Counter()
    for _, r in results:
        rej.update(r["rejects"])
    rep.append(f"\n=== {stage.upper()} ===")
    rep.append(f"requested: train {counts_req[0]} + val {counts_req[1]}; produced: {len(ok)}; "
               f"samples that failed all attempts: {len(results) - len(ok)}")
    if "language_percent" in cfg[stage]:
        percent = cfg[stage]["language_percent"]
        for split, count in zip(("train", "val"), counts_req):
            bn = bengali_target(count, percent)
            actual = collections.Counter(line_kind(r["text"] if stage == "rec" else r["page_text"])
                                         for (sp, _), r in results if sp == split and r["ok"])
            for lang, target in (("bengali", bn), ("english", count - bn)):
                missing = target - actual[lang]
                rep.append(f"{split} {lang}: target {target}, actual {actual[lang]}"
                           + (f" (WARNING: shortfall {missing})" if missing else ""))
    if rej:
        rep.append("internal rejections (a retry followed each, not a defect): " +
                   ", ".join(f"{k}={v}" for k, v in rej.most_common()))
    if not ok:
        return measured
    word = cfg.get("unit", "line") == "word"
    if stage == "rec":
        kinds = collections.Counter(r["kind"] for r in ok)
        rep.append("text kinds: " + ", ".join(f"{k}={v} ({v / len(ok):.0%})" for k, v in kinds.most_common()))
        lens = [len(r["text"]) for r in ok]
        asp = [r["w"] / r["h"] for r in ok]
        if word:
            rep.append(f"unit: word (punct policy: {cfg.get('punct', 'split')})")
            rep.append("crop width px:  " + describe([r["w"] for r in ok]))
            rep.append("crop height px: " + describe([r["h"] for r in ok]))
            texts = [r["text"] for r in ok if r["kind"] != "punct"]
            rep.append(f"distinct words: {len(set(texts))} of {len(texts)} word crops "
                       f"(a corpus chunk is drawn, then one word of it, so frequent words repeat)")
            n_punct_only = sum(r["kind"] == "punct" for r in ok)
            with_punct = sum(1 for r in ok if r["kind"] != "punct" and (split_punct(r["text"])[0] or split_punct(r["text"])[2]))
            measured.update(rec_n=len(ok), rec_punct_only=n_punct_only, rec_with_attached_punct=with_punct)
            rep.append(f"punctuation-only crops: {n_punct_only} ({n_punct_only / len(ok):.1%}); "
                       f"word crops carrying punctuation: {with_punct} ({with_punct / len(ok):.1%})")
        rep.append("label length in code points: " + describe(lens))
        rep.append(f"crop aspect w/h: {describe(asp)}   (rec input is {master['rec']['image_width']}x"
                   f"{master['rec']['image_height']} = {master['rec']['image_width'] / master['rec']['image_height']:.2f}; "
                   f"wider crops are squeezed horizontally)")
        fonts = collections.Counter()
        for r in ok:
            fonts.update(r["fonts"].split("+"))
        rep.append("font usage: " + ", ".join(f"{k}={v}" for k, v in fonts.most_common()))
        chars = collections.Counter(c for r in ok for c in r["text"])
        bn_assigned = set(BN_CONSONANTS)
        rare = sorted(c for c in bn_assigned if chars[c] < 30)
        rep.append(f"distinct characters: {len(chars)}; Bengali consonants seen fewer than 30 times: "
                   f"{''.join(rare) or 'none'}")
        slices = collections.Counter(n for r in ok for n in slice_names(r["text"]))
        rep.append("by script (same slices the evaluation will use): " +
                   ", ".join(f"{k}={v}" for k, v in slices.most_common()))
    elif not cfg["det"].get("boxes", True):
        rep.append("synth.det.boxes is false: no polygon was computed or written. Pages come with a page transcript only "
                   "(det_<split>_pages.txt); this is NOT a detection training set.")
        rep.append("page size: " + describe([r["w"] for r in ok]) + " (width)  " + describe([r["h"] for r in ok]) + " (height)")
        rep.append("page transcript length in characters: " + describe([len(r["page_text"]) for r in ok]))
    else:
        rep.append("boxes per page: " + describe([r["boxes"] for r in ok]))
        rep.append("page size: " + describe([r["w"] for r in ok]) + " (width)  " + describe([r["h"] for r in ok]) + " (height)")
        kinds = collections.Counter(k for r in ok for k in r["kinds"])
        rep.append("text kinds over boxes: " + ", ".join(f"{k}={v}" for k, v in kinds.most_common()))
        if word:
            sizes = [sz for r in ok for sz in r["box_sizes"]]
            n_box, n_ign = sum(r["boxes"] for r in ok), sum(r["ignored"] for r in ok)
            n_p, n_pi = sum(r["punct_boxes"] for r in ok), sum(r["punct_ignored"] for r in ok)
            rep.append(f"unit: word (punct policy: {cfg.get('punct', 'split')})")
            rep.append("polygon width px:  " + describe([a for a, _ in sizes]))
            rep.append("polygon height px: " + describe([b for _, b in sizes]))
            rep.append(f"polygons marked '###' (under {DET_MIN_TEXT_SIZE} px on a side, ignored by DB training): "
                       f"{n_ign} of {n_box} ({n_ign / n_box:.1%}); punctuation polygons: {n_p} ({n_p / n_box:.1%} of all), "
                       f"{n_pi} of them ignored")
            measured.update(det_boxes=n_box, det_ignored=n_ign, det_punct=n_p, det_punct_ignored=n_pi)
    return measured


def punct_policy_notes(cfg, measured):
    """Text for generation_report.txt that helps choosing synth.punct, with this run's measured numbers."""
    pol = cfg.get("punct", DEFAULT_PUNCT)
    lines = ["", "=== PUNCTUATION POLICY (synth.punct) ===", f"this run used: {pol}",
             "                       attach                                 split",
             "  one unit is          a word with its marks (\"দেশ।\")        the word alone; marks are separate units",
             "  detection boxes      no tiny boxes (danda rides on the     danda/comma polygons are narrower than 8 px",
             "                       word's box)                           and become '###': never learned as text",
             "  recognition labels   word + mark must be read together     the same word has one label whatever follows",
             "  page text            danda arrives glued to its word       danda must be reassembled by the reading-order",
             "                                                             helper, and only if the detector finds it",
             "  risk                 label vocabulary multiplies           inference crops that contain a danda were never",
             "                       (word x mark combinations)            seen with one in training"]
    if pol == "split" and "det_boxes" in measured:
        m = measured
        lines.append(f"measured here (det): {m['det_punct']} of {m['det_boxes']} polygons are punctuation; "
                     f"{m['det_punct_ignored']} of those are under 8 px and therefore ignored")
    if pol == "split" and "rec_n" in measured:
        lines.append(f"measured here (rec): {measured['rec_punct_only']} of {measured['rec_n']} crops are punctuation only "
                     f"(synth.word.punct_only_share sets this)")
    if pol == "attach" and "rec_n" in measured:
        lines.append(f"measured here (rec): {measured['rec_with_attached_punct']} of {measured['rec_n']} crops carry punctuation")
    lines.append("not measured: how often the trained detector's boxes absorb an adjacent danda. Decide with real data: "
                 "run eval_pages.py once with each policy.")
    return lines

def make_preview(stage, cfg, n, out_path, bank):
    results = []
    for i in range(n):
        res = (make_rec if stage == "rec" else make_det)(("train", i), keep_image=True)
        if res["ok"]:
            results.append(res)
    if not results:
        sys.exit("preview: no sample could be produced")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    label_font = next((f for f in bank.fonts if f.bn_ok and f.has_latin), bank.fonts[0])
    if stage == "rec":
        rows = []
        for r in results:
            im = r["image"]
            s = 64 / im.height
            im = im.resize((min(900, max(8, int(im.width * s))), 64))
            lab = Image.new("RGB", (900, 30), "white")
            plan = bank.plan(r["text"], random.Random(0))
            if plan:
                x, dd = 4, ImageDraw.Draw(lab)
                for run, info in plan:
                    f = bank.pil(info, 20)
                    dd.text((x, 24), run, font=f, fill="black", anchor="ls")
                    x += f.getlength(run)
            row = Image.new("RGB", (900, 96), (235, 235, 235))
            row.paste(im, (0, 0))
            row.paste(lab, (0, 66))
            rows.append(row)
        sheet = Image.new("RGB", (900, 98 * len(rows)), "white")
        for i, row in enumerate(rows):
            sheet.paste(row, (0, i * 98))
    else:
        tiles = []
        for r in results:
            im = r["image"].copy()
            d = ImageDraw.Draw(im)
            for a in r["anns"]:
                d.polygon([tuple(p) for p in a["points"]],
                          outline=(0, 90, 255) if a["transcription"] == "###" else (255, 0, 0))
            s = 640 / im.width
            tiles.append(im.resize((640, max(8, int(im.height * s)))))
        cols = 2
        rows_n = (len(tiles) + cols - 1) // cols
        rh = max(t.height for t in tiles)
        sheet = Image.new("RGB", (640 * cols, rh * rows_n), "white")
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * 640, (i // cols) * rh))
    sheet.save(out_path)
    return out_path


class GenerationError(Exception):
    """Raised for problems the user can fix (bad inputs, existing output). The CLI turns it into an exit message."""


def prepare(master, cfg, stages):
    """Validate the synth config, load fonts and corpus, build the text samplers.

    `cfg` is a (modified) copy of master["synth"]. Returns a context dict; `ctx["errors"]` non-empty means generation
    is not possible (the messages say why). Nothing is written.
    """
    problems = validate_cfg(cfg)
    if problems:
        raise GenerationError("synth config problems:\n  " + "\n  ".join(problems))
    derive_max_aspect(master, cfg)
    fonts_dir, corpus_dir = abs_path(cfg["fonts_dir"]), abs_path(cfg["corpus_dir"])
    bank = FontBank.from_cfg(cfg)
    t0 = time.time()
    corpus = Corpus(corpus_dir, cfg["val_percent"], cfg["nukta_form"], cfg["max_corpus_lines"],
                    cfg.get("corpus_drop_foreign_chars", True))
    print(f"loaded corpus in {time.time() - t0:.1f}s")
    errors, warns = check_inputs(master, cfg, bank, corpus)
    samplers = {}
    try:
        samplers = build_samplers(cfg, corpus, stages)
    except ValueError as e:
        errors.append(str(e))
    return dict(master=master, cfg=cfg, stages=list(stages), bank=bank, corpus=corpus, samplers=samplers,
                errors=errors, warns=warns, fonts_dir=fonts_dir, corpus_dir=corpus_dir,
                data_dir=abs_path(master["paths"]["data_dir"]))


def _require_ready(ctx):
    for m in ctx["warns"]:
        print("WARNING:", m)
    if ctx["errors"]:
        raise GenerationError("\n  ".join(ctx["errors"]) + f"\nFonts folder: {ctx['fonts_dir']}; corpus folder: "
                              f"{ctx['corpus_dir']}. Run with --check-inputs for details.")


def _out_dir(ctx, run):
    cfg, data_dir = ctx["cfg"], ctx["data_dir"]
    out_dir = abs_path(cfg["output_root"]) / run
    try:
        out_dir.relative_to(data_dir)
    except ValueError:
        raise GenerationError(f"synth.output_root must be inside paths.data_dir ({data_dir}); "
                              "label paths are relative to it.") from None
    return out_dir


def _init_args(ctx, out_dir):
    cfg = ctx["cfg"]
    return (cfg, ctx["samplers"], str(ctx["data_dir"]), str(out_dir))


def run_preview(ctx, n, run="preview"):
    """Draw n samples per stage into <output_root>/_preview/<stage>.png (overwritten each time). Returns the paths."""
    _require_ready(ctx)
    cfg = ctx["cfg"]
    _init_worker(*_init_args(ctx, _out_dir(ctx, run)))
    paths = []
    for stage in ctx["stages"]:
        out = abs_path(cfg["output_root"]) / "_preview" / f"{stage}.png"
        paths.append(make_preview(stage, cfg, n, out, ctx["bank"]))
    return paths


def label_targets(ctx, out_dir):
    """Label files this run will write, as {path: stage}. In 'flat' layout they sit at the data root."""
    base = ctx["data_dir"] if ctx["cfg"].get("layout", "run") == "flat" else out_dir
    return {base / label_name(ctx["cfg"], stage, split): stage
            for stage in ctx["stages"] for split, n in (("train", ctx["cfg"][stage]["count"]),
                                                         ("val", ctx["cfg"][stage]["val_count"])) if n > 0}


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(ctx, out_dir, run, produced):
    """manifest.json: everything the trainer must know to accept this run. Read by Paddle_OCR's check_data.py."""
    cfg, master = ctx["cfg"], ctx["master"]
    label_dir = ctx["data_dir"] if cfg.get("layout", "run") == "flat" else out_dir
    labels = {}
    chars = set()
    for path, stage in label_targets(ctx, out_dir).items():
        if not path.exists():
            continue
        labels[path.name] = _sha256_file(path)
        if stage == "rec":
            for line in path.read_text(encoding="utf-8").splitlines():
                if "\t" in line:
                    chars.update(line.split("\t", 1)[1])
    dict_path = cfg.get("dictionary_path")
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "generator_version": GENERATOR_VERSION,
        "run": run,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "normalization": cfg["nukta_form"],
        "unit": cfg.get("unit", "line"),
        "punct": cfg.get("punct", DEFAULT_PUNCT),
        "seed": cfg["seed"],
        "layout": cfg.get("layout", "run"),
        "label_prefix": (cfg.get("label_prefix") or "").strip("/"),
        "stages": ctx["stages"],
        "det_boxes": bool(cfg["det"].get("boxes", True)) if "det" in ctx["stages"] else None,
        "samples": {stage: {"train": cfg[stage]["count"], "val": cfg[stage]["val_count"]} for stage in ctx["stages"]},
        "rec_geometry": {k: master["rec"][k] for k in ("image_height", "image_width", "max_text_length")},
        "charset_size": len(chars),
        "charset_sha256": hashlib.sha256("".join(sorted(chars)).encode("utf-8")).hexdigest() if chars else None,
        "dictionary_sha256": _sha256_file(abs_path(dict_path)) if dict_path and abs_path(dict_path).exists() else None,
        "label_files_sha256": labels,
    }
    (label_dir / MANIFEST_NAME).write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def run_generation(ctx, workers, run):
    """Generate the dataset. Never overwrites: the run folder must not exist and, in 'flat' layout, none of the label
    files at the data root may exist. Returns the run folder."""
    _require_ready(ctx)
    cfg, master, bank, corpus = ctx["cfg"], ctx["master"], ctx["bank"], ctx["corpus"]
    out_dir = _out_dir(ctx, run)
    if out_dir.exists():
        raise GenerationError(f"{out_dir} already exists; refusing to touch it. Use another run name or remove it yourself.")
    flat = cfg.get("layout", "run") == "flat"
    existing = [p for p in label_targets(ctx, out_dir) if p.exists()]
    if existing:
        raise GenerationError("refusing to overwrite existing label files:\n  " + "\n  ".join(map(str, existing)) +
                              "\nMove them away yourself, or set synth.layout: run to write into the run folder instead.")
    out_dir.mkdir(parents=True)
    label_dir = ctx["data_dir"] if flat else out_dir
    init_args = _init_args(ctx, out_dir)
    rep = [f"synthetic data run '{run}'  seed={cfg['seed']}  nukta_form={cfg['nukta_form']}  layout={cfg['layout']}  "
           f"unit={cfg.get('unit', 'line')}  punct={cfg.get('punct', 'split')}",
           f"fonts: {len(bank.fonts)} usable ({sum(f.bn_ok for f in bank.fonts)} Bengali-capable) from {ctx['fonts_dir']}",
           f"corpus: {len(corpus.files)} file(s) train {corpus.size('train')} val {corpus.size('val')}",
           "synth config used:", yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)]
    for stage in ctx["stages"]:
        rep.append(f"augmentations used for {stage}:")
        rep += build_pipeline(cfg, stage).describe()
    snippet, measured = [], {}
    for stage in ctx["stages"]:
        c = cfg[stage]
        counts = (c["count"], c["val_count"])
        results = run_jobs(stage, counts, workers, init_args, f"synth {stage}")
        produced = write_labels(label_dir, stage, results, out_dir)  # meta file always stays in the run folder
        measured.update(stage_report(stage, results, counts, master, cfg, rep))
        where = label_dir.relative_to(ROOT).as_posix() if label_dir.is_relative_to(ROOT) else str(label_dir)
        snippet.append(f"  {stage}: {where}/{label_name(cfg, stage, 'train')} ({produced['train']} samples), "
                       f"{where}/{label_name(cfg, stage, 'val')} ({produced['val']} samples, synthetic: for debugging only)")
    if cfg.get("unit", "line") == "word":
        rep += punct_policy_notes(cfg, measured)
    rep.append("\nLabel files written:")
    rep += snippet
    manifest = write_manifest(ctx, out_dir, run, produced)
    rep.append(f"\nmanifest: {label_dir / MANIFEST_NAME}  (normalization={manifest['normalization']}, unit={manifest['unit']}, "
               f"punct={manifest['punct']}, charset {manifest['charset_size']} characters)")
    rep.append("  Next: python -m source.core.export_to_trainer --run " + run + " --trainer-data <Paddle_OCR>/source/data")
    rep.append("  In Paddle_OCR add the copied label files to rec.train_labels / det.train_labels (train_ratios must be <= 1.0).")
    text = "\n".join(rep)
    (out_dir / "generation_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="master config (default source/config/cfg_synth.yml)")
    ap.add_argument("--stage", choices=["rec", "det", "all"], default=None,
                    help="which data to make; default: synth.stages in the config (rec and det both on unless you turned one off)")
    ap.add_argument("--boxes", action=argparse.BooleanOptionalAction, default=None,
                    help="det pages: compute and write polygons (default: synth.det.boxes). --no-boxes writes page transcripts only")
    ap.add_argument("--check-inputs", action="store_true", help="report fonts and corpus, then exit (writes nothing)")
    ap.add_argument("--preview", type=int, default=0, metavar="N",
                    help="draw N samples into <output_root>/_preview/<stage>.png and exit (no dataset is written)")
    ap.add_argument("--font-sheet", action="store_true",
                    help="write <output_root>/_preview/fonts_NN.png (every usable font with a sample line) and exit")
    ap.add_argument("--run-name", default=None, help="output folder name under synth.output_root")
    ap.add_argument("--layout", choices=["run", "flat"], default=None, help="override synth.layout")
    ap.add_argument("--noise-level", choices=LEVELS, default=None, help="override both stages' noise_level (a preset, or custom = use the augmentations tables)")
    ap.add_argument("--list-augmentations", action="store_true", help="print every augmentation with its defaults and exit")
    ap.add_argument("--unit", choices=list(SYNTH_UNITS), default=None,
                    help="line: one text line per crop/polygon (default). word: one word per crop/polygon")
    ap.add_argument("--punct", choices=list(SYNTH_PUNCT_POLICIES), default=None,
                    help="word unit only. split: marks are their own units. attach: marks stay with their word")
    ap.add_argument("--rec-count", type=int, default=None)
    ap.add_argument("--det-count", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    if args.list_augmentations:
        print("\n".join(describe_all()))
        return

    master = load_master(args.config)
    cfg = yaml.safe_load(yaml.safe_dump(master["synth"]))  # deep copy
    if args.rec_count is not None:
        cfg["rec"]["count"] = args.rec_count
    if args.det_count is not None:
        cfg["det"]["count"] = args.det_count
    if args.boxes is not None:
        cfg["det"]["boxes"] = args.boxes
    if args.layout:
        cfg["layout"] = args.layout
    if args.unit:
        cfg["unit"] = args.unit
    if args.punct:
        cfg["punct"] = args.punct
    if args.noise_level:
        cfg["rec"]["noise_level"] = cfg["det"]["noise_level"] = args.noise_level
    workers = args.workers if args.workers is not None else cfg["workers"]
    stages = resolve_stages(cfg, args.stage)
    if not stages:
        sys.exit("ERROR: synth.stages turns both rec and det off; nothing to generate")
    try:
        ctx = prepare(master, cfg, stages)
        if args.check_inputs:
            inputs_report(ctx["bank"], ctx["corpus"], cfg)
            for m in ctx["warns"]:
                print("WARNING:", m)
            for m in ctx["errors"]:
                print("ERROR:", m)
            sys.exit(1 if ctx["errors"] else 0)
        if args.font_sheet:
            for p in make_font_sheets(ctx["bank"], abs_path(cfg["output_root"]) / "_preview"):
                print(f"font sheet written: {p}")
            return
        if args.preview:
            for p in run_preview(ctx, args.preview):
                print(f"preview written: {p}")
            return
        run_generation(ctx, workers, args.run_name or cfg["run_name"])
    except GenerationError as e:
        sys.exit(f"ERROR: {e}")


if __name__ == "__main__":
    main()
