#!/usr/bin/env python3
"""Pre-flight check for PaddleOCR label files (read-only on your data) + dictionary builder.

Run this from the workspace root, before training, on the machine that holds the data:

    python -m source.service.check_data --stage rec --build-dict   # build source/data/rec_dict.txt, then validate
    python -m source.service.check_data --stage all                # validate det and rec labels from cfg_train.yml

It reports, but never fixes or rewrites labels. The only file it can create is the dictionary
(refuses to overwrite a different existing one unless --overwrite-dict) and the report file.

Why the checks matter (all verified in PaddleOCR v3.7.0 source):
  * a recognition line longer than Global.max_text_length is silently DROPPED (BaseRecLabelEncode.encode);
  * characters missing from the dictionary are silently SKIPPED (same function);
  * the NRTR head also drops lines with length >= max_text_length - 1 (NRTRLabelEncode);
  * only the first tab splits the line, so a tab inside a label truncates it silently (SimpleDataSet);
  * the CTC head sees a fixed 40 time steps in training (rec_lcnetv3.py), and CTC needs
    length + number_of_adjacent_repeats steps, so longer lines cannot be aligned;
  * a detection box whose bounding box is smaller than 8 px on either side is ignored (MakeShrinkMap).
"""
import argparse
import collections
import hashlib
import json
import string
import sys
import unicodedata
from pathlib import Path

try:
    from PIL import Image  # only dependency: image size / readability (PaddleOCR already requires Pillow)
except ImportError:  # pragma: no cover
    Image = None

from source.constants.ocr_constants import (
    MANIFEST_NAME,
    MANIFEST_SCHEMA,
    CTC_STEPS,
    DET_MAX_SIDE_LIMIT,
    DET_MIN_TEXT_SIZE,
    EXTRA_PUNCTUATION,
    NUKTA,
    NUKTA_BASES,
    PRECOMPOSED_NUKTA,
    ZWJ,
    ZWNJ,
)
from source.utils.common import DEFAULT_MASTER, abs_path, describe, load_master, reports_root
from source.utils.text.unicode_text import category, is_bengali, is_digit, slice_names


class Report:
    """Collects lines, prints them, and writes them to a file at the end."""

    def __init__(self):
        self.lines = []

    def add(self, text=""):
        self.lines.append(text)
        print(text)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


class Problems:
    """Keeps a count for every problem type and the first few examples."""

    def __init__(self, max_show):
        self.max_show = max_show
        self.counts = collections.Counter()
        self.examples = collections.defaultdict(list)
        self.severity = {}

    def add(self, kind, detail, severity="ERROR"):
        self.counts[kind] += 1
        self.severity[kind] = severity
        if len(self.examples[kind]) < self.max_show:
            self.examples[kind].append(detail)

    def errors(self):
        return sum(c for k, c in self.counts.items() if self.severity[k] == "ERROR")

    def dump(self, rep, title):
        rep.add(f"\n--- {title}: problems ---")
        if not self.counts:
            rep.add("none found")
            return
        for kind, count in self.counts.most_common():
            rep.add(f"[{self.severity[kind]}] {kind}: {count}")
            for ex in self.examples[kind]:
                rep.add(f"      e.g. {ex}")


# --------------------------------------------------------------------------- dictionary
def bengali_block_chars():
    """All ASSIGNED code points of the Bengali block (unassigned ones are skipped)."""
    out = []
    for cp in range(0x0980, 0x0A00):
        try:
            unicodedata.name(chr(cp))
        except ValueError:
            continue
        out.append(chr(cp))
    return out


def build_dictionary(train_files, rep):
    chars = set(bengali_block_chars())
    chars.update(string.ascii_letters + string.digits + string.punctuation + EXTRA_PUNCTUATION)
    chars.update([ZWNJ, ZWJ])  # kept on purpose: ZWJ/ZWNJ change Bengali conjunct shapes
    from_labels = set()
    for f in train_files:
        with open(f, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    from_labels.update(parts[1])
    from_labels.discard(" ")  # space is added by Global.use_space_char, never listed in the file
    # Non-printable characters (e.g. U+200B zero-width space, control codes) are NOT added: they are reported
    # as "not in dictionary" instead, so a stray invisible character is noticed rather than learned.
    extra = sorted(c for c in from_labels if c not in chars and c.isprintable())
    chars.update(extra)
    chars.discard(" ")
    ordered = sorted(chars)
    rep.add(f"dictionary: {len(ordered)} characters "
            f"({sum(is_bengali(c) for c in ordered)} Bengali, {len(extra)} added from training labels beyond the base set)")
    if extra:
        rep.add("  added from labels: " + " ".join(f"U+{ord(c):04X}" for c in extra[:40]) + (" ..." if len(extra) > 40 else ""))
    return ordered


def write_dictionary(chars, path, overwrite, rep):
    text = "\n".join(chars) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            rep.add(f"dictionary already up to date: {path}")
            return
        if not overwrite:
            raise SystemExit(f"ERROR: {path} exists and differs from the rebuilt dictionary. "
                             "Compare them, then rerun with --overwrite-dict if you want to replace it.")
    path.write_text(text, encoding="utf-8")
    rep.add(f"dictionary written: {path}")


def load_dictionary(path, use_space):
    with open(path, "r", encoding="utf-8") as f:
        chars = [l.rstrip("\n").rstrip("\r") for l in f.read().split("\n") if l != ""]
    bad = [c for c in chars if len(c) != 1]
    if bad:
        raise SystemExit(f"ERROR: dictionary lines must be exactly one code point; offending lines: {bad[:5]}")
    s = set(chars)
    if len(s) != len(chars):
        raise SystemExit("ERROR: dictionary contains duplicate characters")
    if use_space:
        s.add(" ")
    return s


# --------------------------------------------------------------------------- recognition
def read_image_size(path, deep):
    with Image.open(path) as im:
        if deep:
            im.load()
        return im.size


def check_rec(files, split, data_dir, dict_set, rc, check_images, deep, max_show, rep):
    mtl, height, width = int(rc["max_text_length"]), int(rc["image_height"]), int(rc["image_width"])
    pr = Problems(max_show)
    lengths, ratios, need_steps = [], [], []
    slices = collections.Counter()
    char_counts = collections.Counter()
    paths, texts = set(), set()
    total = usable = squeezed = 0
    nfc_changed = precomposed = decomposed = zw_labels = 0

    for f in files:
        with open(f, "rb") as fh:
            raw_lines = fh.read().split(b"\n")
        for no, raw in enumerate(raw_lines, 1):
            if not raw.strip():
                continue
            total += 1
            where = f"{Path(f).name}:{no}"
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                pr.add("not valid UTF-8", where)
                continue
            if line.count("\t") != 1:
                pr.add("line does not have exactly one tab (path<TAB>text)", f"{where}: {line[:60]!r}")
                continue
            rel, text = line.split("\t")
            if "\r" in text:
                pr.add("carriage return inside label", where)
                text = text.replace("\r", "")
            if not text.strip():
                pr.add("empty label", where)
                continue
            if text != text.strip():
                pr.add("label has leading/trailing whitespace (kept as part of the label)", f"{where}: {text!r}", "WARN")

            paths.add(rel)
            texts.add(text)
            char_counts.update(text)
            slices.update(slice_names(text))
            if unicodedata.normalize("NFC", text) != text:
                nfc_changed += 1
            precomposed += sum(text.count(c) for c in PRECOMPOSED_NUKTA)
            decomposed += sum(text.count(b + NUKTA) for b in NUKTA_BASES)
            zw_labels += (ZWJ in text) or (ZWNJ in text)

            if check_images:
                p = Path(data_dir) / rel
                if not p.exists():
                    pr.add("image file missing", f"{where}: {p}")
                    continue
                try:
                    w, h = read_image_size(p, deep)
                except Exception as e:  # unreadable or corrupt image
                    pr.add("image unreadable", f"{where}: {p} ({type(e).__name__})")
                    continue
                if h <= 0 or w <= 0:
                    pr.add("image has zero size", f"{where}: {p}")
                    continue
                ratios.append(w / h)
                if w / h * height > width:
                    squeezed += 1

            enc = [c for c in text if c in dict_set]
            lengths.append(len(text))
            missing = sorted({c for c in text if c not in dict_set})
            if missing:
                pr.add("characters not in dictionary (PaddleOCR silently skips them)",
                       f"{where}: {' '.join('U+%04X' % ord(c) for c in missing)}")
            dropped = False
            if len(text) > mtl:
                pr.add(f"label longer than max_text_length={mtl} (sample silently dropped)", f"{where}: {len(text)} code points")
                dropped = True
            elif not enc:
                pr.add("no label character is in the dictionary (sample dropped)", where)
                dropped = True
            elif len(enc) >= mtl - 1:
                pr.add(f"label length >= max_text_length-1={mtl - 1} (dropped by the NRTR head)", f"{where}: {len(enc)}")
                dropped = True
            if enc:
                need = len(enc) + sum(1 for a, b in zip(enc, enc[1:]) if a == b)
                need_steps.append(need)
                if need > CTC_STEPS:
                    pr.add(f"CTC cannot align: needs {CTC_STEPS + 1}+ time steps but training has {CTC_STEPS}",
                           f"{where}: needs {need}")
                    dropped = True
            if not dropped:
                usable += 1

    rep.add(f"\n===== RECOGNITION [{split}] =====")
    rep.add(f"label files: {[str(f) for f in files]}")
    rep.add(f"lines: {total}   usable for training (not dropped, CTC-alignable): {usable}")
    if total:
        rep.add(f"unique image paths: {len(paths)}   unique label texts: {len(texts)}")
    rep.add(f"label length (code points): {describe(lengths)}")
    rep.add(f"CTC steps needed (length + repeats; limit {CTC_STEPS}): {describe(need_steps)}")
    if ratios:
        nat = [r * height for r in ratios]
        rep.add(f"crop aspect ratio w/h: {describe([round(r, 2) for r in ratios])}")
        rep.add(f"natural width at height {height}px: {describe([round(x) for x in nat])}")
        rep.add(f"crops wider than image_width={width} at height {height} (would be squeezed): "
                f"{squeezed} ({100 * squeezed / len(ratios):.1f}%)")
    rep.add("slices (a line can be in 'digits' and another slice): " + ", ".join(f"{k}={v}" for k, v in sorted(slices.items())))
    rep.add(f"labels not NFC-normalized: {nfc_changed}")
    rep.add(f"nukta letters: precomposed (U+09DC/09DD/09DF) = {precomposed}, decomposed (base + U+09BC) = {decomposed}"
            "  <- NFC turns the precomposed form into the decomposed one; use one form everywhere")
    rep.add(f"labels containing ZWJ/ZWNJ: {zw_labels}")
    return pr, char_counts, paths, texts


def print_char_inventory(char_counts, dict_set, rep, report_dir, tag):
    by_cat = collections.defaultdict(list)
    for c, n in char_counts.items():
        by_cat[category(c)].append((c, n))
    rep.add(f"\ncharacter inventory [{tag}]: {len(char_counts)} distinct code points")
    for cat in ("bengali", "bengali-digit", "ascii-letter", "ascii-digit", "punctuation", "zero-width", "space", "other"):
        items = by_cat.get(cat, [])
        if items:
            rep.add(f"  {cat:14s} distinct={len(items):4d}  occurrences={sum(n for _, n in items)}")
    tsv = report_dir / f"data_check_chars_{tag}.tsv"
    with open(tsv, "w", encoding="utf-8") as f:
        f.write("code_point\tchar\tcategory\tcount\tin_dictionary\n")
        for c, n in sorted(char_counts.items(), key=lambda x: (-x[1], x[0])):
            shown = c if c.isprintable() and c != " " else repr(c)
            f.write(f"U+{ord(c):04X}\t{shown}\t{category(c)}\t{n}\t{c in dict_set}\n")
    rep.add(f"  full table: {tsv}")


# --------------------------------------------------------------------------- detection
def check_det(files, split, data_dir, check_images, deep, max_show, rep):
    pr = Problems(max_show)
    boxes_per_img, pts_hist = [], collections.Counter()
    sizes_w, sizes_h = [], []
    ignored = tiny = total_boxes = 0
    paths = set()
    total = usable = 0
    for f in files:
        with open(f, "rb") as fh:
            raw_lines = fh.read().split(b"\n")
        for no, raw in enumerate(raw_lines, 1):
            if not raw.strip():
                continue
            total += 1
            where = f"{Path(f).name}:{no}"
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                pr.add("not valid UTF-8", where)
                continue
            if line.count("\t") != 1:
                pr.add("line does not have exactly one tab (path<TAB>json)", f"{where}: {line[:60]!r}")
                continue
            rel, js = line.split("\t")
            try:
                anns = json.loads(js)
                assert isinstance(anns, list)
            except Exception:
                pr.add("label is not a valid JSON list", f"{where}: {js[:60]!r}")
                continue
            paths.add(rel)
            w = h = None
            if check_images:
                p = Path(data_dir) / rel
                if not p.exists():
                    pr.add("image file missing", f"{where}: {p}")
                    continue
                try:
                    w, h = read_image_size(p, deep)
                except Exception as e:
                    pr.add("image unreadable", f"{where}: {p} ({type(e).__name__})")
                    continue
                sizes_w.append(w)
                sizes_h.append(h)
            if not anns:
                pr.add("image has no boxes (sample dropped by DetLabelEncode)", where)
                continue
            ok = True
            for i, a in enumerate(anns):
                if not isinstance(a, dict) or "points" not in a or "transcription" not in a:
                    pr.add("box item lacks 'points' or 'transcription'", f"{where} box {i}")
                    ok = False
                    continue
                pts = a["points"]
                try:
                    xs = [float(q[0]) for q in pts]
                    ys = [float(q[1]) for q in pts]
                except Exception:
                    pr.add("box points are not [[x, y], ...]", f"{where} box {i}")
                    ok = False
                    continue
                total_boxes += 1
                pts_hist[len(pts)] += 1
                if a["transcription"] in ("###", "*"):
                    ignored += 1
                if len(pts) < 4:
                    pr.add("polygon has fewer than 4 points", f"{where} box {i}")
                    ok = False
                    continue
                area = 0.5 * abs(sum(xs[k] * ys[(k + 1) % len(pts)] - xs[(k + 1) % len(pts)] * ys[k] for k in range(len(pts))))
                if area <= 0:
                    pr.add("degenerate polygon (zero area)", f"{where} box {i}")
                    ok = False
                if w is not None and (min(xs) < 0 or min(ys) < 0 or max(xs) > w or max(ys) > h):
                    pr.add("polygon outside the image bounds", f"{where} box {i}: x[{min(xs):.0f},{max(xs):.0f}] y[{min(ys):.0f},{max(ys):.0f}] image {w}x{h}")
                    ok = False
                if min(max(xs) - min(xs), max(ys) - min(ys)) < DET_MIN_TEXT_SIZE and a["transcription"] not in ("###", "*"):
                    tiny += 1
            boxes_per_img.append(len(anns))
            usable += ok
    rep.add(f"\n===== DETECTION [{split}] =====")
    rep.add(f"label files: {[str(f) for f in files]}")
    rep.add(f"images (lines): {total}   without any problem: {usable}   boxes: {total_boxes}   '###' ignore boxes: {ignored}")
    rep.add(f"boxes per image: {describe(boxes_per_img)}")
    rep.add("polygon point counts: " + ", ".join(f"{k} pts={v}" for k, v in sorted(pts_hist.items())))
    if sizes_w:
        rep.add(f"image width:  {describe(sizes_w)}")
        rep.add(f"image height: {describe(sizes_h)}")
        big = sum(1 for a, b in zip(sizes_w, sizes_h) if max(a, b) > DET_MAX_SIDE_LIMIT)
        rep.add(f"images with a side > {DET_MAX_SIDE_LIMIT}px (shrunk by DetResizeForTest): {big}")
    rep.add(f"text boxes whose bounding box is < {DET_MIN_TEXT_SIZE}px on a side (silently ignored in training): {tiny}")
    return pr, paths


# --------------------------------------------------------------------------- manifests of synthetic runs
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_manifests(master, label_files, dict_path, rep):
    """Every label file that sits next to a manifest.json (a run exported by Synthetic_data/export_to_trainer.py) must agree
    with this project: same normalization form, same dictionary (when the run recorded one), unchanged label files.
    Returns the number of ERROR-level problems. Geometry differences are reported as warnings."""
    errors = 0
    folders = sorted({f.parent for f in label_files})
    found = [d for d in folders if (d / MANIFEST_NAME).exists()]
    rep.add("\n--- manifests of synthetic runs ---")
    if not found:
        rep.add("no manifest.json next to any label file (only real data, or runs made without a manifest)")
        return 0
    want_nukta = master.get("labels", {}).get("nukta_form", "nfc")
    for d in found:
        name = d.name
        try:
            m = json.loads((d / MANIFEST_NAME).read_text(encoding="utf-8"))
        except ValueError as e:
            rep.add(f"[{name}] ERROR: {MANIFEST_NAME} is not valid JSON ({e})")
            errors += 1
            continue
        if m.get("schema") != MANIFEST_SCHEMA:
            rep.add(f"[{name}] ERROR: manifest schema {m.get('schema')!r} is not supported (expected {MANIFEST_SCHEMA})")
            errors += 1
            continue
        rep.add(f"[{name}] generator {m.get('generator_version')}, unit={m.get('unit')}, punct={m.get('punct')}, seed={m.get('seed')}, "
                f"normalization={m.get('normalization')}")
        if m.get("normalization") != want_nukta:
            rep.add(f"[{name}] ERROR: normalization form mismatch: the run uses {m.get('normalization')!r}, labels.nukta_form in "
                    f"cfg_train.yml is {want_nukta!r}. The recognizer treats the two forms of ড় ঢ় য় as different labels.")
            errors += 1
        recorded = m.get("dictionary_sha256")
        if recorded:
            if dict_path is None or not Path(dict_path).exists():
                rep.add(f"[{name}] ERROR: the run recorded a dictionary hash but the trainer's dictionary does not exist yet")
                errors += 1
            elif sha256_file(dict_path) != recorded:
                rep.add(f"[{name}] ERROR: dictionary hash mismatch: the run was made for a dictionary with SHA-256 {recorded[:16]}..., "
                        f"{Path(dict_path).name} has {sha256_file(dict_path)[:16]}...")
                errors += 1
            else:
                rep.add(f"[{name}] dictionary hash matches")
        else:
            rep.add(f"[{name}] no dictionary hash recorded (charset {m.get('charset_size')} characters); "
                    "missing characters are counted by the label check above")
        for fname, digest in (m.get("label_files_sha256") or {}).items():
            fp = d / fname
            if not fp.exists():
                rep.add(f"[{name}] ERROR: {fname} is listed in the manifest but missing")
                errors += 1
            elif sha256_file(fp) != digest:
                rep.add(f"[{name}] ERROR: {fname} was changed after generation (checksum differs from the manifest)")
                errors += 1
        geo = m.get("rec_geometry") or {}
        mine = master.get("rec", {})
        diff = {k: (geo.get(k), mine.get(k)) for k in ("image_height", "image_width", "max_text_length") if geo.get(k) != mine.get(k)}
        if diff:
            rep.add(f"[{name}] warning: recognition geometry differs from cfg_train.yml (run, trainer): {diff}")
    return errors


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_MASTER))
    ap.add_argument("--stage", choices=["det", "rec", "all"], default="all")
    ap.add_argument("--build-dict", action="store_true", help="build the recognition dictionary from the training labels")
    ap.add_argument("--overwrite-dict", action="store_true", help="allow replacing an existing, different dictionary")
    ap.add_argument("--no-image-check", action="store_true", help="skip opening images (labels only)")
    ap.add_argument("--deep", action="store_true", help="fully decode every image (slower, catches truncated files)")
    ap.add_argument("--max-show", type=int, default=5, help="examples shown per problem type")
    ap.add_argument("--report-dir", default=None, help="where to write the report (default: <reports_root>/data_check)")
    args = ap.parse_args()

    if Image is None and not args.no_image_check:
        raise SystemExit("ERROR: Pillow is required for image checks (pip install pillow) or use --no-image-check")
    master = load_master(args.config)
    data_dir = abs_path(master["paths"]["data_dir"])
    report_dir = abs_path(args.report_dir) if args.report_dir else reports_root(master) / "data_check"
    rep = Report()
    rep.add(f"data_dir: {data_dir}")
    errors = 0
    stages = ["det", "rec"] if args.stage == "all" else [args.stage]

    for stage in stages:
        sc = master[stage]
        train_files = [abs_path(p) for p in sc["train_labels"]]
        val_files = [abs_path(p) for p in sc["val_labels"]]
        missing = [str(f) for f in train_files + val_files if not f.exists()]
        if missing:
            rep.add(f"\n[{stage}] label files not found: {missing}")
            errors += 1
            continue
        results = {}
        if stage == "rec":
            dict_path = abs_path(sc["dict_path"])
            if args.build_dict:
                write_dictionary(build_dictionary(train_files, rep), dict_path, args.overwrite_dict, rep)
            if not dict_path.exists():
                rep.add(f"\n[rec] dictionary missing: {dict_path}  (run with --build-dict)")
                errors += 1
                continue
            dict_set = load_dictionary(dict_path, bool(sc["use_space_char"]))
            rep.add(f"dictionary: {dict_path} ({len(dict_set)} entries incl. space={bool(sc['use_space_char'])})")
            report_dir.mkdir(parents=True, exist_ok=True)
            for split, files in (("train", train_files), ("val", val_files)):
                pr, chars, paths, texts = check_rec(files, split, data_dir, dict_set, sc, not args.no_image_check,
                                                    args.deep, args.max_show, rep)
                pr.dump(rep, f"rec {split}")
                print_char_inventory(chars, dict_set, rep, report_dir, split)
                errors += pr.errors()
                results[split] = (paths, texts)
            overlap_paths = results["train"][0] & results["val"][0]
            overlap_texts = results["train"][1] & results["val"][1]
            rep.add("\n--- train/val overlap (rec) ---")
            rep.add(f"identical image paths in both splits: {len(overlap_paths)}"
                    + ("  [ERROR: leakage]" if overlap_paths else ""))
            rep.add(f"identical label texts in both splits: {len(overlap_texts)} (information only; "
                    "this script cannot see which source page a crop came from, so split by page upstream)")
            errors += len(overlap_paths)
        else:
            for split, files in (("train", train_files), ("val", val_files)):
                pr, paths = check_det(files, split, data_dir, not args.no_image_check, args.deep, args.max_show, rep)
                pr.dump(rep, f"det {split}")
                errors += pr.errors()
                results[split] = paths
            overlap = results["train"] & results["val"]
            rep.add(f"\nidentical image paths in det train and val: {len(overlap)}" + ("  [ERROR: leakage]" if overlap else ""))
            errors += len(overlap)

    all_labels = [abs_path(p) for st in stages for p in master[st]["train_labels"] + master[st]["val_labels"]]
    errors += check_manifests(master, [f for f in all_labels if f.exists()], abs_path(master["rec"]["dict_path"]), rep)

    rep.add(f"\nTOTAL ERROR-level problems: {errors}")
    report_path = report_dir / "data_check_report.txt"
    rep.save(report_path)
    print(f"report written: {report_path}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
