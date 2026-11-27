"""Validate a PPOCRLabel `Label.txt` and convert it into this project's detection label file. No PaddlePaddle needed.

Input  (what PPOCRLabel writes; the tool itself is NOT in the PaddleOCR v3.7.0 source, so this format is taken from the
        PaddleOCR detection label format read in ppocr/data/imaug/label_ops.py and is tolerant about extra keys):
    <image path><TAB>[{"transcription": "...", "points": [[x, y], ...], "difficult": false}, ...]
Output (the file PaddleOCR trains on, same format the Synthetic_data generator writes):
    <image path relative to --base-dir><TAB>[{"transcription": "...", "points": [[x, y], ...]}, ...]

What is checked and done for every box (each action is counted in the report; nothing is silent):
  * points that are not numbers / fewer than 3 points / zero area            -> box rejected
  * coordinates outside the image by more than --tolerance px                -> box rejected; by less -> clamped to the image
  * polygon order: 4-point boxes are put in the canonical order (clockwise from the top-left corner; this also un-crosses a
    bow-tie); a polygon with more points keeps its order and is only reversed when counter-clockwise; a self-crossing
    polygon that cannot be repaired -> box rejected
  * transcription "###" or "*"                                                -> kept as "###" (ignore region)
  * "difficult": true  (--difficult ignore, default)                          -> becomes "###"
  * empty transcription (--empty ignore, default)                             -> becomes "###"
  * bounding box under 8 px on a side (what DB training ignores anyway)       -> becomes "###"
Per line: bad tab/JSON, duplicate image path, missing or unreadable image, an image outside --base-dir, or no usable box
-> the image is left out. Images with an EXIF rotation are counted (the labelled coordinates may then refer to a rotated
picture). The output file is never overwritten; without --out nothing is written (validation only; --strict refuses to write
when anything was rejected).

    python -m source.service.import_ppocrlabel --label source/data/my_pages/Label.txt --image-root source/data/my_pages \\
        --out source/data/det_real_train.txt
"""
import argparse
import collections
import sys
from pathlib import Path

from PIL import Image

from source.constants.ocr_constants import DET_IGNORE_TEXTS, DET_MIN_TEXT_SIZE
from source.utils.det import det_labels as dl
from source.utils.common import ROOT, abs_path, load_master

MAX_EXAMPLES = 12


def inside_workspace(path):
    try:
        Path(path).resolve().relative_to(ROOT)
        return True
    except ValueError:
        return False


def find_image(rel, image_root, label_dir):
    """First existing candidate: <image_root>/<rel>, <image_root>/<file name>, <label folder>/<rel>."""
    for cand in (image_root / rel, image_root / Path(rel).name, label_dir / rel):
        if cand.is_file():
            return cand
    return None


def convert_box(raw, width, height, args):
    """-> (box dict or None, [actions], (reject kind, detail) or None). `box` = {"points": [(x, y), ...], "text": str}."""
    actions = []
    if not isinstance(raw, dict):
        return None, actions, ("box is not a JSON object", "")
    try:
        pts = dl.parse_points(raw.get("points"))
    except dl.LabelError as e:
        return None, actions, ("points are not numbers or fewer than 3", str(e))
    pts = [p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    if len(pts) < 3:
        return None, actions, ("degenerate polygon", "fewer than 3 distinct points")
    x0, y0, x1, y1 = dl.bbox(pts)
    overflow = max(0 - x0, 0 - y0, x1 - width, y1 - height)
    if overflow > args.tolerance:
        return None, actions, ("outside the image", f"by {overflow:.1f}px (image {width}x{height})")
    if overflow > 0:
        pts = [(min(max(x, 0.0), float(width)), min(max(y, 0.0), float(height))) for x, y in pts]
        actions.append("clamped to the image")
    ordered = dl.order_clockwise(pts)  # before the area test: a bow-tie has a shoelace area of 0 until it is un-crossed
    if dl.area(ordered) <= 0:
        return None, actions, ("degenerate polygon", "zero area (all points on one line)")
    if not dl.is_simple(ordered):
        return None, actions, ("self-crossing polygon that cannot be repaired", "")
    if ordered != pts:
        actions.append("points reordered")
    pts = ordered
    text = str(raw.get("transcription", ""))
    ignore = text in DET_IGNORE_TEXTS
    if not ignore and args.difficult == "ignore" and raw.get("difficult") is True:
        ignore = True
        actions.append("difficult -> ###")
    if not ignore and args.empty == "ignore" and not text.strip():
        ignore = True
        actions.append("empty text -> ###")
    x0, y0, x1, y1 = dl.bbox(pts)
    if not ignore and min(x1 - x0, y1 - y0) < DET_MIN_TEXT_SIZE:
        ignore = True
        actions.append(f"under {DET_MIN_TEXT_SIZE}px -> ###")
    return {"points": pts, "text": "###" if ignore else text}, actions, None


def convert(label_path, image_root, base_dir, args):
    """Returns (output lines, counters, examples). Pure with respect to files: only reads."""
    count, examples = collections.Counter(), collections.defaultdict(list)

    def note(kind, detail):
        count[kind] += 1
        if len(examples[kind]) < MAX_EXAMPLES:
            examples[kind].append(detail)

    lines_out, seen = [], set()
    with open(label_path, "r", encoding="utf-8-sig") as f:
        for no, line in enumerate(f, 1):
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            count["lines"] += 1
            where = f"line {no}"
            try:
                rel_in, items = dl.parse_label_line(line, check_boxes=False)
            except dl.LabelError as e:
                note("line rejected: malformed label line", f"{where}: {e}")
                continue
            if rel_in in seen:
                note("line rejected: duplicate image path", f"{where}: {rel_in}")
                continue
            seen.add(rel_in)
            img = find_image(rel_in, image_root, label_path.parent)
            if img is None:
                note("line rejected: image not found", f"{where}: {rel_in}")
                continue
            if not inside_workspace(img):
                note("line rejected: image outside the workspace", f"{where}: {img}")
                continue
            try:
                rel_out = img.resolve().relative_to(base_dir.resolve()).as_posix()
            except ValueError:
                note("line rejected: image outside --base-dir", f"{where}: {img} is not under {base_dir}")
                continue
            try:
                with Image.open(img) as im:
                    width, height = im.size
                    if im.getexif().get(274, 1) not in (0, 1):
                        note("warning: image has an EXIF rotation, labelled coordinates may refer to a rotated picture", f"{where}: {rel_in}")
            except Exception as e:  # unreadable image
                note("line rejected: image unreadable", f"{where}: {rel_in} ({type(e).__name__})")
                continue
            boxes = []
            for i, it in enumerate(items):
                box, actions, reason = convert_box(it["raw"], width, height, args)
                count["boxes in"] += 1
                if box is None:
                    note("box rejected: " + reason[0], f"{where} box {i}: {reason[1]}".rstrip(": "))
                    continue
                for a in actions:
                    note("box fixed: " + a, f"{where} box {i}")
                boxes.append(box)
            count["boxes out"] += len(boxes)
            count["of which ###"] += sum(b["text"] == "###" for b in boxes)
            if not boxes:
                note("line rejected: no usable box", f"{where}: {rel_in}")
                continue
            lines_out.append(dl.format_label_line(rel_out, boxes))
            count["lines written"] += 1
    return lines_out, count, examples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="master config (default source/config/cfg_train.yml)")
    ap.add_argument("--label", required=True, help="PPOCRLabel Label.txt")
    ap.add_argument("--image-root", default=None, help="folder holding the images (default: the folder of Label.txt)")
    ap.add_argument("--base-dir", default=None, help="output paths are relative to this folder (default paths.data_dir)")
    ap.add_argument("--out", default=None, help="output label file (never overwritten); omit for validation only")
    ap.add_argument("--difficult", choices=["ignore", "keep"], default="ignore", help='"difficult": true boxes become ### (default) or stay')
    ap.add_argument("--empty", choices=["ignore", "keep"], default="ignore", help="boxes with empty text become ### (default) or stay")
    ap.add_argument("--tolerance", type=float, default=2.0, help="pixels a box may stick out of the image before it is rejected")
    ap.add_argument("--strict", action="store_true", help="write nothing if any line or box was rejected")
    args = ap.parse_args()
    master = load_master(args.config)
    label = abs_path(args.label)
    if not label.is_file():
        sys.exit(f"ERROR: {label} not found")
    if not inside_workspace(label):
        sys.exit(f"ERROR: {label} is outside the workspace; this tool reads only inside it")
    image_root = abs_path(args.image_root) if args.image_root else label.parent
    base_dir = abs_path(args.base_dir or master["paths"]["data_dir"])
    out = abs_path(args.out) if args.out else None
    if out is not None and out.exists():
        sys.exit(f"ERROR: {out} already exists; refusing to overwrite. Choose another --out.")
    if out is not None and not inside_workspace(out):
        sys.exit(f"ERROR: {out} is outside the workspace")
    lines_out, count, examples = convert(label, image_root, base_dir, args)
    problems = sum(v for k, v in count.items() if k.startswith(("line rejected", "box rejected")))
    print(f"{label}: {count['lines']} lines, {count['boxes in']} boxes; images under {image_root}; paths relative to {base_dir}")
    print(f"result: {count['lines written']} lines and {count['boxes out']} boxes usable ({count['of which ###']} of them '###')")
    for kind in sorted(k for k in count if ":" in k):
        print(f"  {kind}: {count[kind]}")
        for ex in examples[kind]:
            print(f"      {ex}")
    if out is None:
        print("validation only (no --out): nothing written")
        return 1 if problems else 0
    if args.strict and problems:
        print(f"--strict: {problems} rejected items, nothing written")
        return 1
    if not lines_out:
        print("nothing usable to write")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines_out) + "\n")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
