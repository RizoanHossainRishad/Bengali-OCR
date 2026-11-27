"""Run a text DETECTOR (no recognition) over page images, draw the boxes, and save JSON plus summary statistics.

Use it to look at what a detector does to your pages before and after fine-tuning (the "detection baseline"). Line-level and
word-level detectors are both supported: --level says what one box is, and for "word" the words are also grouped into text
lines (source/utils/text/reading_order.py) so that lines per page can be counted and words of one line share a colour.

Pages come from one of:
    --input PATH            an image file or a folder of images
    --gt GT.jsonl           the pages of an eval_pages ground-truth file (e.g. source/data/hf_pages/gt.jsonl; images are
                            looked up next to it). Narrow with --rows 0-40,651-671 and/or --split-file F --only dev|test|train
Boxes come from one of:
    (default)               a PaddleOCR detector: --det-model-dir (an exported detection model; default
                            <output_root>/det/inference) or any model dir you place inside the workspace. REQUIRES paddleocr
                            + PaddlePaddle; nothing is downloaded by this script.
    --from-json PRED        boxes already saved by infer_pipeline.py or an earlier viz_det run (no PaddlePaddle needed)
    --from-labels LABELS    the boxes of a detection label file, e.g. to look at ground truth or an import_ppocrlabel
                            result (no PaddlePaddle needed); "###" regions are drawn in blue

Output (--output must be empty or absent; nothing is overwritten):
    json/<image path>.json   schema-1.0 record per image (box, bbox, text "" , confidence = detection score)
    predictions.json         all records in one file (what eval_det.py reads)
    viz/<image path>.jpg     the picture with its boxes (long side shrunk to --max-viz-side)
    stats.json, stats.txt    per-image and overall statistics

    python -m source.service.viz_det --gt source/data/hf_pages/gt.jsonl --rows 0-20 --output reports/det_look --level line \\
        --det-model-dir source/models/pretrained/PP-OCRv5_mobile_det_infer
    python -m source.service.viz_det --input pages/ --from-labels source/data/det_val.txt --output look_gt
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

from PIL import Image

from source.constants.ocr_constants import DEFAULT_DET_MODEL_NAME, DET_MIN_TEXT_SIZE
from source.service.eval_pages import load_predictions as load_page_predictions
from source.service.eval_pages import read_gt, select_split
from source.service.infer_pipeline import list_images
from source.utils.det import det_labels as dl
from source.utils.common import abs_path, describe, inference_dir, load_master
from source.core.tools.schema.ocr_schema import make_combined, make_item, make_record, write_json
from source.utils.viz.ocr_viz import draw_boxes
from source.utils.text.reading_order import _geometry, group_lines


# ------------------------------------------------------------------------------------------------ engines
class PaddleDetector:
    """paddleocr.TextDetection (text detection only). Not run in this repository's tests: it needs PaddlePaddle."""

    def __init__(self, model_dir, model_name, device, params):
        try:
            from paddleocr import TextDetection  # imported here so the rest of the module works without Paddle
        except ImportError as e:
            raise SystemExit("ERROR: the 'paddleocr' package is not installed (pip install paddleocr==3.7.0 plus "
                             "paddlepaddle-gpu). Without it use --from-json or --from-labels. This script installs nothing.") from e
        self.det = TextDetection(model_name=model_name, model_dir=str(model_dir), device=device, **params)

    def __call__(self, path):
        items = []
        for result in self.det.predict(str(path)):
            data = result.json
            data = data.get("res", data)  # the documented printout nests everything under "res"
            for poly, score in zip(data["dt_polys"], data["dt_scores"]):
                items.append({"box": [[p[0], p[1]] for p in poly], "text": "", "confidence": score})
        return items


class RecordEngine:
    """Boxes from earlier JSON predictions (infer_pipeline.py / viz_det.py); text is dropped."""

    def __init__(self, path, wanted):
        records = load_page_predictions(path)
        self.map, self.missing, ambiguous = dl.align_keys(wanted, list(records))
        if ambiguous:
            sys.exit(f"ERROR: {len(ambiguous)} image paths match several predicted paths by suffix, e.g. {ambiguous[0]!r}")
        self.records = records

    def __call__(self, rel):
        rec = self.records[self.map[rel]]
        if rec.get("error"):
            raise RuntimeError(rec["error"])
        return [{"box": it["box"], "text": "", "confidence": it.get("confidence")} for it in rec.get("items", [])]


class LabelEngine:
    """Boxes of a detection label file; '###' regions keep the text '###' so that they are drawn in blue."""

    def __init__(self, path, wanted):
        try:
            self.labels = dl.read_det_labels(path)
        except dl.LabelError as e:
            sys.exit(f"ERROR: {e}")
        self.map, self.missing, ambiguous = dl.align_keys(wanted, list(self.labels))
        if ambiguous:
            sys.exit(f"ERROR: {len(ambiguous)} image paths match several label paths by suffix, e.g. {ambiguous[0]!r}")

    def __call__(self, rel):
        return [{"box": [list(p) for p in b["points"]], "text": "###" if b["ignore"] else "", "confidence": None}
                for b in self.labels[self.map[rel]]]


# ------------------------------------------------------------------------------------------------ statistics
def page_stats(items, width, height, level, expected=None):
    """Numbers for one page. `items` are schema items. Lines: for level "word" the words are grouped with group_lines,
    for level "line" every box is a line. `expected` = number of lines (or words) the transcript has, if known."""
    care = [it for it in items if it["text"] != "###"]
    geo = [_geometry(it) for it in care]
    heights = [g[3] for g in geo]
    widths = [g[2] for g in geo]
    lines = group_lines(care) if (level == "word" and care) else [[i] for i in range(len(care))]
    page_area = float(width * height) if width and height else None
    polys = [[tuple(p) for p in it["box"]] for it in care]
    overlaps = 0
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            v, _ = dl.iou(polys[i], polys[j])
            overlaps += v > 0.3
    scores = [it["confidence"] for it in care if it.get("confidence") is not None]
    st = {"boxes": len(care), "lines": len(lines), "median_height": statistics.median(heights) if heights else None,
          "median_width": statistics.median(widths) if widths else None,
          "under_min_size": sum(min(h, w) < DET_MIN_TEXT_SIZE for h, w in zip(heights, widths)),
          "box_area_share": (sum(dl.area(p) for p in polys) / page_area) if page_area else None,
          "overlapping_pairs": overlaps, "median_angle": statistics.median(g[4] for g in geo) if geo else None,
          "median_score": statistics.median(scores) if scores else None, "min_score": min(scores) if scores else None}
    if expected:
        st["expected"] = expected
        st["ratio"] = (len(lines) if level == "line" else len(care)) / expected
    return st


def summarize(stats, level):
    """Overall text lines for stats.txt."""
    n = len(stats)
    col = lambda k: [s[k] for s in stats if s.get(k) is not None]
    out = [f"images: {n}; level: {level}",
           f"boxes per page:  {describe(col('boxes'))}",
           f"lines per page:  {describe(col('lines'))}" + ("  (words grouped into lines)" if level == "word" else ""),
           f"median box height (px), over pages: {describe(col('median_height'))}",
           f"box area / page area (sum of boxes, overlaps counted twice): {describe([round(100 * v) for v in col('box_area_share')])} percent",
           f"pages with no box: {sum(s['boxes'] == 0 for s in stats)}; boxes under {DET_MIN_TEXT_SIZE} px on a side: {sum(s['under_min_size'] for s in stats)}; "
           f"box pairs overlapping with IoU > 0.3: {sum(s['overlapping_pairs'] for s in stats)}",
           f"median text angle (deg), over pages: {describe([round(v, 1) for v in col('median_angle')])}"]
    if col("median_score"):
        out.append(f"median box score, over pages: {describe([round(v, 3) for v in col('median_score')])}")
    ratios = col("ratio")
    if ratios:
        ok = sum(0.8 <= r <= 1.25 for r in ratios)
        out.append(f"detected / transcript count ({'lines' if level == 'line' else 'words'}), {len(ratios)} pages with a transcript: "
                   f"{describe([round(r, 2) for r in ratios])}; within 0.8-1.25: {ok} ({ok / len(ratios):.0%})")
        out.append("  (rough sanity check only: a transcript also holds running headers and page numbers, and a "
                   "transcript line is not always one printed line)")
    return out


# ------------------------------------------------------------------------------------------------ pages
def parse_rows(text):
    rows = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        rows.update(range(int(a), int(b or a) + 1))
    return rows


def pick_pages(args):
    """-> (list of image paths, input root, {image rel: transcript lines/words}, list of transcripts by rel)."""
    transcripts = {}
    if args.gt:
        gt_path = abs_path(args.gt)
        gt = read_gt(gt_path)
        if bool(args.split_file) != bool(args.only):
            sys.exit("ERROR: --split-file and --only go together")
        if args.split_file:
            gt = select_split(gt, args.split_file, args.only)
        if args.rows:
            keep = parse_rows(args.rows)
            gt = [g for g in gt if g["row"] in keep]
        root = gt_path.parent
        images = [root / g["image"] for g in gt]
        transcripts = {g["image"]: g["text"] for g in gt}
        missing = [p for p in images if not p.is_file()]
        if missing:
            sys.exit(f"ERROR: {len(missing)} images of the ground truth are missing, e.g. {missing[0]}")
    else:
        if args.split_file or args.only or args.rows:
            sys.exit("ERROR: --rows / --split-file / --only need --gt")
        images, root = list_images(abs_path(args.input), recursive=not args.no_recursive)
    return images, root, transcripts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="master config (default source/config/cfg_train.yml)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="image file or folder of images")
    src.add_argument("--gt", help="eval_pages ground-truth JSONL; its images are looked up next to it")
    ap.add_argument("--rows", default=None, help="with --gt: row numbers to use, e.g. 0-40,651-671")
    ap.add_argument("--split-file", default=None, help="with --gt: split JSON from eval_pages --propose-split (use with --only)")
    ap.add_argument("--only", choices=["train", "dev", "test"], default=None)
    ap.add_argument("--max-images", type=int, default=None, help="use only the first N pages")
    ap.add_argument("--no-recursive", action="store_true", help="with --input: do not look into sub-folders")
    ap.add_argument("--output", required=True, help="folder for json/, viz/, predictions.json, stats (must be empty or absent)")
    ap.add_argument("--level", choices=["line", "word"], default="line", help="what one detected box is (default line)")
    ap.add_argument("--from-json", default=None, help="take boxes from infer_pipeline / viz_det output instead of running a detector")
    ap.add_argument("--from-labels", default=None, help="take boxes from a detection label file instead of running a detector")
    ap.add_argument("--det-model-dir", default=None, help="exported detection model folder (default <output_root>/det/inference)")
    ap.add_argument("--det-model-name", default=DEFAULT_DET_MODEL_NAME)
    ap.add_argument("--device", default="gpu:0", help='e.g. "gpu:0" or "cpu"')
    ap.add_argument("--limit-side-len", type=int, default=None, help="detector input size limit (library default if omitted)")
    ap.add_argument("--limit-type", choices=["min", "max"], default=None)
    ap.add_argument("--det-thresh", type=float, default=None, help="DB pixel threshold (library default if omitted)")
    ap.add_argument("--det-box-thresh", type=float, default=None, help="DB box score threshold (library default if omitted)")
    ap.add_argument("--unclip-ratio", type=float, default=None, help="DB box expansion ratio (library default if omitted)")
    ap.add_argument("--max-viz-side", type=int, default=1600, help="shrink the drawn picture so its long side is at most this (0 = full size)")
    ap.add_argument("--no-viz", action="store_true", help="write no pictures")
    args = ap.parse_args()
    if args.from_json and args.from_labels:
        sys.exit("ERROR: use only one of --from-json and --from-labels")
    master = load_master(args.config)
    out_dir = abs_path(args.output)
    check_output_free_strict(out_dir)
    images, root, transcripts = pick_pages(args)
    if args.max_images:
        images = images[: args.max_images]
    if not images:
        sys.exit("ERROR: no images selected")
    rels = [p.relative_to(root).as_posix() for p in images]

    if args.from_json:
        engine, source = RecordEngine(abs_path(args.from_json), rels), f"json {args.from_json}"
    elif args.from_labels:
        engine, source = LabelEngine(abs_path(args.from_labels), rels), f"labels {args.from_labels}"
    else:
        model_dir = abs_path(args.det_model_dir or inference_dir(master, "det"))
        if not (model_dir / "inference.yml").exists():
            sys.exit(f"ERROR: no exported detection model at {model_dir} (inference.yml missing). Give --det-model-dir; this "
                     "script does not download models.")
        params = {k: v for k, v in (("limit_side_len", args.limit_side_len), ("limit_type", args.limit_type), ("thresh", args.det_thresh),
                                    ("box_thresh", args.det_box_thresh), ("unclip_ratio", args.unclip_ratio)) if v is not None}
        engine, source = PaddleDetector(model_dir, args.det_model_name, args.device, params), f"detector {model_dir}"
    offline = args.from_json or args.from_labels
    if offline and engine.missing:
        print(f"WARNING: {len(engine.missing)} of {len(rels)} selected images have no boxes in the source and are skipped, e.g. {engine.missing[0]!r}")

    records, stats, failed = [], [], 0
    keep_pairs = [(p, r) for p, r in zip(images, rels) if not (offline and r in engine.missing)]
    for n, (path, rel) in enumerate(keep_pairs, 1):
        width = height = None
        items, error = [], None
        try:
            with Image.open(path) as im:
                width, height = im.size
            raw = engine(rel) if offline else engine(path)
            items = [make_item(it["box"], it["text"], it["confidence"]) for it in raw]
        except Exception as e:  # one bad image must not stop the run
            error, failed = f"{type(e).__name__}: {e}", failed + 1
        rec = make_record(rel, width, height, items, "viz_det:" + source, error)
        records.append(rec)
        write_json(out_dir / "json" / f"{rel}.json", rec)
        if error is None:
            expected = None
            if rel in transcripts:
                text = transcripts[rel]
                expected = len([l for l in text.split("\n") if l.strip()]) if args.level == "line" else len(text.split())
            st = page_stats(rec["items"], width, height, args.level, expected)
            st["image"] = rel
            stats.append(st)
            if not args.no_viz:
                care = [it for it in rec["items"] if it["text"] != "###"]
                groups = None
                if args.level == "word" and care:
                    groups = [0] * len(care)
                    for li, members in enumerate(group_lines(care)):
                        for m in members:
                            groups[m] = li
                with Image.open(path) as im:
                    canvas = draw_boxes(im, [it["box"] for it in rec["items"]], groups=None if groups is None else _spread(rec["items"], groups),
                                        ignore=[i for i, it in enumerate(rec["items"]) if it["text"] == "###"],
                                        max_side=args.max_viz_side or None)
                vp = out_dir / "viz" / f"{rel}.jpg"
                vp.parent.mkdir(parents=True, exist_ok=True)
                canvas.save(vp, quality=88)
        print(f"[{n}/{len(keep_pairs)}] {rel}: " + (f"ERROR {error}" if error else f"{len(rec['items'])} boxes"))
    settings = {"source": source, "level": args.level}
    write_json(out_dir / "predictions.json", make_combined(records, "viz_det:" + source, settings))
    text = summarize(stats, args.level) if stats else ["no image could be processed"]
    if failed:
        text.append(f"failed images: {failed}")
    (out_dir / "stats.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    (out_dir / "stats.json").write_text(json.dumps({"settings": settings, "images": stats}, indent=1) + "\n", encoding="utf-8")
    print("\n".join(text))
    print(f"written: {out_dir}")
    return 1 if failed else 0


def _spread(items, care_groups):
    """Colour group per item, in item order: ignored ('###') items get 0 (they are drawn blue anyway)."""
    it = iter(care_groups)
    return [0 if i["text"] == "###" else next(it) for i in items]


def check_output_free_strict(out_dir):
    """The folder must not hold anything: never overwrite (infer_pipeline's helper only checks its own result files)."""
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        sys.exit(f"ERROR: {out_dir} already exists and is not empty; refusing to touch it. Choose another --output.")


if __name__ == "__main__":
    sys.exit(main())
