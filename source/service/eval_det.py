"""Detection evaluation: precision / recall / Hmean at IoU 0.5 of predicted boxes against a detection label file.

No PaddlePaddle needed. The matching rules copy PaddleOCR's own validation metric (ppocr/metrics/eval_det_iou.py,
DetectionIoUEvaluator, which is the ICDAR2015 evaluation of the DB paper), so the numbers can be compared with the
"hmean" the training log prints:
  * a ground-truth box whose transcription is "###" or "*" is "don't care";
  * a predicted box that lies more than 50% (area) inside a don't-care box is dropped before counting;
  * ground truth is visited in file order and takes the FIRST unmatched prediction with IoU strictly greater than the threshold;
  * precision = matched / predictions kept, recall = matched / care ground truth, micro-averaged over all images;
  * an invalid polygon (fewer than 3 points, zero area, self-crossing) is skipped on either side and counted.
Differences: the polygon overlap is computed by source/utils/det/det_labels.py instead of shapely (same value for convex
polygons; for two concave polygons it is approximate and counted), and images are matched by path (exact, else unique suffix).

Ground truth   a label file: <image path><TAB>[{"transcription", "points"}, ...]  (what the Synthetic_data generator and
               import_ppocrlabel.py write; "###" = ignore).
Predictions    one of: an infer_pipeline.py / viz_det.py output folder, its predictions.json, one schema-1.0 JSON file
               (boxes from items[].box), or a label-format .txt file (points only are used).
Both sides must be at the same level (line boxes against line labels, or word boxes against word labels).

    python -m source.service.eval_det --gt source/data/det_val.txt --pred results/ --name run1 [--iou 0.5]

Besides the three numbers the report counts, for the care boxes that did not match, a diagnosis: missed, merged (one
prediction covers several ground-truth boxes), split (several predictions share one ground-truth box), loose (overlap but
IoU too low), extra (a prediction on no ground truth), and recall by ground-truth height. The diagnosis is a heuristic
for reading the result, not part of the score.

Output goes to <reports_root>/eval_det/<name>/ (summary.txt, images.tsv); an existing folder is never touched.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

from source.utils.det import det_labels as dl
from source.utils.common import load_master, reports_root


HEIGHT_BUCKETS = ("< 16 px", "16-31 px", ">= 32 px")


# ------------------------------------------------------------------------------------------------ predictions
def load_predictions(path):
    """{image: [{"points": [(x, y), ...], "score": float or None}]} and the number of images that failed."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() == ".txt":
        return {rel: [{"points": b["points"], "score": b["raw"].get("score")} for b in boxes]
                for rel, boxes in dl.read_det_labels(p).items()}, 0
    if p.is_dir():
        combined = p / "predictions.json"
        records = (json.loads(combined.read_text(encoding="utf-8"))["images"] if combined.is_file()
                   else [json.loads(f.read_text(encoding="utf-8")) for f in sorted((p / "json").rglob("*.json"))])
    elif p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        records = data["images"] if "images" in data else [data]
    else:
        sys.exit(f"ERROR: {p} not found")
    out, failed = {}, 0
    for r in records:
        if not str(r.get("schema_version", "")).startswith("1."):
            sys.exit(f"ERROR: unsupported schema_version {r.get('schema_version')!r} (this tool reads 1.x)")
        if r.get("error"):
            failed += 1
            continue
        out[str(r["image"]).replace("\\", "/")] = [{"points": [tuple(q) for q in it["box"]], "score": it.get("confidence")}
                                                   for it in r.get("items", [])]
    return out, failed


# ------------------------------------------------------------------------------------------------ one image
def evaluate_image(gt, pred, iou_thr=0.5, dont_care_overlap=0.5):
    """gt: boxes from read_det_labels; pred: [{"points"}]. Returns a dict of counts and per-box diagnosis."""
    def usable(pts):
        return len(pts) >= 3 and dl.area(pts) > 0 and dl.is_simple(pts)

    g_all = [b for b in gt if usable(b["points"])]
    d_all = [b for b in pred if usable(b["points"])]
    skipped = {"gt": len(gt) - len(g_all), "pred": len(pred) - len(d_all)}
    approx = 0
    inter = {}  # (gi, di) -> overlap area, only for pairs whose bounding boxes touch

    def overlap(gi, di):
        nonlocal approx
        if (gi, di) not in inter:
            a, ap = dl.intersection_area(g_all[gi]["points"], d_all[di]["points"])
            approx += ap
            inter[(gi, di)] = a
        return inter[(gi, di)]

    g_area = [dl.area(b["points"]) for b in g_all]
    d_area = [dl.area(b["points"]) for b in d_all]
    care_g = [i for i, b in enumerate(g_all) if not b["ignore"]]
    dont_care_g = [i for i, b in enumerate(g_all) if b["ignore"]]
    d_ignored = set()
    for di in range(len(d_all)):
        for gi in dont_care_g:
            if d_area[di] > 0 and overlap(gi, di) / d_area[di] > dont_care_overlap:
                d_ignored.add(di)
                break
    care_d = [i for i in range(len(d_all)) if i not in d_ignored]

    def iou_of(gi, di):
        i = overlap(gi, di)
        return i / (g_area[gi] + d_area[di] - i) if i > 0 else 0.0

    matched_g, matched_d, pairs = set(), set(), []
    for gi in care_g:
        for di in care_d:
            if di not in matched_d and iou_of(gi, di) > iou_thr:
                matched_g.add(gi)
                matched_d.add(di)
                pairs.append((gi, di))
                break
    diag = collections.Counter()
    g_h = {gi: min(dl.bbox(g_all[gi]["points"])[3] - dl.bbox(g_all[gi]["points"])[1],
                   dl.bbox(g_all[gi]["points"])[2] - dl.bbox(g_all[gi]["points"])[0]) for gi in care_g}
    covers = lambda di: [gi for gi in care_g if g_area[gi] > 0 and overlap(gi, di) / g_area[gi] >= 0.5]
    merged_d = {di for di in care_d if di not in matched_d and len(covers(di)) >= 2}
    for di in care_d:
        if di in matched_d:
            continue
        touching = [gi for gi in care_g if overlap(gi, di) > 0]
        if di in merged_d:
            diag["pred: merged"] += 1
        elif not touching:
            diag["pred: extra"] += 1
        elif any(overlap(gi, di) / d_area[di] >= 0.5 for gi in touching):
            diag["pred: split part"] += 1
        else:
            diag["pred: loose"] += 1
    for gi in care_g:
        if gi in matched_g:
            continue
        near = [di for di in care_d if overlap(gi, di) > 0]
        inside = [di for di in near if d_area[di] > 0 and overlap(gi, di) / d_area[di] >= 0.5]
        if any(di in merged_d and overlap(gi, di) / g_area[gi] >= 0.5 for di in near):
            diag["gt: merged"] += 1
        elif len(inside) >= 2:
            diag["gt: split"] += 1
        elif near:
            diag["gt: loose"] += 1
        else:
            diag["gt: missed"] += 1
    return {"gt_care": len(care_g), "det_care": len(care_d), "matched": len(pairs), "gt_dont_care": len(dont_care_g),
            "det_ignored": len(d_ignored), "skipped": skipped, "approx": approx, "diag": diag,
            "g_height": [(g_h[gi], gi in matched_g) for gi in care_g]}


# ------------------------------------------------------------------------------------------------ run
def prf(matched, gt_care, det_care):
    r = matched / gt_care if gt_care else 0.0
    p = matched / det_care if det_care else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="master config (default source/config/cfg_train.yml)")
    ap.add_argument("--gt", required=True, help="detection label file (<image path><TAB>JSON)")
    ap.add_argument("--pred", required=True, help="infer_pipeline / viz_det output folder or JSON, or a label-format .txt")
    ap.add_argument("--name", default=None, help="result folder name under <reports_root>/eval_det/ (default: --pred name)")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU a match must EXCEED (PaddleOCR default 0.5)")
    ap.add_argument("--missing", choices=["empty", "skip"], default="empty",
                    help="ground-truth images without a prediction: count all their boxes as missed, or leave the image out")
    args = ap.parse_args()
    master = load_master(args.config)
    try:
        gt = dl.read_det_labels(args.gt)
    except dl.LabelError as e:
        sys.exit(f"ERROR: {e}")
    preds, failed = load_predictions(args.pred)
    out = reports_root(master) / "eval_det" / (args.name or Path(args.pred).stem or "run")
    if out.exists():
        sys.exit(f"ERROR: {out} already exists; refusing to touch it. Use --name for another folder.")
    mapping, no_pred, ambiguous = dl.align_keys(list(gt), list(preds))
    if ambiguous:
        sys.exit(f"ERROR: {len(ambiguous)} ground-truth paths match several predicted paths by suffix, e.g. {ambiguous[0]!r}")
    unused = len(set(preds) - set(mapping.values()))
    if not mapping:
        sys.exit("ERROR: no predicted image path matches a ground-truth path (check the folder the predictions were made from)")
    rows, total = [], collections.Counter()
    heights = collections.defaultdict(lambda: [0, 0])  # bucket -> [matched, total]
    for rel, boxes in gt.items():
        if rel not in mapping and args.missing == "skip":
            continue
        res = evaluate_image(boxes, preds.get(mapping.get(rel), []), args.iou)
        for k in ("gt_care", "det_care", "matched", "gt_dont_care", "det_ignored", "approx"):
            total[k] += res[k]
        total["skipped_gt"] += res["skipped"]["gt"]
        total["skipped_pred"] += res["skipped"]["pred"]
        total.update(res["diag"])
        for h, hit in res["g_height"]:
            b = HEIGHT_BUCKETS[0] if h < 16 else (HEIGHT_BUCKETS[1] if h < 32 else HEIGHT_BUCKETS[2])
            heights[b][0] += hit
            heights[b][1] += 1
        p, r, f = prf(res["matched"], res["gt_care"], res["det_care"])
        rows.append((rel, res, p, r, f))
    P, R, H = prf(total["matched"], total["gt_care"], total["det_care"])
    lines = [
        f"ground truth {args.gt}: {len(gt)} images; predictions {args.pred}: {len(preds)} images"
        f" ({failed} failed images skipped, {unused} predicted images not in the ground truth)",
        f"images without a prediction: {len(no_pred)} (--missing {args.missing})" if no_pred else "every ground-truth image has a prediction",
        f"IoU threshold: > {args.iou}; care boxes: ground truth {total['gt_care']} (+{total['gt_dont_care']} don't care), "
        f"predictions {total['det_care']} (+{total['det_ignored']} dropped inside don't-care regions)",
        f"matched: {total['matched']}",
        f"precision {100 * P:6.2f}%   recall {100 * R:6.2f}%   Hmean {100 * H:6.2f}%   (micro average over {len(rows)} images)",
        "unmatched care boxes, diagnosis (heuristic):",
        "  ground truth: " + ", ".join(f"{k.split(': ')[1]} {total[k]}" for k in ("gt: missed", "gt: merged", "gt: split", "gt: loose")),
        "  predictions:  " + ", ".join(f"{k.split(': ')[1]} {total[k]}" for k in ("pred: extra", "pred: merged", "pred: split part", "pred: loose")),
        "recall by ground-truth box height (shorter bounding-box side): "
        + ", ".join(f"{b} {100 * heights[b][0] / heights[b][1]:.1f}% of {heights[b][1]}" for b in HEIGHT_BUCKETS if heights[b][1]),
    ]
    if total["skipped_gt"] or total["skipped_pred"]:
        lines.append(f"invalid polygons skipped (as PaddleOCR does): ground truth {total['skipped_gt']}, predictions {total['skipped_pred']}")
    if total["approx"]:
        lines.append(f"NOTE: {total['approx']} box pairs had two concave polygons; their overlap used the convex hull (approximate)")
    out.mkdir(parents=True)
    with open(out / "images.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("image\tgt_care\tdet_care\tmatched\tprecision\trecall\thmean\n")
        for rel, res, p, r, h in rows:
            f.write(f"{rel}\t{res['gt_care']}\t{res['det_care']}\t{res['matched']}\t{p:.4f}\t{r:.4f}\t{h:.4f}\n")
    lines.append(f"written: {out / 'images.tsv'}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
