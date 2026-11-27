"""Measure how well source/utils/text/reading_order.py recovers text lines on synthetic pages with a KNOWN line layout.

Input is det_layout.jsonl, written next to the labels by the Synthetic_data generator (any unit). Each page lists its boxes with the
line they belong to. The boxes are shuffled, the helper regroups them, and the result is compared with the truth.
Read-only: nothing is written.

Usage (from the workspace root):
    python -m source.service.check_reading_order --layout fixtures/reading_order_pages/det_layout.jsonl
    python -m source.service.check_reading_order --layout ... --tols 0.3,0.5,0.7 --max-gaps none,3 --keep-ignored

Metrics (over the boxes the detector would find; boxes marked '###' are dropped unless --keep-ignored):
  pair F1       over all pairs of boxes: "are these two on the same line?"
  exact lines   share of true lines recovered as exactly the same set of boxes
  merged        predicted lines holding boxes of more than one true line (cross-block = different text blocks)
  split         true lines spread over more than one predicted line
  order         share of exactly recovered lines whose left-to-right order is right
  text          share of exactly recovered, complete lines whose joined text equals the canonical line text
"""
import argparse
import collections
import json
import random
import sys
from itertools import combinations
from pathlib import Path

from source.constants.ocr_constants import DEFAULT_PUNCT
from source.utils.text.reading_order import _opening_flags, join_words, rebuild_page


def _pairs(groups):
    return {frozenset(p) for g in groups for p in combinations(sorted(g), 2)}


def _join_like_rebuild(boxes, members, punct):
    """Join one recovered line exactly the way rebuild_page does, including the straight-quote decision."""
    items = [{"box": boxes[i]["points"], "text": boxes[i]["text"]} for i in members]
    return join_words([it["text"] for it in items], punct, _opening_flags(list(range(len(items))), items))


def evaluate_page(page, line_tol, max_gap, punct, keep_ignored, rng):
    boxes = [b for b in page["boxes"] if keep_ignored or not b["ignored"]]
    if len(boxes) < 2:
        return None
    order = list(range(len(boxes)))
    rng.shuffle(order)
    items = [{"box": boxes[i]["points"], "text": boxes[i]["text"]} for i in order]
    _, lines = rebuild_page(items, line_tol=line_tol, punct=punct, max_gap=max_gap)
    pred = [[order[j] for j in line] for line in lines]  # indices into `boxes`
    truth = collections.defaultdict(list)
    for i, b in enumerate(boxes):
        truth[b["line"]].append(i)
    truth_lines = {lid: sorted(m, key=lambda i: boxes[i]["pos"]) for lid, m in truth.items()}

    gt_pairs, pr_pairs = _pairs(truth_lines.values()), _pairs(pred)
    tp = len(gt_pairs & pr_pairs)
    canon = {ln["id"]: ln for ln in page["lines"]}
    pred_sets = {frozenset(p): p for p in pred}
    exact = ordered = text_ok = text_n = 0
    for lid, members in truth_lines.items():
        p = pred_sets.get(frozenset(members))
        if p is None:
            continue
        exact += 1
        ordered += p == members
        complete = all(not boxes[i]["ignored"] for i in members) and len(members) == sum(
            1 for b in page["boxes"] if b["line"] == lid)
        if complete:
            text_n += 1
            text_ok += _join_like_rebuild(boxes, p, punct) == canon[lid]["text"]
    merged = cross = 0
    for p in pred:
        ls = {boxes[i]["line"] for i in p}
        if len(ls) > 1:
            merged += 1
            cross += len({canon[l]["block"] for l in ls}) > 1
    split = sum(1 for m in truth_lines.values() if sum(1 for p in pred if set(p) & set(m)) > 1)
    angle = max(abs(canon[b["line"]]["angle"]) for b in boxes)
    return dict(tp=tp, gt=len(gt_pairs), pr=len(pr_pairs), lines=len(truth_lines), exact=exact, ordered=ordered,
                text_ok=text_ok, text_n=text_n, merged=merged, cross=cross, split=split, pred_lines=len(pred),
                tilted=angle > 0.5)


def summarize(rows):
    s = collections.Counter()
    for r in rows:
        for k, v in r.items():
            s[k] += int(v)
    p = s["tp"] / s["pr"] if s["pr"] else 0.0
    r_ = s["tp"] / s["gt"] if s["gt"] else 0.0
    return {
        "pages": len(rows), "true lines": s["lines"], "pair F1": 2 * p * r_ / (p + r_) if p + r_ else 0.0,
        "exact lines": s["exact"] / s["lines"], "merged": s["merged"], "cross-block": s["cross"], "split": s["split"],
        "order": s["ordered"] / s["exact"] if s["exact"] else float("nan"),
        "text": s["text_ok"] / s["text_n"] if s["text_n"] else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", required=True, help="det_layout.jsonl written by the Synthetic_data generator")
    ap.add_argument("--tols", default="0.3,0.5,0.7,1.0", help="comma list of line_tol values to compare")
    ap.add_argument("--max-gaps", default="none", help="comma list; 'none' or a number of mean heights")
    ap.add_argument("--punct", choices=["attach", "space"], default=DEFAULT_PUNCT)
    ap.add_argument("--keep-ignored", action="store_true", help="also feed the '###' (tiny punctuation) boxes")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    path = Path(args.layout)
    if not path.is_file():
        sys.exit(f"ERROR: {path} not found")
    pages = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"{len(pages)} pages, {sum(len(p['boxes']) for p in pages)} boxes from {path}")
    gaps = [None if g.strip() == "none" else float(g) for g in args.max_gaps.split(",")]
    keys = ["pages", "true lines", "pair F1", "exact lines", "merged", "cross-block", "split", "order", "text"]
    print(f"{'line_tol':>8} {'max_gap':>8} | " + " ".join(f"{k:>11}" for k in keys[1:]))
    for gap in gaps:
        for tol in [float(t) for t in args.tols.split(",")]:
            rng = random.Random(args.seed)
            rows = [r for r in (evaluate_page(p, tol, gap, args.punct, args.keep_ignored, rng) for p in pages) if r]
            m = summarize(rows)
            cells = [f"{m[k]:11.3f}" if isinstance(m[k], float) else f"{m[k]:11d}" for k in keys[1:]]
            print(f"{tol:8.2f} {'none' if gap is None else gap:>8} | " + " ".join(cells))
            if gap is None and abs(tol - 0.5) < 1e-9:
                tilt = [r for r in rows if r["tilted"]]
                flat = [r for r in rows if not r["tilted"]]
                for name, grp in (("tilted pages (>0.5 deg)", tilt), ("untilted pages", flat)):
                    if grp:
                        mm = summarize(grp)
                        print(f"{'':>8} {'':>8} |   {name}: pages={mm['pages']} exact lines={mm['exact lines']:.3f} "
                              f"pair F1={mm['pair F1']:.3f}")


if __name__ == "__main__":
    main()
