"""Label QA for the HF page dataset: compare detector box counts with transcript size, flag suspicious pages.

Why: some transcripts are far shorter than the printed page (for example only the page number on a full page of text), which
would be scored as huge errors or used as bad pseudo-labels. A text detector needs no transcript, so a box count that is much
larger than the transcript can explain points to a truncated or wrong transcript.

Only COUNTS are written. No boxes and no pictures are stored, and no accuracy is computed, so this is safe for the locked test
rows too: the rule thresholds are chosen from the non-test (train + dev) rows only and then applied unchanged to every row.
gt.jsonl and the split files are only read.

Output (folder must be absent; nothing is overwritten):
    <output>/counts.json     per row: n_boxes, median box height (cache, so the rule can be changed without re-running the detector)
    <output>/label_qa.tsv    per row: row, split, image, n_chars, n_lines, n_words, n_boxes, chars_per_box, lines_per_box,
                             is_suspicious, reasons
    <output>/summary.txt     distribution of the non-test rows and the number of flagged rows per split

    python -m source.service.label_qa --gt source/data/hf_pages/gt.jsonl --split-file source/data/hf_pages/split_final.json \\
        --det-model-dir source/models/pretrained/PP-OCRv5_mobile_det_infer --output reports/label_qa/run1
    python -m source.service.label_qa ... --from-counts reports/label_qa/run1/counts.json --output reports/label_qa/run2 \\
        --min-chars-per-box 12          # re-apply a changed rule without the detector

Rule (a row is suspicious when ANY reason holds; defaults are the proposed rule, see README.md):
    short       transcript under --min-chars characters (the existing eval_pages rule)
    sparse      boxes >= --min-boxes and characters per box < --min-chars-per-box   (page has far more text than the transcript)
    no_boxes    the detector found nothing although the transcript has --min-chars characters or more

Transcript line count is deliberately NOT part of the rule: in some books one transcript line is a whole paragraph (dev row 677:
8 lines for 30 printed lines, yet 61 characters per box, so the text is complete), so lines per box only measures the line-break
style. It stays in the TSV as information. Characters per box is the signal that separates a truncated transcript (median about
40, bottom 5% near 0 on the non-test rows).
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

from source.constants.ocr_constants import DEFAULT_DET_MODEL_NAME
from source.service.eval_pages import read_gt
from source.service.viz_det import PaddleDetector
from source.utils.common import abs_path
from source.utils.text.unicode_text import normalize_label


def row_splits(split_file, n_rows):
    """{row: 'train'|'dev'|'test'} from split_final.json; every row must have a split."""
    data = json.loads(Path(split_file).read_text(encoding="utf-8"))
    out = {}
    for k, v in data["rows"].items():
        out[int(k)] = v["split"] if isinstance(v, dict) else v
    missing = [r for r in range(n_rows) if r not in out]
    if missing:
        sys.exit(f"ERROR: {len(missing)} rows have no split in {split_file}, e.g. {missing[:5]}")
    return out


def transcript_stats(text):
    norm = normalize_label(text)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return {"n_chars": len(norm.replace(" ", "")), "n_lines": len(lines), "n_words": len(norm.split())}


def flag(n_chars, n_boxes, a):
    reasons = []
    if n_chars < a.min_chars:
        reasons.append("short")
    if n_boxes >= a.min_boxes and n_chars / n_boxes < a.min_chars_per_box:
        reasons.append("sparse")
    if n_boxes == 0 and n_chars >= a.min_chars:
        reasons.append("no_boxes")
    return reasons


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--output", required=True, help="folder to create (must not exist)")
    ap.add_argument("--from-counts", default=None, help="counts.json of an earlier run: skip the detector")
    ap.add_argument("--det-model-dir", default=None)
    ap.add_argument("--det-model-name", default=DEFAULT_DET_MODEL_NAME)
    ap.add_argument("--device", default="gpu:0")
    ap.add_argument("--min-chars", type=int, default=20)
    ap.add_argument("--min-boxes", type=int, default=5)
    ap.add_argument("--min-chars-per-box", type=float, default=10.0)
    a = ap.parse_args()

    out = abs_path(a.output)
    if out.exists():
        sys.exit(f"ERROR: {out} already exists; nothing is overwritten (use another --output)")
    gt_path = abs_path(a.gt)
    rows = read_gt(gt_path)
    splits = row_splits(abs_path(a.split_file), len(rows))

    if a.from_counts:
        counts = {int(k): v for k, v in json.loads(Path(abs_path(a.from_counts)).read_text(encoding="utf-8")).items()}
    else:
        if not a.det_model_dir:
            sys.exit("ERROR: --det-model-dir is required unless --from-counts is given")
        det = PaddleDetector(abs_path(a.det_model_dir), a.det_model_name, a.device, {})
        counts = {}
        for i, r in enumerate(rows):
            items = det(gt_path.parent / r["image"])
            heights = [max(p[1] for p in it["box"]) - min(p[1] for p in it["box"]) for it in items]
            counts[r["row"]] = {"n_boxes": len(items), "median_box_height": round(statistics.median(heights), 1) if heights else 0.0}
            if (i + 1) % 100 == 0:
                print(f"[{i + 1}/{len(rows)}] counted", flush=True)

    out.mkdir(parents=True)
    (out / "counts.json").write_text(json.dumps(counts), encoding="utf-8")
    table = []
    for r in rows:
        t = transcript_stats(r["text"])
        nb = counts[r["row"]]["n_boxes"]
        reasons = flag(t["n_chars"], nb, a)
        table.append({"row": r["row"], "split": splits[r["row"]], "image": r["image"], **t, "n_boxes": nb,
                      "chars_per_box": round(t["n_chars"] / nb, 2) if nb else "", "lines_per_box": round(t["n_lines"] / nb, 2) if nb else "",
                      "is_suspicious": int(bool(reasons)), "reasons": ",".join(reasons)})
    cols = list(table[0])
    with open(out / "label_qa.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(cols) + "\n")
        for t in table:
            f.write("\t".join(str(t[c]) for c in cols) + "\n")

    lines = [f"rule: {vars(a)}", ""]
    nt = [t for t in table if t["split"] != "test" and t["n_boxes"] >= a.min_boxes]
    cpb, lpb = [t["n_chars"] / t["n_boxes"] for t in nt], [t["n_lines"] / t["n_boxes"] for t in nt]
    lines.append(f"non-test rows with >= {a.min_boxes} boxes: {len(nt)}")
    lines.append("chars per box   p5/p25/p50/p75/p95: " + " / ".join(f"{pct(cpb, q):.1f}" for q in (.05, .25, .5, .75, .95)))
    lines.append("lines per box   p5/p25/p50/p75/p95: " + " / ".join(f"{pct(lpb, q):.2f}" for q in (.05, .25, .5, .75, .95)))
    lines.append("")
    for sp in ("train", "dev", "test"):
        sub = [t for t in table if t["split"] == sp]
        flagged = [t for t in sub if t["is_suspicious"]]
        by = {}
        for t in flagged:
            for rsn in t["reasons"].split(","):
                by[rsn] = by.get(rsn, 0) + 1
        lines.append(f"{sp}: rows {len(sub)}, suspicious {len(flagged)} ({len(flagged) / max(1, len(sub)):.1%}), by reason {by}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
