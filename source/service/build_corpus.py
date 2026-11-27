"""Build a text corpus for the synthetic data generator from the TRAIN transcripts of the HF page dataset.

Only rows of the TRAIN split are used. Dev rows, locked-test rows and every row that label_qa.py flagged as suspicious
(truncated transcripts) are excluded before any text is touched. Each remaining transcript is split into its lines, every line
goes through normalize_label (labels.nukta_form of cfg_train.yml unless --nukta is given), lines shorter than --min-chars are
dropped, and duplicates are removed (first occurrence kept, order preserved).

The output is ONE UTF-8 text file (LF line ends, one line per corpus line). It is the only thing that crosses to the
Synthetic_data project, which is why --out is an argument and this script imports nothing from that project. The file is never
overwritten. Nothing about dev or test rows is written, printed or counted except how many rows were excluded.

    python -m source.service.build_corpus --gt source/data/hf_pages/gt.jsonl --split-file source/data/hf_pages/split_final.json \\
        --qa reports/label_qa/run3/label_qa.tsv --out ../Synthetic_data/source/data/corpus/hf_train_lines.txt
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from source.service.eval_pages import read_gt
from source.utils.common import abs_path, load_master
from source.utils.text.unicode_text import normalize_label


def load_splits(split_file, n_rows):
    data = json.loads(Path(split_file).read_text(encoding="utf-8"))
    splits = {}
    for key, value in data["rows"].items():
        splits[int(key)] = value["split"] if isinstance(value, dict) else value
    missing = [r for r in range(n_rows) if r not in splits]
    if missing:
        sys.exit(f"ERROR: {len(missing)} rows have no split in {split_file}")
    return splits


def load_suspicious(qa_tsv):
    with open(qa_tsv, "r", encoding="utf-8", newline="") as f:
        return {int(r["row"]): (r["split"], r["is_suspicious"] == "1") for r in csv.DictReader(f, delimiter="\t")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="master config (default source/config/cfg_train.yml)")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--qa", required=True, help="label_qa.tsv (is_suspicious column) written by label_qa.py")
    ap.add_argument("--out", required=True, help="text file to create; must not exist")
    ap.add_argument("--min-chars", type=int, default=10, help="drop lines shorter than this after normalization (default 10)")
    ap.add_argument("--nukta", choices=["nfc", "precomposed"], default=None, help="default: labels.nukta_form")
    args = ap.parse_args()

    out = abs_path(args.out)
    if out.exists():
        sys.exit(f"ERROR: {out} already exists; nothing is overwritten")
    master = load_master(args.config)
    form = args.nukta or master["labels"]["nukta_form"]
    rows = read_gt(abs_path(args.gt))
    splits = load_splits(abs_path(args.split_file), len(rows))
    qa = load_suspicious(abs_path(args.qa))

    skipped = {"dev": 0, "test": 0, "train_suspicious": 0}
    seen, kept, n_train, raw_lines, short, dup = set(), [], 0, 0, 0, 0
    for r in rows:
        sp = splits[r["row"]]
        if r["row"] not in qa or qa[r["row"]][0] != sp:
            sys.exit(f"ERROR: row {r['row']} is missing from {args.qa} or its split there differs from the split file")
        if sp != "train":
            skipped[sp] += 1
            continue
        if qa[r["row"]][1]:
            skipped["train_suspicious"] += 1
            continue
        n_train += 1
        for line in r["text"].splitlines():
            text = normalize_label(line, form)
            if not text:
                continue
            raw_lines += 1
            if len(text) < args.min_chars:
                short += 1
            elif text in seen:
                dup += 1
            else:
                seen.add(text)
                kept.append(text)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(kept) + "\n", encoding="utf-8", newline="\n")
    words = {w for t in kept for w in t.split(" ")}
    chars = sum(len(t) for t in kept)
    print(f"normalization form: {form}")
    print(f"rows used: {n_train} train rows | excluded rows: dev {skipped['dev']}, test {skipped['test']}, suspicious train {skipped['train_suspicious']}")
    print(f"non-empty lines after normalization: {raw_lines} | dropped under {args.min_chars} chars: {short} | dropped duplicates: {dup}")
    print(f"written: {out}")
    print(f"corpus lines: {len(kept)} | characters: {chars} | distinct words: {len(words)} | mean line length: {chars / max(1, len(kept)):.1f}")


if __name__ == "__main__":
    main()
