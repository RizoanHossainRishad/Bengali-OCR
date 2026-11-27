"""Page-level evaluation: infer_pipeline JSON against full-page ground-truth text. Three modes.

Ground truth is a UTF-8 JSONL file, one page per line:  {"image": "images/00001.png", "text": "<page text>", "row": 1}
("image" must equal the "image" field of the infer_pipeline JSON, i.e. the path relative to its --input folder; "row" is
optional and defaults to the line number). export_hf_pages (README) writes this file from the Hugging Face dataset.

1. Evaluate (default). Rebuilds each page's text from the predicted boxes with source/utils/text/reading_order.py, normalizes
   both sides with unicode_text.normalize_label, and reports page-level CER and WER (micro average, bootstrap 95% CI over
   pages) in four variants (raw; danda-squashed; hyphen-rejoined; both), plus a per-page TSV and a summary. Pages whose
   transcript is shorter than --min-chars are skipped and counted.
       python -m source.service.eval_pages --pred RESULTS --gt gt.jsonl --name run1
       python -m source.service.eval_pages --pred RESULTS --gt gt.jsonl --split-file split_final.json --only dev --name run1_dev

2. Audit (--audit): statistics of the ground truth itself (length, character inventory against the dictionary, spacing
   before danda and other marks, digit forms, Unicode forms). Run this before trusting any number from mode 1.
       python -m source.service.eval_pages --audit --gt gt.jsonl [--dict source/data/rec_dict.txt]

3. Split proposal (--propose-split): contiguous row blocks, never random, with a purge gap at every cut.
   --find-boundaries first lists candidate book boundaries (running-header titles + style change) to confirm.
       python -m source.service.eval_pages --propose-split --gt gt.jsonl --ratios 70:15:15 --purge 5 [--boundaries starts.txt]

Evaluation output goes to <reports_root>/eval_pages/<name>/ and an existing folder is never touched.
"""
import argparse
import collections
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

from source.constants.ocr_constants import DEFAULT_PUNCT, PRECOMPOSED_NUKTA, ZWJ, ZWNJ
from source.utils.common import abs_path, describe, load_master, reports_root
from source.utils.text.reading_order import PUNCT_POLICIES, rebuild_page
from source.utils.text.text_metrics import HAS_RAPIDFUZZ, bootstrap_ci, char_errors, word_errors
from source.utils.text.unicode_text import ALLOWED_CHARS, category, normalize_label

SPACE_BEFORE_MARKS = re.compile(r"\s+([।॥,;:!?])")


# ------------------------------------------------------------------------------------------------ input
def read_gt(path):
    rows, seen = [], set()
    with open(path, "r", encoding="utf-8") as f:
        for no, line in enumerate(f):
            if not line.strip():
                continue
            try:
                o = json.loads(line)
                image, text = o["image"], o["text"]
            except (ValueError, KeyError, TypeError):
                sys.exit(f"ERROR: {path}:{no + 1} is not a JSON object with 'image' and 'text'")
            image = str(image).replace("\\", "/")
            if image in seen:
                sys.exit(f"ERROR: {path}:{no + 1} duplicate image {image!r}")
            seen.add(image)
            rows.append({"row": int(o.get("row", no)), "image": image, "text": str(text)})
    if not rows:
        sys.exit(f"ERROR: {path} has no rows")
    return rows


def load_predictions(path):
    """{image: record} from an infer_pipeline output folder, its predictions.json, or one JSON file."""
    p = Path(path)
    if p.is_dir():
        combined = p / "predictions.json"
        if combined.is_file():
            records = json.loads(combined.read_text(encoding="utf-8"))["images"]
        else:
            records = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((p / "json").rglob("*.json"))]
    elif p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        records = data["images"] if "images" in data else [data]
    else:
        sys.exit(f"ERROR: {p} not found")
    for r in records:
        if not str(r.get("schema_version", "")).startswith("1."):
            sys.exit(f"ERROR: unsupported schema_version {r.get('schema_version')!r} (this tool reads 1.x)")
    return {str(r["image"]).replace("\\", "/"): r for r in records}


DANDA_SPACE = re.compile(r"\s+([\u0964\u0965])")
# A line ends with an ASCII hyphen and the next non-empty line starts with a Bengali letter (blank lines in between are
# ignored). Lines ending in a dash (em dash) or followed by a digit, quote or bracket are not word breaks.
HYPHEN_BREAK = re.compile(r"(?<=[\u0980-\u09ff])-[ \t]*\n(?:[ \t]*\n)*[ \t]*(?=[\u0980-\u09ff])")


def prepare_text(text, nukta):
    return normalize_label(text, nukta)


def squash_danda(text):
    """The 'danda-squashed' variant: delete the space (if any) before a danda or double danda."""
    return DANDA_SPACE.sub(r"\1", text)


def rejoin_hyphens(raw_text):
    """The 'hyphen-rejoined' variant, applied to RAW text (it needs the line breaks): delete a line-end hyphen and the
    line break after it, so 'বিজ্ঞা-\\nন' becomes 'বিজ্ঞান'. A real compound hyphen at a line end is removed too; this is
    harmless because the same rule runs on both sides. Empty lines never matter: normalize_label turns every run of
    line breaks into one space, in every variant."""
    return HYPHEN_BREAK.sub("", raw_text)


# name -> (rejoin hyphens before normalizing, squash danda after normalizing). Column prefixes of pages.tsv: "" "sq_" "hy_" "all_"
VARIANTS = {"": (False, False), "sq_": (False, True), "hy_": (True, False), "all_": (True, True)}


def variant_text(raw_text, nukta, rejoin, squash):
    text = prepare_text(rejoin_hyphens(raw_text) if rejoin else raw_text, nukta)
    return squash_danda(text) if squash else text


def score_pair(ref, hyp):
    """(char edits, ref chars, word edits, ref words) for one pair of normalized strings."""
    ce, cn = char_errors(ref, hyp)
    we, wn = word_errors(ref, hyp)
    return ce, cn, we, wn


def select_split(gt, split_file, only):
    """Keep the ground-truth rows of one split ('train', 'dev', 'test') from a split JSON written by --propose-split.
    The stored hash of the locked test rows is recomputed first: a split file that was edited by hand is refused."""
    import hashlib
    data = json.loads(Path(split_file).read_text(encoding="utf-8"))
    split_of = {int(r): sp for r, sp in data["rows"].items()}
    stored = data.get("locked_test_sha256")
    if stored:
        test_rows = sorted(r for r, sp in split_of.items() if sp == "test")
        if hashlib.sha256(",".join(map(str, test_rows)).encode()).hexdigest() != stored:
            sys.exit(f"ERROR: {split_file}: the test rows no longer match the stored locked_test_sha256; the file was edited")
    unknown = [g["row"] for g in gt if g["row"] not in split_of]
    if unknown:
        print(f"note: {len(unknown)} ground-truth rows are not in the split file (purged or new) and are left out")
    kept = [g for g in gt if split_of.get(g["row"]) == only]
    if not kept:
        sys.exit(f"ERROR: no ground-truth row is assigned to split {only!r} in {split_file}")
    print(f"split {only!r} from {split_file}: {len(kept)} of {len(gt)} rows")
    return kept


def evaluate(args, master):
    gt = read_gt(args.gt)
    if bool(args.split_file) != bool(args.only):
        sys.exit("ERROR: --split-file and --only go together")
    if args.split_file:
        gt = select_split(gt, args.split_file, args.only)
    preds = load_predictions(args.pred)
    nukta = args.nukta or master["labels"]["nukta_form"]
    out = reports_root(master) / "eval_pages" / (args.name or Path(args.pred).name)
    if out.exists():
        sys.exit(f"ERROR: {out} already exists; refusing to touch it. Use --name for another folder.")
    rows, skipped_short = [], 0
    for g in gt:
        ref = prepare_text(g["text"], nukta)
        if len(ref) < args.min_chars:
            skipped_short += 1
            continue
        rec = preds.get(g["image"])
        status, raw_hyp, n_items, n_lines = "ok", "", 0, 0
        if rec is None:
            status = "missing"
        elif rec.get("error"):
            status = "error"
        else:
            items = rec.get("items", [])
            raw_hyp, lines = rebuild_page(items, args.line_tol, args.punct, args.max_gap)
            n_items, n_lines = len(items), len(lines)
        if status != "ok" and args.missing == "skip":
            rows.append({"row": g["row"], "image": g["image"], "status": status, "skip": True})
            continue
        row = {"row": g["row"], "image": g["image"], "status": status, "hyp_chars": len(prepare_text(raw_hyp, nukta)),
               "items": n_items, "lines": n_lines, "skip": False}
        for prefix, (rejoin, squash) in VARIANTS.items():
            r_txt = variant_text(g["text"], nukta, rejoin, squash)
            h_txt = variant_text(raw_hyp, nukta, rejoin, squash)
            ce, cn, we, wn = score_pair(r_txt, h_txt)
            row.update({f"{prefix}ref_chars": cn, f"{prefix}char_edits": ce, f"{prefix}cer": ce / max(1, cn),
                        f"{prefix}word_edits": we, f"{prefix}ref_words": wn, f"{prefix}wer": we / max(1, wn)})
        ns_ref, ns_hyp = re.sub(r"\s+", "", ref), re.sub(r"\s+", "", prepare_text(raw_hyp, nukta))
        ne, nn = char_errors(ns_ref, ns_hyp)
        row.update({"ns_edits": ne, "ns_chars": nn, "ns_cer": ne / max(1, nn)})
        rows.append(row)
    used = [r for r in rows if not r["skip"]]
    if not used:
        sys.exit("ERROR: no page could be evaluated")
    out.mkdir(parents=True)
    cols = ["row", "image", "status", "ref_chars", "hyp_chars", "items", "lines"]
    for prefix in VARIANTS:
        cols += [f"{prefix}char_edits", f"{prefix}cer", f"{prefix}word_edits", f"{prefix}ref_words", f"{prefix}wer"]
    cols += ["ns_edits", "ns_chars", "ns_cer"]
    with open(out / "pages.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(cols) + "\n")
        for r in used:
            f.write("\t".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
    ok = [r for r in used if r["status"] == "ok"]
    ci = lambda rs, e, n: bootstrap_ci([r[e] for r in rs], [r[n] for r in rs], args.boot, args.seed)
    pct = lambda t: f"{100 * t[0]:6.2f}%  (95% CI {100 * t[1]:.2f}% - {100 * t[2]:.2f}%)"
    names = {"": "raw", "sq_": "danda-squashed", "hy_": "hyphen-rejoined", "all_": "danda-squashed + hyphen-rejoined"}
    macro = sum(r["cer"] for r in used) / len(used)
    lines = [
        f"pages in ground truth: {len(gt)} | skipped, transcript under {args.min_chars} characters: {skipped_short} | "
        f"evaluated: {len(used)} (ok {len(ok)}, missing prediction {sum(r['status'] == 'missing' for r in used)}, "
        f"failed image {sum(r['status'] == 'error' for r in used)}; --missing {args.missing})",
        f"settings: nukta_form={nukta} line_tol={args.line_tol} max_gap={args.max_gap} punct={args.punct} "
        f"bootstrap={args.boot} seed={args.seed}"
        + ("" if HAS_RAPIDFUZZ else "  [rapidfuzz not installed: slow fallback edit distance]"),
        "Score variants (all four are always computed; line breaks and empty lines never count in ANY variant, because "
        "normalization turns every run of line breaks into one space):",
        "  raw                  the text as it is; a line-end hyphen stays as 'word- next'",
        "  danda-squashed       first deletes the space before । and ॥ on BOTH sides",
        "  hyphen-rejoined      first deletes a line-end '-' and the line break after it when the next line starts with a "
        "Bengali letter, on BOTH sides",
        "  danda-squashed + hyphen-rejoined   both rules",
        "page CER (micro, spaces counted)"]
    for prefix, name in names.items():
        lines.append(f"  {name:<34} {pct(ci(used, prefix + 'char_edits', prefix + 'ref_chars'))}")
    lines.append("page WER (micro)")
    for prefix, name in names.items():
        lines.append(f"  {name:<34} {pct(ci(used, prefix + 'word_edits', prefix + 'ref_words'))}")
    lines += [
        f"page CER (micro, spaces ignored)                 : {pct(ci(used, 'ns_edits', 'ns_chars'))}",
        "page CER, only pages that have a prediction  raw: "
        + (pct(ci(ok, 'char_edits', 'ref_chars')) if ok else "n/a"),
        f"page CER macro mean (each page equal weight), raw: {100 * macro:.2f}%",
        "per-page CER (raw): " + describe([100 * r["cer"] for r in used]) + "  (percent)",
        f"written: {out / 'pages.tsv'}",
    ]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------ mode 2
def read_dictionary(path):
    if path and Path(path).is_file():
        return {ln.rstrip("\n") for ln in open(path, encoding="utf-8")} | {" "}, str(path)
    return set(ALLOWED_CHARS), "built-in base set (Bengali block + ASCII + common punctuation + ZWJ/ZWNJ); " \
                               "no dictionary file given or found"


def audit(args, master):
    gt = read_gt(args.gt)
    dict_path = args.dict or str(abs_path(master["rec"]["dict_path"]))
    dic, dic_src = read_dictionary(dict_path)
    texts = [g["text"] for g in gt]
    norm = [normalize_label(t, args.nukta or master["labels"]["nukta_form"]) for t in texts]
    print(f"AUDIT of {args.gt}: {len(gt)} pages")
    short_rows = [(g["row"], len(t), t) for g, t in zip(gt, norm) if len(t) < args.min_chars]
    short = len(short_rows)
    print(f"\n== length (after normalization)\n  transcripts under {args.min_chars} characters (skipped by evaluation): "
          f"{short} ({short / len(gt):.1%}); of these empty: {sum(1 for _, n, _ in short_rows if n == 0)}")
    for row, n, t in short_rows[:args.list_short]:
        print(f"    row {row}: {n} chars {t[:40]!r}")
    if short > args.list_short:
        print(f"    ... and {short - args.list_short} more (--list-short N shows more)")
    print("  characters per page: " + describe([len(t) for t in norm]))
    print("  words per page:      " + describe([len(t.split()) for t in norm]))
    print("  text lines per page (newlines in the RAW text): " + describe([len([l for l in t.split("\n") if l.strip()]) for t in texts]))
    empty_inside = sum("\n\n" in t for t in texts)
    hyphen_ends = sum(len(re.findall("-[ \\t]*\n", t)) for t in texts)
    rejoinable = sum(len(HYPHEN_BREAK.findall(t)) for t in texts)
    dash_ends = sum(len(re.findall("\u2014[ \\t]*\n", t)) for t in texts)
    print(f"  pages with an empty line inside: {empty_inside} (never scored: line breaks collapse to one space)")
    print(f"  line-end '-': {hyphen_ends} occurrences, of which {rejoinable} match the hyphen-rejoin rule (Bengali letter "
          f"on both sides); line-end em dash: {dash_ends} (not rejoined)")

    raw = "".join(texts)
    n = collections.Counter(raw)
    print("\n== Unicode forms (RAW text, before normalization)")
    non_nfc = sum(unicodedata.normalize("NFC", t) != t for t in texts)
    pre = {hex(ord(k)): n[k] for k in PRECOMPOSED_NUKTA}
    dec = {f"U+{ord(v[0]):04X}+09BC": raw.count(v) for v in PRECOMPOSED_NUKTA.values()}
    print(f"  pages that are not NFC-stable: {non_nfc} ({non_nfc / len(gt):.1%})")
    print(f"  precomposed nukta letters {pre}  vs  decomposed (base + U+09BC) {dec}")
    zwsp, bom, nbsp = n["\u200b"], n["\ufeff"], n["\u00a0"]
    bidi, tabs, crs = n["\u200e"] + n["\u200f"], n["\t"], n["\r"]
    print(f"  ZWJ {n[ZWJ]}, ZWNJ {n[ZWNJ]}, ZWSP {zwsp}, BOM {bom}, NBSP {nbsp}, bidi marks {bidi}, tabs {tabs}, "
          f"carriage returns {crs}")
    print("  => normalize_label removes ZWSP/BOM/bidi marks and turns NBSP/tab/CR into spaces; it keeps ZWJ/ZWNJ.")

    print("\n== character inventory (after normalization) against the dictionary")
    print(f"  dictionary: {dic_src}")
    inv = collections.Counter("".join(norm))
    total = sum(inv.values())
    missing = {c: v for c, v in inv.items() if c not in dic and c != "\n"}
    miss_total = sum(missing.values())
    print(f"  distinct characters: {len(inv)}; not in the dictionary: {len(missing)} distinct, {miss_total} occurrences "
          f"({miss_total / max(1, total):.3%} of all characters)")
    by_cat = collections.Counter()
    for c, v in missing.items():
        by_cat[unicodedata.name(c, "?").split()[0]] += v
    print("  missing characters by script: " + ", ".join(f"{k}={v}" for k, v in by_cat.most_common(8)))
    for c, v in sorted(missing.items(), key=lambda kv: -kv[1])[:12]:
        print(f"    {c!r} U+{ord(c):04X} {unicodedata.name(c, '?')}: {v}")
    cats = collections.Counter(category(c) for c in "".join(norm) if not c.isspace())
    cat_total = sum(cats.values())
    print("  by class: " + ", ".join(f"{k} {v / cat_total:.1%}" for k, v in cats.most_common()))

    print("\n== spacing before marks (RAW text)")
    for label, marks in (("danda ।", "।"), ("double danda ॥", "॥"), ("comma/semicolon/colon/!/?", ",;:!?")):
        spaced = len(re.findall(rf"[ \t]+[{marks}]", raw))
        glued = len(re.findall(rf"[^\s{marks}][{marks}]", raw))
        line_start = len(re.findall(rf"(?m)^[{marks}]", raw))
        print(f"  {label}: preceded by a space {spaced}, glued to the previous character {glued}, at line start {line_start}"
              f"   (space share {spaced / max(1, spaced + glued):.1%})")
    print("  => the reading-order helper glues closing marks (punct=attach); the 'danda-squashed' score variant removes "
          "the space before । and ॥ on both sides.")

    print("\n== digit forms")
    bn_d, as_d = sum(n[c] for c in "০১২৩৪৫৬৭৮৯"), sum(n[c] for c in "0123456789")
    mixed_tok = sum(1 for t in raw.split() if re.search(r"[০-৯]", t) and re.search(r"[0-9]", t))
    pages_bn = sum(bool(re.search(r"[০-৯]", t)) for t in texts)
    pages_as = sum(bool(re.search(r"[0-9]", t)) for t in texts)
    pages_both = sum(bool(re.search(r"[০-৯]", t)) and bool(re.search(r"[0-9]", t)) for t in texts)
    print(f"  Bengali digits {bn_d}, ASCII digits {as_d}; tokens mixing both {mixed_tok}")
    print(f"  pages with Bengali digits {pages_bn}, with ASCII digits {pages_as}, with both {pages_both}")


# ------------------------------------------------------------------------------------------------ book boundaries
STYLE_NAMES = ["danda_space", "punct_space", "bn_digit_share", "curly_quotes", "precomposed", "mean_line_len", "tabs_per_1k",
               "log_width", "log_height", "paper_mean", "ink_p5"]


def header_title(text):
    """Title text of a running header: a line with at least 3 tabs (a tab leader), digits and tabs removed."""
    lines = [l for l in text.split("\n") if l.strip()]
    for ln in lines[:2] + lines[-1:]:
        if ln.count("\t") >= 3:
            title = re.sub(r"\s+", " ", re.sub(r"[\t\d\u09e6-\u09ef]+", " ", ln)).strip()
            if 2 <= len(title) <= 45:
                return title
    return None


def run_title(rows, first, last, min_count=3):
    """Book title of rows first..last: the running-header title seen most often there (facing pages alternate the book
    title with a chapter title, and the book title is the one that repeats across chapters). None if fewer than
    `min_count` header pages."""
    counts = collections.Counter(t for t in (header_title(rows[i]["text"]) for i in range(first, last + 1)) if t)
    if not counts:
        return None
    title, n = counts.most_common(1)[0]
    return title if n >= min_count else None


def style_features(rows, image_root=None):
    """One row of features per page (NaN where a page has too little text to measure)."""
    import numpy as np
    out = []
    for r in rows:
        t = r["text"]
        n = max(1, len(t))
        sp, gl = len(re.findall(r"[ \t]+[\u0964\u0965]", t)), len(re.findall(r"[^\s\u0964\u0965][\u0964\u0965]", t))
        cs, cg = len(re.findall(r"[ \t]+[,;:!?]", t)), len(re.findall(r"[^\s,;:!?][,;:!?]", t))
        bd, ad = len(re.findall("[\u09e6-\u09ef]", t)), len(re.findall("[0-9]", t))
        curly, straight = len(re.findall("[\u201c\u201d\u2018\u2019]", t)), len(re.findall("[\"']", t))
        pre, dec = len(re.findall("[\u09dc\u09dd\u09df]", t)), len(re.findall("[\u09a1\u09a2\u09af]\u09bc", t))
        lines = [l for l in t.split("\n") if l.strip()]
        rate = lambda a, b: a / (a + b) if a + b >= 3 else np.nan
        row = [rate(sp, gl), rate(cs, cg), rate(bd, ad), rate(curly, straight), rate(pre, dec),
               float(np.mean([len(l) for l in lines])) if lines and len(t) >= 200 else np.nan, t.count("\t") / n * 1000]
        if image_root is not None:
            from PIL import Image
            with Image.open(Path(image_root) / r["image"]) as im:
                w, h = im.size
                g = np.asarray(im.convert("L").resize((64, 64)), dtype=float)
            row += [float(np.log(w)), float(np.log(h)), g.mean() / 255, float(np.percentile(g, 5)) / 255]
        else:
            row += [np.nan] * 4
        out.append(row)
    return np.array(out)


def style_change_scores(feats, window=8):
    """Score per row: how different the mean style of the `window` rows before it is from the `window` rows after it."""
    import numpy as np
    n = len(feats)
    with np.errstate(all="ignore"):
        sd = np.nanstd(feats, axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    scores = np.zeros(n)
    for i in range(window, n - window + 1):
        with np.errstate(all="ignore"):
            d = np.abs(np.nanmean(feats[i - window:i], axis=0) - np.nanmean(feats[i:i + window], axis=0)) / sd
        ok = ~np.isnan(d)
        if ok.sum() >= 4:
            scores[i] = float(np.mean(d[ok]))
    return scores


BN_TO_ASCII = str.maketrans("\u09e6\u09e7\u09e8\u09e9\u09ea\u09eb\u09ec\u09ed\u09ee\u09ef", "0123456789")


def page_number(text):
    """Printed page number: a line that is only digits, or a running header with the number at one end of a tab leader."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    for ln in lines[:2] + lines[-2:]:
        t = ln.translate(BN_TO_ASCII)
        if re.fullmatch(r"\d{1,4}", t):
            return int(t)
        if ln.count("\t") >= 3:
            m = re.fullmatch(r"\s*(\d{1,4})\s+.*|.*\s+(\d{1,4})\s*", t)
            if m:
                return int(m.group(1) or m.group(2))
    return None


def number_runs(rows, min_numbered=3, max_gap=8):
    """Excerpts of consecutive pages: runs of rows whose (page number - row index) is constant.

    Returns [{"first", "last", "n", "p_first", "p_last"}] where first/last are the first and last NUMBERED rows of a run.
    A single numbered row with a different offset between two runs of equal offset is treated as a misread number."""
    runs = []
    for i, r in enumerate(rows):
        pn = page_number(r["text"])
        if pn is None:
            continue
        off = pn - i
        if runs and runs[-1]["off"] == off and i - runs[-1]["last"] <= max_gap:
            runs[-1].update(last=i, n=runs[-1]["n"] + 1, p_last=pn)
        else:
            runs.append({"off": off, "first": i, "last": i, "n": 1, "p_first": pn, "p_last": pn})
    merged = []
    for k, run in enumerate(runs):
        if run["n"] == 1 and 0 < k < len(runs) - 1 and runs[k - 1]["off"] == runs[k + 1]["off"]:
            continue  # misread number
        if merged and merged[-1]["off"] == run["off"] and run["first"] - merged[-1]["last"] <= max_gap:
            merged[-1].update(last=run["last"], n=merged[-1]["n"] + run["n"], p_last=run["p_last"])
        else:
            merged.append(dict(run))
    return [r for r in merged if r["n"] >= min_numbered]


def find_boundaries(args, master):
    if args.out and Path(args.out).exists():
        sys.exit(f"ERROR: {args.out} already exists; refusing to overwrite")
    import numpy as np
    gt = read_gt(args.gt)
    rows = sorted(gt, key=lambda g: g["row"])
    n = len(rows)
    first40 = lambda i: rows[i]["text"].replace("\n", " / ").replace("\t", ">")[:40]
    runs = number_runs(rows)
    scores = style_change_scores(style_features(rows, args.image_root), args.window)
    for run in runs:
        run["book"] = run_title(rows, run["first"], run["last"])

    cands = {}

    def add(row, evidence, same, reason, before, after):
        c = cands.setdefault(row, {"evidence": [], "same_book": same, "before": before, "after": after, "reason": reason})
        c["evidence"].append(evidence)
        c["same_book"] = c["same_book"] and same

    for k in range(1, len(runs)):
        prev, cur = runs[k - 1], runs[k]
        lo, hi = prev["last"] + 1, cur["first"]
        missing = cur["p_first"] - prev["p_last"] - (cur["first"] - prev["last"])  # pages absent between the two runs
        same_title = prev["book"] is not None and prev["book"] == cur["book"]
        small_skip = 0 < missing <= args.max_missing_pages
        same = same_title or small_skip
        reason = "same running-header title" if same_title else "small forward page skip"
        jump = f"page numbers {prev['p_last']} (row {prev['last']}) -> {cur['p_first']} (row {cur['first']})"
        if small_skip:
            jump += f"; only {missing} page(s) missing: probably the same excerpt"
        if hi - lo <= 4:  # (almost) adjacent: place the cut by style change inside the small gap
            best = max(range(lo, hi + 1), key=lambda i: scores[i]) if hi > lo else hi
            add(best, jump + (f"; start lies in rows {lo}-{hi}" if hi > lo else ""), same, reason, prev["book"], cur["book"])
        else:  # a long gap of rows with no page number: the cut can be at either end
            add(lo, jump + f"; rows {lo}-{hi - 1} carry no page number. Cut placed right after the previous excerpt "
                           "(may be a few rows late)", same, reason, prev["book"], cur["book"])
            guess = max(lo, cur["first"] - (cur["p_first"] - 1)) if cur["p_first"] <= 6 else cur["first"]
            if guess - lo >= 3:
                add(guess, f"start of the next excerpt back-calculated from its page number {cur['p_first']} at row "
                           f"{cur['first']}", same, reason, prev["book"], cur["book"])
    interior = np.zeros(n, dtype=bool)
    for run in runs:
        interior[run["first"] + 1:run["last"] + 1] = True
    for i in range(args.window, n - args.window + 1):
        if scores[i] >= args.min_score and scores[i] == scores[max(0, i - args.window):i + args.window].max() \
                and not interior[i] and not any(abs(c - i) <= 3 for c in cands):
            cands[i] = {"evidence": [f"style change {scores[i]:.2f} (no page-number evidence here)"], "same_book": False,
                        "before": None, "after": None}
    covered = sum(r["last"] - r["first"] + 1 for r in runs)
    print(f"{n} rows | {len(runs)} excerpts of consecutive pages found from printed page numbers "
          f"(covering {covered} rows) | {len({r['book'] for r in runs if r['book']})} distinct running-header book titles | "
          f"{len(cands)} candidate boundaries")
    print("\nexcerpts (consecutive pages): rows, page numbers, running-header book if any, first 40 characters")
    for r in runs:
        print(f"  rows {r['first']:4d}-{r['last']:4d} | pages {r['p_first']:4d}-{r['p_last']:4d} | {str(r['book'] or '-'):30.30} | {first40(r['first'])!r}")
    print("\ncandidate boundaries (row R = first page of a new excerpt/book). 'same book?' = same running-header title on both "
          f"sides, or at most {args.max_missing_pages} pages missing in a forward page-number jump")
    for r_ in sorted(cands):
        c = cands[r_]
        flag = f"  [same book? {c['reason']}]" if c["same_book"] else ""
        print(f"  row {r_:4d} | {first40(r_)!r}{flag}")
        for ev in c["evidence"]:
            print(f"           {ev}")
    if args.out:
        out = Path(args.out)
        if out.exists():
            sys.exit(f"ERROR: {out} already exists; refusing to overwrite")
        starts = sorted({0} | {r_ for r_, c in cands.items() if not c["same_book"]})
        out.write_text("\n".join(str(r_) for r_ in starts) + "\n")
        print(f"\nwritten: {out} ({len(starts)} unit starts, one row index per line; 'same book?' boundaries are left out; "
              "edit it, then pass it as --boundaries)")


# ------------------------------------------------------------------------------------------------ mode 3
def book_units(rows, starts):
    """Units between consecutive start rows, each with its running-header book title (or None)."""
    starts = sorted(set(starts) | {0})
    units = []
    for k, a in enumerate(starts):
        b = (starts[k + 1] if k + 1 < len(starts) else len(rows)) - 1
        units.append({"id": k, "first": a, "last": b, "rows": b - a + 1, "title": run_title(rows, a, b),
                      "text": rows[a]["text"].replace("\n", " / ").replace("\t", ">")[:40]})
    return units


def holdout_books(args, rows):
    """Whole-book holdout: --dev-books and --test-books BOOKS go to dev/test, the rest is train (training / pseudo-labels).
    A book is a group of units that share a running-header title (all excerpts of it move together), or a single unit."""
    if args.out and Path(args.out).exists():  # fail before any work, not after a long selection
        sys.exit(f"ERROR: {args.out} already exists; refusing to overwrite")
    if not args.boundaries:
        sys.exit("ERROR: --holdout-books needs --boundaries (the first row of every excerpt/book, one per line)")
    units = book_units(rows, [int(x) for x in Path(args.boundaries).read_text().split()])
    groups = collections.OrderedDict()
    for u in units:
        groups.setdefault(("title", u["title"]) if u["title"] else ("unit", u["id"]), []).append(u)
    books = [{"key": k, "units": v, "rows": sum(u["rows"] for u in v), "title": v[0]["title"]} for k, v in groups.items()]
    for i, bk in enumerate(books):
        bk["book_id"] = i
    # a book that is too small gives a noisy score, and one that is too large would dominate the held-out set
    eligible = [bk for bk in books if args.min_rows <= bk["rows"] <= args.max_rows]
    rng = random.Random(args.seed)

    def pick(pool, k, label):
        textbooks = [bk for bk in pool if bk["title"]]
        literary = [bk for bk in pool if not bk["title"]]
        order = ([literary, textbooks] * k)[:k] if textbooks and literary else [pool] * k  # one of each kind if possible
        chosen = []
        for group in order:
            group = [bk for bk in group if bk not in chosen]
            if not group:
                sys.exit(f"ERROR: not enough eligible books ({args.min_rows}-{args.max_rows} rows) for {label}")
            chosen.append(rng.choice(group))
        return chosen

    ids = lambda text: [int(x) for x in text.split(",") if x.strip()] if text else None
    by_id = {bk["book_id"]: bk for bk in books}
    test = [by_id[i] for i in ids(args.test_ids)] if args.test_ids else pick(eligible, args.test_books, "test")
    dev = [by_id[i] for i in ids(args.dev_ids)] if args.dev_ids else pick([bk for bk in eligible if bk not in test], args.dev_books, "dev")
    split_of = {bk["book_id"]: "train" for bk in books}
    split_of.update({bk["book_id"]: "dev" for bk in dev})
    split_of.update({bk["book_id"]: "test" for bk in test})
    print(f"{len(rows)} rows, {len(units)} excerpts/units, {len(books)} books after grouping by running-header title; "
          f"{len(eligible)} books have {args.min_rows}-{args.max_rows} rows (eligible for holdout); seed {args.seed}")
    print(f"{'book':>4} {'split':<6} {'rows':>5}  units (first-last rows)  running-header title / first 40 characters")
    row_split = {}
    for bk in books:
        spans = ", ".join(f"{u['first']}-{u['last']}" for u in bk["units"])
        label = bk["title"] or repr(bk["units"][0]["text"])
        print(f"{bk['book_id']:4d} {split_of[bk['book_id']]:<6} {bk['rows']:5d}  {spans:<24.24} {label}")
        for u in bk["units"]:
            for r in range(u["first"], u["last"] + 1):
                row_split[r] = split_of[bk["book_id"]]
    counts = collections.Counter(row_split.values())
    print("rows per split: " + ", ".join(f"{k}={counts[k]}" for k in ("train", "dev", "test")))
    test_rows = sorted(r for r, sp in row_split.items() if sp == "test")
    import hashlib
    digest = hashlib.sha256(",".join(map(str, test_rows)).encode()).hexdigest()
    print(f"locked test: {len(test_rows)} rows; sha256 of the sorted row list: {digest[:16]}... "
          "(stored in the JSON; recompute it to detect any change)")
    if args.out:
        out = Path(args.out)
        if out.exists():
            sys.exit(f"ERROR: {out} already exists; refusing to overwrite")
        out.write_text(json.dumps({
            "mode": "whole-book holdout", "seed": args.seed, "boundaries_file": str(args.boundaries),
            "books": [{"book_id": bk["book_id"], "split": split_of[bk["book_id"]], "title": bk["title"], "rows": bk["rows"],
                       "units": [[u["first"], u["last"]] for u in bk["units"]]} for bk in books],
            "rows": {str(r): sp for r, sp in sorted(row_split.items())}, "locked_test_sha256": digest},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"written: {out}")


def propose_split(args, master):
    if args.out and Path(args.out).exists():
        sys.exit(f"ERROR: {args.out} already exists; refusing to overwrite")
    gt = read_gt(args.gt)
    if args.holdout_books:
        return holdout_books(args, sorted(gt, key=lambda g: g["row"]))
    n = len(gt)
    parts = [float(x) for x in args.ratios.split(":")]
    if len(parts) != 3 or min(parts) <= 0:
        sys.exit("ERROR: --ratios needs three positive numbers like 70:15:15 (train:val:test)")
    names = ["train", "val", "test"]
    starts = sorted({int(x) for x in Path(args.boundaries).read_text().split()}) if args.boundaries else []

    def snap(cut):
        return min(starts, key=lambda s: abs(s - cut)) if starts else cut

    if args.blocks:
        k = args.blocks
        edges = [snap(round(i * n / k)) for i in range(k + 1)]
        edges[0], edges[-1] = 0, n
        edges = sorted(set(edges))
        order = []
        rng = random.Random(args.seed)
        slots = []
        for name, p in zip(names, parts):
            slots += [name] * max(1, round(p / sum(parts) * (len(edges) - 1)))
        slots = (slots + ["train"] * (len(edges) - 1))[: len(edges) - 1]
        rng.shuffle(slots)
        ranges = [(slots[i], edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
        how = f"{len(edges) - 1} contiguous blocks assigned to splits in a seeded shuffle (the shuffle is over BLOCKS, rows never)"
    else:
        c1, c2 = snap(round(n * parts[0] / sum(parts))), snap(round(n * (parts[0] + parts[1]) / sum(parts)))
        ranges = [("train", 0, c1), ("val", c1, c2), ("test", c2, n)]
        how = "three contiguous ranges in row order"
    # purge: rows within --purge of a boundary between DIFFERENT splits are dropped from both sides
    keep = {}
    for idx, (name, a, b) in enumerate(ranges):
        lo = a + (args.purge if idx > 0 and ranges[idx - 1][0] != name else 0)
        hi = b - (args.purge if idx + 1 < len(ranges) and ranges[idx + 1][0] != name else 0)
        for r in range(lo, hi):
            keep[r] = name
    counts = collections.Counter(keep.values())
    print(f"{n} rows, {how}; boundaries snapped to {len(starts)} supplied book starts; purge gap {args.purge} rows")
    print(f"{'split':6} {'range':>14} {'rows kept':>10}")
    for name, a, b in ranges:
        print(f"{name:6} {f'{a}..{b - 1}':>14} {sum(1 for r in range(a, b) if keep.get(r) == name):10d}")
    print(f"totals: " + ", ".join(f"{k}={counts[k]}" for k in names) + f", purged={n - sum(counts.values())}")
    if not starts:
        print("NOTE: no --boundaries file, so a cut may fall inside a book. Without book boundaries, rows next to a cut "
              "from the same book still leak style between splits; the purge gap only reduces that. Supply the first row "
              "index of each book, one per line, to snap the cuts.")
    if args.out:
        out = Path(args.out)
        if out.exists():
            sys.exit(f"ERROR: {out} already exists; refusing to overwrite")
        out.write_text(json.dumps({"ranges": [{"split": s, "start": a, "end": b} for s, a, b in ranges],
                                   "purge": args.purge, "rows": {str(r): s for r, s in sorted(keep.items())}}),
                       encoding="utf-8")
        print(f"written: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="master config (default source/config/cfg_train.yml)")
    ap.add_argument("--gt", required=True, help="ground-truth JSONL: {\"image\", \"text\", optional \"row\"}")
    ap.add_argument("--pred", help="infer_pipeline output folder, its predictions.json, or one JSON file (mode 1)")
    ap.add_argument("--name", default=None, help="result folder name under <reports_root>/eval_pages/ (default: --pred folder name)")
    ap.add_argument("--audit", action="store_true", help="mode 2: statistics of the ground truth")
    ap.add_argument("--propose-split", action="store_true", help="mode 3: block-based split proposal")
    ap.add_argument("--find-boundaries", action="store_true", help="list candidate book boundaries for you to confirm")
    ap.add_argument("--image-root", default=None, help="find-boundaries: folder holding the images (adds size/paper features)")
    ap.add_argument("--window", type=int, default=8, help="find-boundaries: rows on each side for the style comparison")
    ap.add_argument("--min-score", type=float, default=0.9, help="find-boundaries: style change score needed for a candidate")
    ap.add_argument("--max-missing-pages", type=int, default=3,
                    help="find-boundaries: a forward page-number jump of at most this many missing pages is the same excerpt")
    ap.add_argument("--min-chars", type=int, default=20, help="skip pages whose normalized transcript is shorter")
    ap.add_argument("--nukta", choices=["nfc", "precomposed"], default=None, help="default: labels.nukta_form")
    ap.add_argument("--line-tol", type=float, default=0.5, help="reading order: same-line tolerance (fraction of box height)")
    ap.add_argument("--max-gap", type=float, default=3.0, help="reading order: max horizontal gap in box heights (0 = no limit)")
    ap.add_argument("--punct", choices=list(PUNCT_POLICIES), default=DEFAULT_PUNCT, help="how marks are joined to words")
    ap.add_argument("--split-file", default=None, help="evaluate: split JSON from --propose-split (use with --only)")
    ap.add_argument("--only", choices=["train", "dev", "test"], default=None, help="evaluate: score only this split's pages")
    ap.add_argument("--missing", choices=["empty", "skip"], default="empty",
                    help="pages without a usable prediction: score as empty text (CER 100%%) or skip")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dict", default=None, help="audit: dictionary file (default rec.dict_path if it exists)")
    ap.add_argument("--list-short", type=int, default=15, help="audit: how many short/empty rows to list")
    ap.add_argument("--ratios", default="70:15:15", help="split proposal: train:val:test")
    ap.add_argument("--purge", type=int, default=5, help="split proposal: rows dropped on both sides of every cut")
    ap.add_argument("--blocks", type=int, default=0, help="split proposal: use N contiguous blocks (0 = three ranges)")
    ap.add_argument("--boundaries", default=None, help="split proposal: file with the first row index of each book")
    ap.add_argument("--out", default=None, help="split proposal / find-boundaries: write the result (never overwrites)")
    ap.add_argument("--holdout-books", action="store_true",
                    help="split proposal: whole-book holdout using --boundaries (dev/test books, the rest train)")
    ap.add_argument("--dev-books", type=int, default=2, help="holdout: number of dev books")
    ap.add_argument("--test-books", type=int, default=2, help="holdout: number of locked-test books")
    ap.add_argument("--dev-ids", default=None, help="holdout: explicit dev book ids, comma separated (overrides the random pick)")
    ap.add_argument("--test-ids", default=None, help="holdout: explicit test book ids, comma separated")
    ap.add_argument("--min-rows", type=int, default=20, help="holdout: a book needs at least this many rows to be held out")
    ap.add_argument("--max-rows", type=int, default=60, help="holdout: a book with more rows than this is never held out")
    args = ap.parse_args()
    if args.max_gap == 0:
        args.max_gap = None
    master = load_master(args.config)
    if args.audit:
        audit(args, master)
    elif args.find_boundaries:
        find_boundaries(args, master)
    elif args.propose_split:
        propose_split(args, master)
    else:
        if not args.pred:
            sys.exit("ERROR: --pred is required for evaluation")
        evaluate(args, master)


if __name__ == "__main__":
    main()
