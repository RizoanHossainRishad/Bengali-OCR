"""Self-test of the evaluation side: text_metrics, reading_order, check_reading_order, eval_pages, export_hf_pages.

Everything runs on stand-in data built under reports/selftest/<run>/ (removed afterwards unless --keep): synthetic word
pages from the generator with stand-in fonts, hand-made ground truth with known counts, and small parquet files. The
eval_pages and export_hf_pages checks go through their command lines, as a user would run them.

  metrics          edit distance, CER/WER, bootstrap interval
  reading order    tilted lines, tall narrow boxes, straight quotes, column gap, accuracy on generated pages
  eval_pages       injected errors are measured back exactly; raw / danda-squashed / hyphen-rejoined scores; --split-file; missing / failed / short pages;
                   audit counts; split proposals; whole-book holdout; candidate book boundaries
  export           parquet -> images + gt.jsonl without overwriting and without leaving a half-written folder

    python -m source.utils.selftest.selftest_eval [--keep]
"""
import argparse
import contextlib
import inspect
import io
import json
import math
import random
import re
import subprocess
import sys
import traceback
from pathlib import Path

from source.constants.ocr_constants import DEFAULT_PUNCT
from source.service import check_reading_order as cro
from source.service import eval_pages as ep
from source.utils.common import ROOT
from source.utils.selftest.testing import FIXTURES, Checker, make_master, make_workdir, remove_workdir
from source.core.tools.schema.ocr_schema import make_combined, make_item, make_record, write_json
from source.utils.text.reading_order import group_lines, join_words, rebuild_page
from source.utils.text.text_metrics import bootstrap_ci, char_errors, edit_distance, word_errors


def run_cli(module, *args):
    """Run `python -m <module> args` from the workspace root; returns (exit code, stdout + stderr)."""
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", module, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


BN_CONSONANTS_FOR_NOISE = [chr(c) for c in range(0x0995, 0x09BA)]  # Bengali consonant letters, used to inject recognition errors


def box(cx, cy, w, h, deg=0.0):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return [[cx + x * c - y * s, cy + x * s + y * c] for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]


# ------------------------------------------------------------------------------------------------ unit-level tests
def test_metrics(chk):
    print("metrics")
    chk.check(edit_distance("kitten", "sitting") == 3 and edit_distance("", "abc") == 3 and edit_distance("abc", "abc") == 0,
              "edit distance on known pairs")
    chk.check(word_errors("a b c d", "a x c") == (2, 4), "word errors count words, not characters")
    chk.check(char_errors("বাংলা", "বাংলা") == (0, 5), "identical Bengali strings have 0 errors")
    r, lo, hi = bootstrap_ci([1, 2, 0, 3], [10, 10, 10, 10])
    chk.check(abs(r - 0.15) < 1e-9 and lo <= r <= hi, "bootstrap returns the micro rate inside its interval", f"{r:.3f} [{lo:.3f}, {hi:.3f}]")
    rng = random.Random(0)
    few = bootstrap_ci([rng.randint(0, 3) for _ in range(10)], [20] * 10)
    many = bootstrap_ci([rng.randint(0, 3) for _ in range(400)], [20] * 400)
    chk.check(many[2] - many[1] < few[2] - few[1], "the interval narrows with more pages")


def test_tokens_and_join(chk):
    print("joining")
    sig = inspect.signature(rebuild_page).parameters["punct"].default
    chk.check(sig == DEFAULT_PUNCT, "rebuild_page uses the shared default punctuation policy", f"rebuild_page={sig!r} constant={DEFAULT_PUNCT!r}")
    chk.check(join_words(["বাংলাদেশ", "একটি", "দেশ", "।"]) == "বাংলাদেশ একটি দেশ।", "closing mark glues to the previous word")
    chk.check(join_words(["তারপর", "(", "অ", ")"]) == "তারপর (অ)", "opening mark glues to the next word")
    chk.check(join_words(["a", "।"], "space") == "a ।", "punct=space keeps plain spaces")
    chk.check(join_words(["Bound", '"', "পাখি", '"'], "attach", [None, True, None, False]) == 'Bound "পাখি"',
              "straight quotes follow the explicit opening flags")


def test_reading_order(chk):
    print("reading order")
    items = []
    for line, y0 in enumerate((100, 160)):
        for k, word in enumerate(["এক", "দুই", "তিন", "চার", "পাঁচ", "ছয়"]):
            x = 60 + k * 150
            y = y0 + (x - 60) * math.tan(math.radians(4))  # the whole line drifts 52 px down over its length
            items.append({"box": box(x, y, 100, 40, 4), "text": f"{word}{line}"})
    random.Random(1).shuffle(items)
    text, lines = rebuild_page(items)
    rows = text.split("\n")
    chk.check([len(l) for l in lines] == [6, 6] and rows[0].split()[0] == "এক0" and rows[1].split()[-1] == "ছয়1",
              "two tilted lines are grouped and ordered although the drift is almost a line pitch")
    tall = [{"box": box(60 + k * 80, 100, 60, 30), "text": f"w{k}"} for k in range(4)] + [{"box": box(300, 100, 10, 40), "text": "।"}]
    _, lines = rebuild_page(tall)
    chk.check(len(lines) == 1, "a tall narrow box (a danda wider than 8 px) stays on its line")
    cols = [{"box": box(60 + k * 70, 100, 60, 30), "text": f"L{k}"} for k in range(3)] + \
           [{"box": box(900 + k * 70, 100, 60, 30), "text": f"R{k}"} for k in range(3)]
    chk.check(len(group_lines(cols, max_gap=3.0)) == 2 and len(group_lines(cols, max_gap=None)) == 1,
              "max_gap keeps two distant columns apart; without it they merge")
    quote = [{"box": box(60, 100, 60, 30), "text": "Bound"}, {"box": box(120, 100, 8, 12), "text": '"'},
             {"box": box(150, 100, 60, 30), "text": "পাখি"}]
    text, _ = rebuild_page(quote)
    chk.check(text == 'Bound "পাখি', "a straight quote is attached to the nearer word (gap decides open/close)", repr(text))
    chk.check(rebuild_page([{"box": box(5, 5, 20, 10), "text": ""}])[0] == "", "items without text are ignored")


def test_reading_order_accuracy(chk, work, master):
    print("reading order accuracy on pre-generated word pages (fixtures/reading_order_pages)")
    layout = FIXTURES / "reading_order_pages" / "det_layout.jsonl"
    pages = [json.loads(l) for l in layout.read_text(encoding="utf-8").splitlines()]
    rng = random.Random(0)
    rows = [r for r in (cro.evaluate_page(p, 0.5, 3.0, "attach", False, rng) for p in pages) if r]
    m = cro.summarize(rows)
    chk.check(m["pair F1"] >= 0.93 and m["exact lines"] >= 0.85,
              f"line grouping on {m['pages']} pages / {m['true lines']} lines", f"pair F1 {m['pair F1']:.3f}, exact lines {m['exact lines']:.3f}")
    chk.check(m["order"] == 1.0 and m["text"] == 1.0, "inside a recovered line the order and the joined text are exact",
              f"order {m['order']:.3f}, text {m['text']:.3f}")
    chk.check(m["merged"] == m["cross-block"], "every merged line is two different text blocks", f"merged {m['merged']}, cross-block {m['cross-block']}")


# ------------------------------------------------------------------------------------------------ eval_pages
def write_pred(folder, records):
    (folder / "json").mkdir(parents=True, exist_ok=True)
    for r in records:
        write_json(folder / "json" / (r["image"] + ".json"), r)
    write_json(folder / "predictions.json", make_combined(records, "selftest", {}))


def test_eval_pages(chk, work, master, cfg_path):
    print("eval_pages")
    pages = [json.loads(l) for l in (FIXTURES / "reading_order_pages" / "det_layout.jsonl").read_text(encoding="utf-8").splitlines()]
    ev = work / "eval"
    ev.mkdir()
    gt, records, injected = [], [], 0
    rng = random.Random(5)
    for tag, noise in (("clean", 0.0), ("noisy", 0.1)):
        gt, records, injected, kept = [], [], 0, 0
        for pg in pages:
            blocks = {l["block"] for l in pg["lines"]}
            text = "\n".join(l["text"] for l in sorted(pg["lines"], key=lambda l: l["id"]))
            if len(blocks) != 1 or len(text) < 25 or kept >= 40:
                continue
            kept += 1
            gt.append({"image": pg["image"], "text": text, "row": kept})
            items = []
            for b in pg["boxes"]:
                w = list(b["text"])
                for i, c in enumerate(w):
                    if rng.random() < noise and c in BN_CONSONANTS_FOR_NOISE:
                        w[i] = rng.choice([x for x in BN_CONSONANTS_FOR_NOISE if x != c])
                        injected += 1
                items.append(make_item(b["points"], "".join(w), 0.9))
            rng.shuffle(items)
            records.append(make_record(pg["image"], 1000, 800, items, "selftest"))
        extra_gt = [{"image": "short.png", "text": "ছোট", "row": 900}, {"image": "nopred.png", "row": 901, "text": "এই পাতার কোনো ভবিষ্যদ্বাণী নেই এবং এটি হারিয়ে গেছে"},
                    {"image": "broken.png", "row": 902, "text": "এই পাতাটি প্রক্রিয়া করার সময় ব্যর্থ হয়েছে অনেক দীর্ঘ লেখা"}]
        records.append(make_record("broken.png", None, None, [], "selftest", error="decode failed"))
        gt_path = ev / f"{tag}_gt.jsonl"
        gt_path.write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in gt + extra_gt) + "\n", encoding="utf-8")
        write_pred(ev / f"{tag}_pred", records)
        code, out = run_cli("source.service.eval_pages", "--config", cfg_path, "--pred", ev / f"{tag}_pred", "--gt", gt_path, "--name", tag)
        tsv = [l.split("\t") for l in (work / "reports" / "eval_pages" / tag / "pages.tsv").read_text(encoding="utf-8").splitlines()]
        head, body = tsv[0], tsv[1:]
        col = {n: i for i, n in enumerate(head)}
        ok_edits = sum(int(r[col["char_edits"]]) for r in body if r[col["status"]] == "ok")
        statuses = [r[col["status"]] for r in body]
        chk.check(code == 0 and ok_edits == injected, f"{tag}: measured edits equal the {injected} injected substitutions", f"measured {ok_edits}")
        chk.check(statuses.count("missing") == 1 and statuses.count("error") == 1 and "evaluated: %d" % (kept + 2) in out
                  and "skipped, transcript under 20 characters: 1" in out,
                  f"{tag}: the short page is skipped; the missing and the failed page are counted")
        chk.check("danda-squashed" in out and "raw" in out, f"{tag}: the summary shows the raw and the danda-squashed score")
    code, out = run_cli("source.service.eval_pages", "--config", cfg_path, "--pred", ev / "clean_pred", "--gt", ev / "clean_gt.jsonl", "--name", "clean")
    chk.check(code != 0 and "refusing to touch" in out, "an existing result folder is refused")
    code, out = run_cli("source.service.eval_pages", "--config", cfg_path, "--pred", ev / "clean_pred", "--gt", ev / "clean_gt.jsonl",
                        "--name", "clean_skip", "--missing", "skip")
    chk.check("missing prediction 0, failed image 0" in out, "--missing skip leaves out pages without a prediction")

    # raw versus danda-squashed: the ground truth writes ' ।', the reading writes '।'
    gt2 = [{"image": f"d{i}.png", "text": "বাংলাদেশ একটি সুন্দর দেশ ।\nআমরা সবাই এখানে থাকি।", "row": i} for i in range(5)]
    recs = [make_record(f"d{i}.png", 900, 600, [make_item(box(80, 40, 120, 30), "বাংলাদেশ", 0.9), make_item(box(220, 40, 80, 30), "একটি", 0.9),
                                               make_item(box(330, 40, 100, 30), "সুন্দর", 0.9), make_item(box(430, 40, 60, 30), "দেশ", 0.9),
                                               make_item(box(470, 40, 12, 30), "।", 0.9),
                                               make_item(box(80, 100, 90, 30), "আমরা", 0.9), make_item(box(200, 100, 90, 30), "সবাই", 0.9),
                                               make_item(box(320, 100, 100, 30), "এখানে", 0.9), make_item(box(450, 100, 120, 30), "থাকি।", 0.9)],
                        "selftest") for i in range(5)]
    (ev / "sq_gt.jsonl").write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in gt2) + "\n", encoding="utf-8")
    write_pred(ev / "sq_pred", recs)
    run_cli("source.service.eval_pages", "--config", cfg_path, "--pred", ev / "sq_pred", "--gt", ev / "sq_gt.jsonl", "--name", "sq")
    tsv = [l.split("\t") for l in (work / "reports" / "eval_pages" / "sq" / "pages.tsv").read_text(encoding="utf-8").splitlines()]
    col = {n: i for i, n in enumerate(tsv[0])}
    raw_edits = sum(int(r[col["char_edits"]]) for r in tsv[1:])
    sq_edits = sum(int(r[col["sq_char_edits"]]) for r in tsv[1:])
    chk.check(raw_edits == 5 and sq_edits == 0, "a space before the danda costs 1 edit per page in the raw score and 0 when squashed",
              f"raw {raw_edits}, squashed {sq_edits}")


def test_score_variants(chk, work, cfg_path):
    print("score variants: hyphen-rejoined, empty lines")
    chk.check(ep.rejoin_hyphens("বিজ্ঞা-\nন") == "বিজ্ঞান" and ep.rejoin_hyphens("বিজ্ঞা- \n\n  ন") == "বিজ্ঞান",
              "a line-end hyphen between Bengali letters is rejoined, also across trailing spaces and empty lines")
    keep = ["কণ্ঠ—\nআমার", "দিন-\n(১) মানবতা", "দিন-\n'আমার", "Hello-\nworld", "শেষ-", "ক -\nখ"]
    chk.check(all(ep.rejoin_hyphens(t) == t for t in keep),
              "an em dash, a hyphen before a digit/quote/bracket, a Latin hyphen, a final hyphen and a hyphen after a space are left alone")
    gt = [{"image": f"h{i}.png", "text": "বিজ্ঞা-\nনের একটি\n\nসুন্দর পাঠ", "row": i} for i in range(4)]
    recs = [make_record(f"h{i}.png", 900, 600, [make_item(box(80, 40, 140, 30), "বিজ্ঞানের", 0.9), make_item(box(240, 40, 80, 30), "একটি", 0.9),
                                               make_item(box(80, 100, 100, 30), "সুন্দর", 0.9), make_item(box(200, 100, 80, 30), "পাঠ", 0.9)],
                        "selftest") for i in range(4)]
    ev = work / "hy"
    ev.mkdir()
    (ev / "gt.jsonl").write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in gt) + "\n", encoding="utf-8")
    write_pred(ev / "pred", recs)
    code, out = run_cli("source.service.eval_pages", "--config", cfg_path, "--pred", ev / "pred", "--gt", ev / "gt.jsonl", "--name", "hy")
    tsv = [l.split("\t") for l in (work / "reports" / "eval_pages" / "hy" / "pages.tsv").read_text(encoding="utf-8").splitlines()]
    col = {n: i for i, n in enumerate(tsv[0])}
    total = lambda name: sum(int(r[col[name]]) for r in tsv[1:])
    chk.check(code == 0 and total("char_edits") == 8 and total("hy_char_edits") == 0 and total("all_char_edits") == 0 and total("sq_char_edits") == 8,
              "the reading lost the hyphen break: raw 2 edits per page, hyphen-rejoined 0; the empty line in the ground truth costs nothing",
              f"raw {total('char_edits')}, squashed {total('sq_char_edits')}, rejoined {total('hy_char_edits')}, both {total('all_char_edits')}")
    chk.check("hyphen-rejoined" in out and "danda-squashed + hyphen-rejoined" in out, "the summary prints all four variants")
    # the same text with the empty line removed must score identically (empty lines are ignored in every variant)
    gt_b = [dict(g, text=g["text"].replace("\n\n", "\n")) for g in gt]
    (ev / "gt_b.jsonl").write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in gt_b) + "\n", encoding="utf-8")
    run_cli("source.service.eval_pages", "--config", cfg_path, "--pred", ev / "pred", "--gt", ev / "gt_b.jsonl", "--name", "hy_b")
    tsv_b = [l.split("\t") for l in (work / "reports" / "eval_pages" / "hy_b" / "pages.tsv").read_text(encoding="utf-8").splitlines()]
    chk.check([r[col["char_edits"]] for r in tsv_b[1:]] == [r[col["char_edits"]] for r in tsv[1:]],
              "removing the empty line from the ground truth changes no score")


def test_audit(chk, work, cfg_path):
    print("audit")
    rows = ["বাংলাদেশ একটি সুন্দর দেশ ।\nসে বলল, “আমি যাব।” তারপর",
            "মূল্য ১২৩ টাকা এবং 45 ডলার ।",
            "এই লাইনে য় এবং য় আছে‌ ও​ শূন্য স্থান ﻿শেষ ا é",
            "ছোট", "",
            "Hello-\nworld এবং\n\nপরের অনুচ্ছেদ আরও কিছু লেখা এখানে"]
    gt = work / "audit_gt.jsonl"
    gt.write_text("\n".join(json.dumps({"image": f"p{i}.png", "text": t, "row": i}, ensure_ascii=False) for i, t in enumerate(rows)) + "\n",
                  encoding="utf-8")
    code, out = run_cli("source.service.eval_pages", "--config", cfg_path, "--audit", "--gt", gt)
    expect = ["transcripts under 20 characters (skipped by evaluation): 2 (33.3%); of these empty: 1",
              "pages that are not NFC-stable: 1", "ZWJ 0, ZWNJ 1, ZWSP 1, BOM 1, NBSP 1",
              "precomposed nukta letters {'0x9dc': 0, '0x9dd': 0, '0x9df': 1}", "'U+09AF+09BC': 1",
              "danda ।: preceded by a space 2, glued to the previous character 1",
              "comma/semicolon/colon/!/?: preceded by a space 0, glued to the previous character 1",
              "Bengali digits 3, ASCII digits 2", "pages with an empty line inside: 1 (never scored",
              "line-end '-': 1 occurrences, of which 0 match the hyphen-rejoin rule",
              "not in the dictionary: 2 distinct"]
    for e in expect:
        chk.check(code == 0 and e in out, f"audit counts: {e[:70]}")


def test_splits_and_boundaries(chk, work, cfg_path):
    print("splits and boundaries")
    # 90 rows, three excerpts of 30 consecutive pages, the first with one missing page; headers carry book titles
    rows, row = [], 0
    spec = [("A", 1, 30, 14, "Physics"), ("B", 100, 129, None, "Chemistry"), ("C", 5, 34, None, "Physics")]
    for tag, p0, p1, skip_after, title in spec:
        page = p0
        for k in range(p1 - p0 + 1):
            if skip_after is not None and k == skip_after:
                page += 1  # one page missing: a forward skip, same excerpt
            body = f"{tag}{k} " + "লেখা " * 40
            head = f"{page}\t\t\t\t{title if k % 2 == 0 else 'অধ্যায় ' + str(k // 6)}\n"
            rows.append({"image": f"r{row}.png", "text": head + body, "row": row})
            row += 1
            page += 1
    gt = work / "b_gt.jsonl"
    gt.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    code, out = run_cli("source.service.eval_pages", "--config", cfg_path, "--find-boundaries", "--gt", gt, "--out", work / "b_starts.txt")
    starts = [int(x) for x in (work / "b_starts.txt").read_text().split()]
    chk.check(code == 0 and starts == [0, 30, 60], "boundaries land exactly on the excerpt starts (the one-page skip is not a boundary)", str(starts))
    chk.check("only 1 page(s) missing: probably the same excerpt" in out and "row   14 |" in out,
              "the one-page skip is reported with its evidence")
    # the skip rule on its own: no running headers, so only the page numbers can say it is the same excerpt
    plain = []
    for k in range(40):
        page = 1 + k + (1 if k >= 20 else 0)  # page 22 follows page 20: one page missing
        plain.append({"image": f"q{k}.png", "text": "লেখা " * 40 + f"\n{page}", "row": k})
    gt_plain = work / "plain_gt.jsonl"
    gt_plain.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in plain) + "\n", encoding="utf-8")
    code2, out2 = run_cli("source.service.eval_pages", "--config", cfg_path, "--find-boundaries", "--gt", gt_plain)
    chk.check("[same book? small forward page skip]" in out2, "without titles, a forward skip of one page is still the same excerpt")
    plain2 = [dict(r, text="লেখা " * 40 + f"\n{(r['row'] if r['row'] < 20 else r['row'] + 50) + 1}") for r in plain]
    gt_plain2 = work / "plain2_gt.jsonl"
    gt_plain2.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in plain2) + "\n", encoding="utf-8")
    code3, out3 = run_cli("source.service.eval_pages", "--config", cfg_path, "--find-boundaries", "--gt", gt_plain2)
    chk.check("[same book?" not in out3 and "row   20 |" in out3, "a forward jump of 50 pages is a new excerpt, not a skip")

    # whole-book holdout: both Physics excerpts must move together
    code, out = run_cli("source.service.eval_pages", "--config", cfg_path, "--propose-split", "--holdout-books", "--gt", gt,
                        "--boundaries", work / "b_starts.txt", "--dev-books", "1", "--test-books", "1", "--min-rows", "10",
                        "--max-rows", "100", "--out", work / "b_split.json")
    split = json.loads((work / "b_split.json").read_text(encoding="utf-8"))
    by_title = {}
    for b in split["books"]:
        by_title.setdefault(b["title"], set()).add(b["split"])
    chk.check(code == 0 and len(split["rows"]) == 90, "every row is assigned to exactly one split")
    chk.check(len(split["books"]) == 2 and all(len(v) == 1 for v in by_title.values()), "excerpts with the same running-header title are one book",
              str({k: sorted(v) for k, v in by_title.items()}))
    import hashlib
    test_rows = sorted(int(r) for r, s in split["rows"].items() if s == "test")
    chk.check(hashlib.sha256(",".join(map(str, test_rows)).encode()).hexdigest() == split["locked_test_sha256"],
              "the locked-test hash matches the stored test rows")
    before = (work / "b_split.json").read_bytes()
    code, out = run_cli("source.service.eval_pages", "--config", cfg_path, "--propose-split", "--holdout-books", "--gt", gt,
                        "--boundaries", work / "b_starts.txt", "--out", work / "b_split.json")  # default 2+2 books: would fail later
    chk.check(code != 0 and "refusing to overwrite" in out and (work / "b_split.json").read_bytes() == before,
              "an existing split file is refused immediately and left untouched")
    code, out = run_cli("source.service.eval_pages", "--config", cfg_path, "--find-boundaries", "--gt", gt, "--out", work / "b_starts.txt")
    chk.check(code != 0 and "refusing to overwrite" in out, "an existing boundary file is refused")

    # scoring one split of a stored split file
    with contextlib.redirect_stdout(io.StringIO()):
        kept = ep.select_split(ep.read_gt(gt), work / "b_split.json", "test")
    chk.check([g["row"] for g in kept] == test_rows, "--only test keeps exactly the locked-test rows")
    tampered = json.loads((work / "b_split.json").read_text(encoding="utf-8"))
    first_dev = next(r for r, sp in tampered["rows"].items() if sp == "dev")
    tampered["rows"][first_dev] = "test"
    (work / "b_tampered.json").write_text(json.dumps(tampered), encoding="utf-8")
    try:
        ep.select_split(ep.read_gt(gt), work / "b_tampered.json", "dev")
        refused = False
    except SystemExit as e:
        refused = "locked_test_sha256" in str(e)
    chk.check(refused, "a split file whose test rows were edited by hand is refused")
    code, out = run_cli("source.service.eval_pages", "--config", cfg_path, "--pred", work, "--gt", gt, "--only", "dev")
    chk.check(code != 0 and "go together" in out, "--only without --split-file is an error")

    # plain contiguous ranges with a purge gap
    code, out = run_cli("source.service.eval_pages", "--config", cfg_path, "--propose-split", "--gt", gt, "--ratios", "60:20:20", "--purge", "3")
    m = re.search(r"totals: train=(\d+), val=(\d+), test=(\d+), purged=(\d+)", out)
    chk.check(code == 0 and m and sum(map(int, m.groups())) == 90 and int(m.group(4)) == 12,
              "contiguous ranges with a purge gap account for every row", m.group(0) if m else out[-150:])


def test_export(chk, work):
    print("export_hf_pages")
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    def png(c):
        b = io.BytesIO()
        Image.new("RGB", (30, 20), c).save(b, "PNG")
        return b.getvalue()

    def jpg(c):
        b = io.BytesIO()
        Image.new("RGB", (30, 20), c).save(b, "JPEG")
        return b.getvalue()
    ex = work / "export"
    ex.mkdir()
    good = [(png("red"), "প্রথম পাতা"), (jpg("blue"), "দ্বিতীয় পাতা"), (png("green"), "")]
    pq.write_table(pa.table({"image": pa.array([{"bytes": b, "path": None} for b, _ in good]), "text": [t for _, t in good]}), ex / "tiny.parquet")
    pq.write_table(pa.table({"image": pa.array([{"bytes": b"not an image", "path": None}]), "text": ["x"]}), ex / "bad.parquet")
    pq.write_table(pa.table({"a": [1]}), ex / "nocols.parquet")
    code, out = run_cli("source.service.export_hf_pages", "--parquet", ex / "tiny.parquet", "--out", ex / "out")
    gt = [json.loads(l) for l in (ex / "out" / "gt.jsonl").read_text(encoding="utf-8").splitlines()]
    chk.check(code == 0 and [g["text"] for g in gt] == [t for _, t in good] and (ex / "out" / "images" / "00001.jpg").is_file(),
              "rows, texts and original image bytes are exported", out.strip().splitlines()[-1][-60:])
    chk.check((ex / "out" / "images" / "00000.png").read_bytes() == good[0][0], "image bytes are written unchanged (no re-encoding)")
    code, out = run_cli("source.service.export_hf_pages", "--parquet", ex / "tiny.parquet", "--out", ex / "out")
    chk.check(code != 0 and "refusing to touch" in out, "an existing export folder is refused")
    code, out = run_cli("source.service.export_hf_pages", "--parquet", ex / "bad.parquet", "--out", ex / "out_bad")
    chk.check(code != 0 and not (ex / "out_bad").exists() and (ex / "out_bad.partial").exists(),
              "a failed export leaves only a .partial folder, never a folder that looks complete")
    code, out = run_cli("source.service.export_hf_pages", "--parquet", ex / "bad.parquet", "--out", ex / "out_bad")
    chk.check(code != 0 and "exists from an earlier failed run" in out, "a leftover .partial folder blocks a rerun and is named")
    code, out = run_cli("source.service.export_hf_pages", "--parquet", ex / "nocols.parquet", "--out", ex / "out_nc")
    chk.check(code != 0 and "need 'image' and 'text'" in out, "a parquet without image/text columns is refused")


def test_manifest_check(chk, work, master):
    print("check_data: manifest.json of a synthetic run")
    import copy
    import hashlib
    import yaml
    from PIL import Image

    run = work / "data" / "synthetic" / "m1"
    (run / "rec" / "images").mkdir(parents=True)
    for name, offset, texts in (("rec_train.txt", 0, ["বাংলা", "ঢাকা", "abc 12"]), ("rec_val.txt", 3, ["দেশ", "নদী", "xyz 7"])):
        lines = []
        for i, text in enumerate(texts, start=offset):
            Image.new("L", (96, 32), 255).save(run / "rec" / "images" / f"{i}.png")
            lines.append(f"synthetic/m1/rec/images/{i}.png\t{text}")
        (run / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    m2 = copy.deepcopy(master)
    m2["rec"]["train_labels"] = [str(run / "rec_train.txt")]
    m2["rec"]["val_labels"] = [str(run / "rec_val.txt")]
    cfg = work / "cfg_manifest.yml"
    cfg.write_text(yaml.safe_dump(m2, allow_unicode=True, sort_keys=False), encoding="utf-8")
    base = {"schema": 1, "generator_version": "test", "run": "m1", "normalization": "nfc", "unit": "line", "punct": "attach", "seed": 1,
            "rec_geometry": {k: m2["rec"][k] for k in ("image_height", "image_width", "max_text_length")},
            "charset_size": 12, "dictionary_sha256": None,
            "label_files_sha256": {n: sha(run / n) for n in ("rec_train.txt", "rec_val.txt")}}

    def write_manifest(**changes):
        (run / "manifest.json").write_text(json.dumps({**base, **changes}), encoding="utf-8")

    def run_check(*extra):
        return run_cli("source.service.check_data", "--config", cfg, "--stage", "rec", "--report-dir", work / "rep_manifest", *extra)

    write_manifest()
    code, out = run_check("--build-dict")
    chk.check(code == 0 and "manifests of synthetic runs" in out and "generator test" in out, "a consistent manifest is accepted and reported", out[-300:] if code else "")
    dic = work / "data" / "rec_dict.txt"
    write_manifest(dictionary_sha256=sha(dic))
    code, out = run_check()
    chk.check(code == 0 and "dictionary hash matches" in out, "a recorded dictionary hash that matches the trainer's dictionary passes")
    write_manifest(dictionary_sha256="0" * 64)
    code, out = run_check()
    chk.check(code != 0 and "dictionary hash mismatch" in out, "a different dictionary hash fails the check")
    write_manifest(normalization="precomposed")
    code, out = run_check()
    chk.check(code != 0 and "normalization form mismatch" in out, "a different normalization form fails the check")
    write_manifest()
    with open(run / "rec_val.txt", "a", encoding="utf-8", newline="\n") as f:
        f.write("synthetic/m1/rec/images/0.png\tx\n")
    code, out = run_check()
    chk.check(code != 0 and "changed after generation" in out, "a label file edited after generation fails the check")
    (run / "manifest.json").unlink()
    code, out = run_check()
    chk.check("no manifest.json next to any label file" in out, "without a manifest the check says so and does not fail because of it")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", action="store_true", help="keep the work folder under reports/selftest/")
    args = ap.parse_args()
    work = make_workdir("eval")
    chk = Checker()
    try:
        master, cfg_path = make_master(work)
        test_metrics(chk)
        test_tokens_and_join(chk)
        test_reading_order(chk)
        test_reading_order_accuracy(chk, work, master)
        test_eval_pages(chk, work, master, cfg_path)
        test_score_variants(chk, work, cfg_path)
        test_audit(chk, work, cfg_path)
        test_splits_and_boundaries(chk, work, cfg_path)
        test_export(chk, work)
        test_manifest_check(chk, work, master)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        chk.check(False, "the self-test crashed")
    finally:
        if args.keep:
            print(f"kept {work}")
        else:
            remove_workdir(work)
    print(f"\n{chk.total - len(chk.failures)} of {chk.total} checks passed" + (f"; FAILED: {chk.failures}" if chk.failures else ""))
    sys.exit(1 if chk.failures else 0)


if __name__ == "__main__":
    main()
