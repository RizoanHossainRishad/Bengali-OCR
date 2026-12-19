"""Self-test of the synthetic data generator (gen_synthetic.py, synth_text.py, synth_render.py).

Builds stand-in fonts and a tiny corpus under reports/selftest/<name>/ (removed afterwards unless --keep), runs the
generator and checks the OUTPUT with code that does not reuse the generator's own checks:

  font policy       legacy ANSI and Latin-only fonts are rejected, corrupt files too, duplicates kept once
  line mode         labels clean (no tofu, NFC, CTC-alignable), boxes in bounds, same output with 1 and 2 workers
  word mode         both punctuation policies: every ink pixel inside some polygon, no empty polygon, label shapes
  safety            an existing run folder or label file is never overwritten, and nothing is half-written
  corpus filters    wiki headings and lines with foreign-script characters are dropped
  defaults          cfg_synth.yml uses unit "line" and punct "attach"
  tokens            tokenize + join_tokens round trip
  manifest/export   manifest.json content, label_prefix, export_to_trainer.py copy, checksums, refusals

The stand-in fonts draw boxes, so this does NOT test how real Bengali glyphs or conjuncts look. --real-fonts also runs the
polygon test with the fonts named in cfg_synth.yml (text kinds numeric + graphemes only, since no corpus is needed).

    python -m source.core.selftest_synth [--real-fonts] [--keep]
"""
import argparse
import collections
import contextlib
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import traceback
import unicodedata
from pathlib import Path

import yaml
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter

from source.constants.ocr_constants import DEFAULT_PUNCT, DET_MIN_TEXT_SIZE, GENERATOR_VERSION, MANIFEST_SCHEMA
import argparse as _ap
from source.core import check as check_mod
from source.core import gen_synthetic as gs
from source.utils.common import ROOT, load_master
from source.utils.fake_fonts import build_test_fonts, make_master, make_workdir, remove_workdir, write_test_corpus
from source.utils.synth_render import FontBank
from source.utils.synth_text import Corpus, join_tokens, split_punct, tokenize
from source.utils.text.unicode_text import fits_ctc


class Checker:
    def __init__(self):
        self.failures, self.total = [], 0

    def check(self, cond, name, detail=""):
        self.total += 1
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        if not cond:
            self.failures.append(name)


def _generate(master, cfg_changes, stages, run, workers):
    cfg = yaml.safe_load(yaml.safe_dump(master["synth"]))
    for key, value in cfg_changes.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    with contextlib.redirect_stdout(io.StringIO()):  # the generator prints a long report; the test prints its own lines
        ctx = gs.prepare(master, cfg, stages)
        assert not ctx["errors"], ctx["errors"]
        out = gs.run_generation(ctx, workers, run)
    return ctx, out


def digest(folder):
    """Hash of every file in a run folder (the report and the manifest, which holds a timestamp, are skipped; the run name inside paths is neutralised)."""
    folder = Path(folder)
    h = hashlib.sha256()
    for f in sorted(p for p in folder.rglob("*") if p.is_file() and p.name not in ("generation_report.txt", "manifest.json")):
        h.update(f.relative_to(folder).as_posix().replace(folder.name, "RUN").encode())
        h.update(f.read_bytes().replace(folder.name.encode(), b"RUN"))
    return h.hexdigest()[:16]


def verify_run(chk, label, data_dir, run_dir, fonts_dir, nukta, unit, chars_max):
    """Independent checks of one generated run (labels, images, polygons)."""
    cmaps = {p.stem: set(TTFont(p).getBestCmap()) for p in Path(fonts_dir).glob("*.ttf") if p.stem != "Corrupt"}
    bn_fonts = {n for n, c in cmaps.items() if all(cp in c for cp in range(0x995, 0x9BA) if unicodedata.name(chr(cp), None))}
    meta = {}
    for ln in (run_dir / "meta_rec.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        path, kind, fonts, size, w, h = ln.split("\t")
        meta[path] = (fonts.split("+"), int(w), int(h))
    problems = collections.Counter()
    n_rec = 0
    for split in ("train", "val"):
        for ln in (run_dir / f"rec_{split}.txt").read_text(encoding="utf-8").splitlines():
            n_rec += 1
            if ln.count("\t") != 1:
                problems["tab count"] += 1
                continue
            path, text = ln.split("\t")
            fonts, w, h = meta[path]
            with Image.open(data_dir / path) as im:
                problems["image size differs from meta"] += im.size != (w, h)
            problems["empty or untrimmed label"] += (not text) or text != text.strip() or "  " in text
            problems["forbidden character"] += any(c in text for c in "\t\r\n​﻿")
            problems["label longer than chars_max"] += len(text) > chars_max
            problems["CTC cannot align"] += not fits_ctc(text)
            nfc = unicodedata.normalize("NFC", text)
            if nukta == "nfc":
                problems["not NFC"] += nfc != text
            else:
                problems["decomposed nukta in precomposed mode"] += any(
                    d in text for d in ("ড়", "ঢ়", "য়"))
            for c in text:
                if c not in "‌‍" and not any(ord(c) in cmaps[f] for f in fonts):
                    problems["TOFU RISK: character missing from every font used"] += 1
            if any(0x980 <= ord(c) <= 0x9FF for c in text) and not any(f in bn_fonts for f in fonts):
                problems["Bengali text without a Bengali font"] += 1
            if unit == "word":
                problems["space inside a word crop"] += " " in text
    chk.check(n_rec > 0 and not any(problems.values()), f"{label}: {n_rec} rec labels pass the independent checks",
              ", ".join(f"{k}={v}" for k, v in problems.items() if v))
    bad = collections.Counter()
    n_det = n_box = 0
    for split in ("train", "val"):
        for ln in (run_dir / f"det_{split}.txt").read_text(encoding="utf-8").splitlines():
            n_det += 1
            path, js = ln.split("\t")
            anns = json.loads(js)
            with Image.open(data_dir / path) as im:
                W, H = im.size
            bad["page without boxes"] += not anns
            for a in anns:
                n_box += 1
                pts = a["points"]
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                bad["bad points"] += not (len(pts) == 4 and all(isinstance(v, int) for p in pts for v in p))
                bad["box outside the page"] += not all(0 <= x <= W and 0 <= y <= H for x, y in pts)
                tiny = min(max(xs) - min(xs), max(ys) - min(ys)) < DET_MIN_TEXT_SIZE
                if a["transcription"] == "###":
                    bad["'###' on a box that is not tiny"] += not tiny
                else:
                    bad["tiny box without '###'"] += tiny
                    bad["empty transcription"] += not a["transcription"].strip()
    chk.check(n_det > 0 and not any(bad.values()), f"{label}: {n_det} det pages / {n_box} boxes pass the independent checks",
              ", ".join(f"{k}={v}" for k, v in bad.items() if v))


def ink_test(chk, label, ctx, pages, unit, policy):
    """Every ink pixel lies inside some polygon, and every polygon holds ink (so matra and subscripts are inside)."""
    cfg = ctx["cfg"]
    cfg.update(unit=unit, punct=policy)
    cfg["det"]["noise_level"] = cfg["rec"]["noise_level"] = "off"
    cfg["word"] = {"punct_only_share": 0.05}
    gs._init_worker(*gs._init_args(ctx, ctx["data_dir"] / "synthetic" / "_selftest_unused"))
    ink_total = ink_out = empty = polys = 0
    for i in range(pages):
        r = gs.make_det(("train", i), keep_image=True)
        if not r["ok"]:
            continue
        W, H = r["w"], r["h"]
        ink = r["page_mask"].point(lambda v: 255 if v > 127 else 0)
        union = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(union)
        ink_px = list(ink.getdata())
        for a in r["anns"]:
            pts = [tuple(p) for p in a["points"]]
            d.polygon(pts, fill=255)
            one = Image.new("L", (W, H), 0)
            ImageDraw.Draw(one).polygon(pts, fill=255)
            polys += 1
            empty += not any(x and y for x, y in zip(ink_px, one.getdata()))
        union_px = list(union.filter(ImageFilter.MaxFilter(5)).getdata())  # 2 px slack for rounded rotated corners
        ink_total += sum(1 for x in ink_px if x)
        ink_out += sum(1 for x, y in zip(ink_px, union_px) if x and not y)
    chk.check(polys > 0 and ink_out <= 0.001 * ink_total and empty == 0,
              f"{label}: ink inside polygons ({polys} polygons, {ink_total} ink pixels, {ink_out} outside, {empty} empty)")
    kinds, shape_problems = collections.Counter(), 0
    for i in range(200):
        r = gs.make_rec(("train", i), keep_image=True)
        if not r["ok"]:
            continue
        kinds[r["kind"]] += 1
        lead, core, trail = split_punct(r["text"])
        if " " in r["text"]:
            shape_problems += 1
        if policy == "split" and r["kind"] != "punct" and (lead or trail):
            shape_problems += 1  # punctuation attached although the policy splits it off
        if r["kind"] == "punct" and core:
            shape_problems += 1
    chk.check(shape_problems == 0, f"{label}: word-crop labels follow the {policy} policy", f"kinds={dict(kinds)}")
    if policy == "split":
        chk.check(kinds["punct"] > 0, f"{label}: punctuation-only crops are produced when punct_only_share > 0")


def test_font_policy(chk, work, master):
    print("font policy")
    bank = FontBank.from_cfg(master["synth"])
    names = {f.name for f in bank.fonts}
    rejected = {p.name: why for p, why in bank.rejected}
    chk.check({"FakeBnShapedA", "FakeBnShapedB", "FakeBnOnlyNoLatin"} <= names, "Bengali fonts with shaping tables are usable")
    chk.check("FakeLegacyAnsi" not in names and "FakeLatinOnly" not in names,
              "legacy ANSI and Latin-only fonts are rejected (their ASCII glyphs cannot be trusted)")
    chk.check("Corrupt.ttf" in rejected, "a corrupt font file is rejected")
    nosh = next(f for f in bank.fonts if f.name == "FakeBnNoShaping")
    chk.check(not nosh.bn_ok and nosh.has_latin, "a Bengali font without a shaping table is used for Latin only")
    chk.check(len({f.family for f in bank.fonts}) == len(bank.fonts), "every font here is its own family")
    data = work / "data"
    (data / "latin").mkdir()
    (data / "latin" / "OnlyLatin.ttf").write_bytes((data / "fonts" / "FakeLatinOnly.ttf").read_bytes())
    cfg = yaml.safe_load(yaml.safe_dump(master["synth"]))
    cfg["latin_fonts_dir"] = str(data / "latin")
    b2 = FontBank.from_cfg(cfg)
    chk.check("OnlyLatin" in {f.name for f in b2.fonts} and {f.name: f for f in b2.fonts}["OnlyLatin"].has_latin,
              "a font in latin_fonts_dir is trusted for Latin")
    (data / "fonts" / "FakeBnShapedA_copy.ttf").write_bytes((data / "fonts" / "FakeBnShapedA.ttf").read_bytes())
    b3 = FontBank.from_cfg(master["synth"])
    chk.check(any("byte-identical" in why for p, why in b3.rejected if p.name == "FakeBnShapedA_copy.ttf"),
              "a byte-identical copy of a font is kept only once")
    (data / "fonts" / "FakeBnShapedA_copy.ttf").unlink()


def test_corpus_filters(chk, work, master):
    print("corpus filters")
    c = Corpus(work / "data" / "corpus", 30, "nfc", 1000000, True)
    all_lines = [ln for pool in c.pools.values() for kinds in pool.values() for ln in kinds]
    chk.check(c.dropped["heading"] == 5, "wiki '== heading ==' lines are dropped", f"dropped {c.dropped['heading']} of 5")
    chk.check(c.dropped["foreign_chars"] == 5 and not any("ا" in ln for ln in all_lines),
              "lines with foreign-script characters are dropped", f"dropped {c.dropped['foreign_chars']} of 5")
    c2 = Corpus(work / "data" / "corpus", 30, "nfc", 1000000, False)
    chk.check(c2.dropped["foreign_chars"] == 0, "the foreign-character filter can be switched off")


def test_defaults(chk):
    print("defaults")
    sy = load_master()["synth"]
    chk.check(sy["unit"] == "line", "default unit is line")
    chk.check(sy["punct"] == "attach" == DEFAULT_PUNCT, "default punctuation policy is attach and equals the shared constant",
              f"cfg_synth.yml says {sy['punct']!r}, DEFAULT_PUNCT is {DEFAULT_PUNCT!r}")


def test_tokens_and_join(chk):
    print("tokens and joining")
    lines = ["বাংলাদেশ একটি দেশ ।", "সে বলল, “আমি যাব।” তারপর (অ আ) গেল", "Tk. 175,356.05 পরিশোধ করুন।", "(কথা )"]
    expected = ["বাংলাদেশ একটি দেশ।", "সে বলল, “আমি যাব।” তারপর (অ আ) গেল", "Tk. 175,356.05 পরিশোধ করুন।", "(কথা)"]
    for policy in ("split", "attach"):
        got = [join_tokens(tokenize(l, policy)) for l in lines]
        chk.check(got == expected, f"{policy}: tokens re-join to the canonical text (danda tight to its word)")


def test_manifest_and_prefix(chk, work, master):
    print("manifest and label prefix")
    ctx, out = _generate(master, {"unit": "word", "punct": "attach", "label_prefix": "synthetic", "output_root": str(work / "data")}, ["rec", "det"], "manifest_run", 1)
    mp = out / "manifest.json"
    chk.check(mp.exists(), "every run writes manifest.json next to the label files")
    m = json.loads(mp.read_text(encoding="utf-8"))
    chk.check(m["normalization"] == "nfc" and m["unit"] == "word" and m["punct"] == "attach" and m["seed"] == master["synth"]["seed"],
              "manifest records normalization, unit, punctuation policy and seed")
    chk.check(m["generator_version"] == GENERATOR_VERSION and m["schema"] == MANIFEST_SCHEMA, "manifest records generator version and schema")
    chk.check(m["rec_geometry"] == master["rec"], "manifest records the trainer's recognition geometry")
    chars = set()
    for name in ("rec_train.txt", "rec_val.txt"):
        for line in (out / name).read_text(encoding="utf-8").splitlines():
            chars.update(line.split("\t", 1)[1])
    chk.check(m["charset_size"] == len(chars) and m["charset_sha256"] == hashlib.sha256("".join(sorted(chars)).encode("utf-8")).hexdigest(),
              "manifest charset hash matches the characters of the rec labels (recomputed independently)")
    sums_ok = all(hashlib.sha256((out / n).read_bytes()).hexdigest() == h for n, h in m["label_files_sha256"].items()) and m["label_files_sha256"]
    chk.check(bool(sums_ok), "manifest label checksums match the label files")
    first = (out / "rec_train.txt").read_text(encoding="utf-8").splitlines()[0].split("\t", 1)[0]
    chk.check(first.startswith("synthetic/manifest_run/rec/images/") and (work / "data" / first.split("/", 1)[1]).exists(),
              "label_prefix is put in front of every image path (the file exists without the prefix)", first)
    return out


def test_export(chk, work, run_dir):
    print("export_to_trainer")
    trainer = work / "trainer_data"
    trainer.mkdir()
    cmd = [sys.executable, "-W", "ignore", "-m", "source.core.export_to_trainer", "--run-dir", str(run_dir), "--trainer-data", str(trainer)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    dest = trainer / "synthetic" / run_dir.name
    chk.check(r.returncode == 0 and (dest / "manifest.json").exists(), "a run is copied to <trainer data>/<label_prefix>/<run>", (r.stdout + r.stderr)[-200:])
    src_files = sorted(p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*") if p.is_file())
    dst_files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file() and p.name != "export_checksums.sha256")
    chk.check(src_files == dst_files, "the copy holds exactly the files of the run", f"{len(src_files)} vs {len(dst_files)}")
    same = all(hashlib.sha256((run_dir / f).read_bytes()).digest() == hashlib.sha256((dest / f).read_bytes()).digest() for f in src_files)
    chk.check(same, "every copied file is byte-identical to its source")
    chk.check((dest / "export_checksums.sha256").exists(), "a checksum list of the copy is written next to it")
    r2 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    chk.check(r2.returncode != 0 and "already exists" in (r2.stdout + r2.stderr), "a second export of the same run is refused")
    broken = work / "broken_run"
    shutil.copytree(run_dir, broken)
    victim = broken / "rec_train.txt"
    victim.write_bytes(victim.read_bytes() + b"x")
    r3 = subprocess.run([sys.executable, "-W", "ignore", "-m", "source.core.export_to_trainer", "--run-dir", str(broken), "--trainer-data", str(trainer)],
                        cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    chk.check(r3.returncode != 0 and not (trainer / "synthetic" / "broken_run").exists(), "a run whose label files no longer match the manifest is refused and leaves nothing behind")


def test_line_mode(chk, work, master):
    print("line mode")
    data_dir, fonts = work / "data", work / "data" / "fonts"
    ctx, out1 = _generate(master, {"unit": "line"}, ["rec", "det"], "line_w2", 2)
    verify_run(chk, "line mode", data_dir, out1, fonts, "nfc", "line", master["synth"]["rec"]["chars_max"])
    _, out2 = _generate(master, {"unit": "line"}, ["rec", "det"], "line_w1", 1)
    chk.check(digest(out1) == digest(out2), "line mode: 1 worker and 2 workers give identical output",
              f"{digest(out1)} vs {digest(out2)}")
    _, out3 = _generate(master, {"unit": "line", "nukta_form": "precomposed"}, ["rec"], "line_pre", 2)
    text = (out3 / "rec_train.txt").read_text(encoding="utf-8")
    chk.check("য়" not in text, "precomposed mode: no decomposed য়", "")


def test_word_mode(chk, work, master):
    print("word mode")
    data_dir, fonts = work / "data", work / "data" / "fonts"
    for policy in ("split", "attach"):
        ctx, out = _generate(master, {"unit": "word", "punct": policy, "word": {"punct_only_share": 0.05}},
                             ["rec", "det"], f"word_{policy}_w2", 2)
        verify_run(chk, f"word/{policy}", data_dir, out, fonts, "nfc", "word", master["synth"]["rec"]["chars_max"])
        _, out1 = _generate(master, {"unit": "word", "punct": policy, "word": {"punct_only_share": 0.05}},
                            ["rec", "det"], f"word_{policy}_w1", 1)
        chk.check(digest(out) == digest(out1), f"word/{policy}: 1 worker and 2 workers give identical output")
        layout = [json.loads(l) for l in (out / "det_layout.jsonl").read_text(encoding="utf-8").splitlines()]
        ok = all({b["line"] for b in pg["boxes"]} <= {l["id"] for l in pg["lines"]} for pg in layout)
        chk.check(len(layout) > 0 and ok, f"word/{policy}: det_layout.jsonl links every box to a line")
        if policy == "split":
            report = (out / "generation_report.txt").read_text(encoding="utf-8")
            chk.check("PUNCTUATION POLICY" in report and "measured here (det)" in report,
                      "word/split: the report contains the punctuation trade-off with measured numbers")
        ink_test(chk, f"word/{policy}", ctx, 20, "word", policy)


def test_safety(chk, work, master):
    print("safety")
    data_dir = work / "data"
    try:
        _generate(master, {"unit": "line"}, ["rec"], "line_w2", 1)
        refused = False
    except gs.GenerationError as e:
        refused = "already exists" in str(e)
    chk.check(refused, "an existing run folder is refused")
    (data_dir / "rec_train.txt").write_text("keep me\n", encoding="utf-8")
    try:
        _generate(master, {"unit": "line", "layout": "flat"}, ["rec"], "flat_refused", 1)
        refused = False
    except gs.GenerationError as e:
        refused = "refusing to overwrite existing label files" in str(e)
    chk.check(refused, "flat layout refuses when rec_train.txt already exists")
    chk.check(not (data_dir / "synthetic" / "flat_refused").exists(), "a refused run leaves no folder behind")
    chk.check((data_dir / "rec_train.txt").read_text(encoding="utf-8") == "keep me\n", "the existing label file is untouched")
    (data_dir / "rec_train.txt").unlink()


def test_stages_boxes_and_check(chk, work, master):
    print("stage switches, det.boxes on/off, check.py")
    cfg = {"synth": {"stages": {"rec": True, "det": False}}}
    chk.check(gs.resolve_stages(cfg["synth"]) == ["rec"], "synth.stages {rec: true, det: false} selects recognition only")
    chk.check(gs.resolve_stages({"stages": {"rec": False, "det": True}}) == ["det"], "synth.stages {rec: false, det: true} selects detection only")
    chk.check(gs.resolve_stages({"stages": {"rec": False, "det": False}}, "det") == ["det"], "the --stage flag overrides synth.stages")
    chk.check(gs.resolve_stages({}) == ["rec", "det"], "no synth.stages means both")
    bad = gs.validate_cfg({**yaml.safe_load(yaml.safe_dump(master["synth"])), "stages": {"rec": "yes"}})
    chk.check(any("synth.stages" in b for b in bad), "a non-boolean synth.stages is reported")

    # boxes on: full PaddleOCR format for both models in one run, and check.py accepts it
    changes = {"label_prefix": "synthetic", "output_root": str(work / "data")}
    _, on = _generate(master, dict(changes), ["rec", "det"], "boxes_on", 1)
    args = _ap.Namespace(config=None, run=str(on), sample=50, deep=False)
    with contextlib.redirect_stdout(io.StringIO()):
        code = check_mod.run_run(args)
    chk.check(code == 0, "check.py accepts a fresh run with rec + det (boxes on)")
    first = (on / "det_train.txt").read_text(encoding="utf-8").splitlines()[0].split("	", 1)[1]
    boxes = json.loads(first)
    chk.check(all(len(b["points"]) == 4 and isinstance(b["transcription"], str) and b["transcription"] for b in boxes),
              "every det box carries a transcript and 4 corner coordinates")
    chk.check((on / "det_layout.jsonl").exists() and json.loads((on / "manifest.json").read_text(encoding="utf-8"))["det_boxes"] is True,
              "boxes on: det_layout.jsonl is written and the manifest says det_boxes true")

    # check.py catches an edited label file and a broken box
    victim = on / "det_val.txt"
    victim.write_text(victim.read_text(encoding="utf-8").replace('"points"', '"pts"', 1), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        code = check_mod.run_run(args)
    chk.check(code == 1, "check.py fails when a label file was edited after generation")

    # boxes off: no coordinates anywhere, only a page transcript, and check.py still accepts the run
    _, off = _generate(master, {**changes, "det": {"boxes": False}}, ["det"], "boxes_off", 1)
    names = sorted(p.name for p in off.iterdir() if p.is_file())
    chk.check("det_train_pages.txt" in names and "det_train.txt" not in names and "det_layout.jsonl" not in names,
              "boxes off: det_*_pages.txt instead of det_*.txt, no det_layout.jsonl", str(names))
    row = (off / "det_train_pages.txt").read_text(encoding="utf-8").splitlines()[0].split("	", 1)[1]
    chk.check(isinstance(json.loads(row), str) and "points" not in row, "boxes off: the label is a plain page transcript, no coordinates")
    chk.check(json.loads((off / "manifest.json").read_text(encoding="utf-8"))["det_boxes"] is False, "the manifest records det_boxes false")
    with contextlib.redirect_stdout(io.StringIO()):
        code = check_mod.run_run(_ap.Namespace(config=None, run=str(off), sample=50, deep=False))
    chk.check(code == 0, "check.py accepts a boxes-off run")


def test_language_percent(chk, work, master):
    settings = {"rec": {"count": 10, "val_count": 0, "language_percent": {"bengali": 70, "english": 30}},
                "det": {"count": 5, "val_count": 0, "language_percent": {"bengali": 40, "english": 60}}}
    _, run = _generate(master, settings, ["rec", "det"], "language_percent", 1)
    crops = [line.split("\t", 1)[1] for line in (run / "rec_train.txt").read_text(encoding="utf-8").splitlines()]
    pages = [json.loads(line)["lines"] for line in (run / "det_layout.jsonl").read_text(encoding="utf-8").splitlines()]
    chk.check(collections.Counter(map(gs.line_kind, crops)) == {"bengali": 7, "english": 3},
              "recognition labels meet the 70/30 training quota")
    languages = [frozenset(gs.line_kind(line["text"]) for line in lines) for lines in pages]
    chk.check(languages.count({"bengali"}) == 2 and languages.count({"english"}) == 3 and len(pages) == 5,
              "detection quota counts entire monolingual pages")
    cfg = dict(master["synth"], rec=dict(master["synth"]["rec"], language_percent={"english": 80, "bengali": 30}))
    chk.check(any("language_percent" in e for e in gs.validate_cfg(cfg)), "invalid percentage total is rejected")


def test_real_fonts(chk, work):
    print("real fonts (from cfg_synth.yml; numeric + graphemes text only)")
    m = load_master()
    m["paths"]["data_dir"] = str(work / "data")
    m["synth"].update(output_root=str(work / "data" / "synthetic"), corpus_dir=str(work / "data" / "nocorpus"),
                      backgrounds_dir=None, text_mix={"numeric": 0.5, "graphemes": 0.5}, workers=1)
    cfg = yaml.safe_load(yaml.safe_dump(m["synth"]))
    with contextlib.redirect_stdout(io.StringIO()):
        ctx = gs.prepare(m, cfg, ["rec", "det"])
    if ctx["errors"]:
        chk.check(False, "real fonts usable", "; ".join(ctx["errors"])[:200])
        return
    for policy in ("split", "attach"):
        ink_test(chk, f"real fonts word/{policy}", ctx, 25, "word", policy)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-fonts", action="store_true", help="also run the polygon test with the fonts of cfg_synth.yml")
    ap.add_argument("--keep", action="store_true", help="keep the work folder under reports/selftest/")
    args = ap.parse_args()
    work = make_workdir("synth")
    chk = Checker()
    try:
        build_test_fonts(work / "data" / "fonts")
        write_test_corpus(work / "data" / "corpus")
        master, _ = make_master(work)
        for test in (test_defaults, test_tokens_and_join):
            test(chk)
        for test in (test_font_policy, test_corpus_filters, test_line_mode, test_word_mode, test_safety):
            test(chk, work, master)
        manifest_run = test_manifest_and_prefix(chk, work, master)
        test_export(chk, work, manifest_run)
        test_stages_boxes_and_check(chk, work, master)
        test_language_percent(chk, work, master)
        if args.real_fonts:
            test_real_fonts(chk, work)
    except Exception:  # noqa: BLE001 - report any crash as a failure with its traceback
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
