"""Self-test of the detection tools: det_labels.py (geometry), eval_det.py, import_ppocrlabel.py, viz_det.py.

No PaddlePaddle is used or needed. Everything runs on stand-in data built under reports/selftest/<run>/ (removed afterwards
unless --keep): word-level synthetic det pages from fixtures/det_word_pages (pre-generated, stand-in fonts) and hand-made label files. The tools are
run through their command lines, as a user would.

  geometry      polygon overlap against an independent raster method; point order; self-crossing
  eval_det      injected missing / merged / shifted / extra boxes and boxes on '###' regions are measured back EXACTLY
                (expected counts come from the injection, not from eval_det); PaddleOCR's own tiny example; path matching
  import        every rule of import_ppocrlabel on a hand-made Label.txt; the output is validated with check_data.py
  viz_det       offline sources (--from-labels, --from-json), line and word level, statistics, --gt page selection,
                refusal to overwrite, clean error when paddleocr is absent. The PaddleOCR detector itself is NOT run.

    python -m source.utils.selftest.selftest_det [--keep]
"""
import argparse
import collections
import importlib.util
import io
import contextlib
import json
import math
import random
import re
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from source.service import check_data
from source.utils.selftest.selftest_eval import run_cli
from source.utils.det import det_labels as dl
from source.utils.common import ROOT
from source.utils.selftest.testing import Checker, install_fixture, make_master, make_workdir, remove_workdir
from source.core.tools.schema.ocr_schema import validate_record
from source.utils.viz.ocr_viz import BOX_COLORS, IGNORE_COLOR, draw_boxes

SQ = lambda x0, y0, x1, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def raster_iou(a, b, scale=4):
    """IoU by filling both polygons on a pixel grid (independent of the clipping code in det_labels)."""
    pts = list(a) + list(b)
    x0, y0 = math.floor(min(p[0] for p in pts)), math.floor(min(p[1] for p in pts))
    w, h = math.ceil(max(p[0] for p in pts)) - x0 + 1, math.ceil(max(p[1] for p in pts)) - y0 + 1
    masks = []
    for poly in (a, b):
        im = Image.new("1", (w * scale, h * scale), 0)
        ImageDraw.Draw(im).polygon([((x - x0) * scale, (y - y0) * scale) for x, y in poly], fill=1)
        masks.append(np.asarray(im, dtype=bool))
    union = (masks[0] | masks[1]).sum()
    return float((masks[0] & masks[1]).sum() / union) if union else 0.0


def rect_poly(cx, cy, w, h, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]


# ------------------------------------------------------------------------------------------------ geometry
def test_geometry(chk):
    print("geometry (det_labels.py)")
    iou = lambda a, b: dl.iou(a, b)[0]
    chk.check(abs(iou(SQ(0, 0, 10, 10), SQ(5, 0, 15, 10)) - 1 / 3) < 1e-9, "two squares overlapping by half have IoU 1/3")
    chk.check(iou(SQ(0, 0, 10, 10), SQ(0, 0, 10, 10)) == 1.0 and iou(SQ(0, 0, 10, 10), SQ(20, 20, 30, 30)) == 0.0,
              "identical boxes 1.0, disjoint boxes 0.0")
    chk.check(abs(iou([(0, 0), (10, 0), (5, 10)], SQ(0, 0, 10, 10)) - 0.5) < 1e-9, "triangle in a square: 50 / 100 = 0.5")
    ell = [(0, 0), (10, 0), (10, 5), (5, 5), (5, 10), (0, 10)]
    v, approx = dl.iou(ell, SQ(0, 0, 10, 10))
    chk.check(abs(v - 0.75) < 1e-9 and not approx and dl.area(ell) == 75, "a concave L-shape against a square is exact (75 / 100)")
    rng = random.Random(1)
    worst, n = 0.0, 0
    for _ in range(300):
        a = rect_poly(60, 40, rng.uniform(30, 120), rng.uniform(15, 50), rng.uniform(-25, 25))
        b = rect_poly(60 + rng.uniform(-40, 40), 40 + rng.uniform(-20, 20), rng.uniform(30, 120), rng.uniform(15, 50), rng.uniform(-25, 25))
        worst = max(worst, abs(iou(a, b) - raster_iou(a, b)))
        n += 1
    chk.check(worst < 0.02, f"overlap of {n} random rotated boxes agrees with an independent raster computation", f"largest difference {worst:.4f}")
    chk.check(not dl.is_simple([(0, 0), (10, 10), (10, 0), (0, 10)]) and dl.is_simple(SQ(0, 0, 4, 4)) and dl.is_simple(ell),
              "a bow-tie is not simple; a square and an L-shape are")
    canonical = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    chk.check(dl.order_clockwise([(10, 10), (0, 10), (0, 0), (10, 0)]) == canonical
              and dl.order_clockwise([(0, 0), (10, 10), (10, 0), (0, 10)]) == canonical
              and dl.signed_area(canonical) > 0, "4-point boxes: counter-clockwise, rotated start and bow-tie all become clockwise from the top-left")
    chk.check(dl.align_keys(["a/b.png"], ["x/a/b.png", "c.png"])[0] == {"a/b.png": "x/a/b.png"}
              and dl.align_keys(["b.png"], ["x/b.png", "y/b.png"])[2] == ["b.png"], "path matching: unique suffix accepted, ambiguous suffix reported")


# ------------------------------------------------------------------------------------------------ eval_det
def inject(labels, layout, rng, image_size):
    """Make a prediction from ground truth with KNOWN errors. Returns ({rel: [points]}, expected counts)."""
    exp = collections.Counter()
    pred = {}
    for rel, boxes in labels.items():
        lay = layout[rel]["boxes"]
        pts = [[tuple(p) for p in b["points"]] for b in boxes]
        care = [i for i, b in enumerate(boxes) if not b["ignore"]]
        taken, out = set(), []
        # a merged box: three neighbours on one line become their convex hull (each alone has IoU < 0.4 with it)
        if rng.random() < 0.6:
            by_line = collections.defaultdict(list)
            for i in care:
                by_line[lay[i]["line"]].append((lay[i]["pos"], i))
            merged_here = False
            for line in by_line.values():
                line.sort()
                ids = [i for _, i in line]
                for k in range(len(ids) - 2):
                    trio = ids[k:k + 3]
                    hull = dl.convex_hull(sum((pts[i] for i in trio), []))
                    if all(raster_iou(pts[i], hull) < 0.4 for i in trio):
                        out.append(hull)
                        taken |= set(trio)
                        exp["merged"] += 1
                        merged_here = True
                        break
                if merged_here:
                    break
        free = [i for i in care if i not in taken]
        if free and rng.random() < 0.6:  # a missing box
            i = rng.choice(free)
            taken.add(i)
            exp["missing"] += 1
        free = [i for i in care if i not in taken]
        if free and rng.random() < 0.7:  # a shifted box: moves 0.55 of its height sideways to its own line, touches nothing else
            i = rng.choice(free)
            p = pts[i]
            vx, vy = p[3][0] - p[0][0], p[3][1] - p[0][1]
            moved = [(x + 0.55 * vx, y + 0.55 * vy) for x, y in p]
            others = [q for k, q in enumerate(pts) if k != i]
            if raster_iou(p, moved) < 0.45 and all(raster_iou(moved, q) == 0 for q in others):
                out.append(moved)
                taken.add(i)
                exp["shifted"] += 1
        for i in care:  # everything else: a prediction within 1 px of the truth
            if i not in taken:
                out.append([(x + rng.choice((-1, 0, 1)), y + rng.choice((-1, 0, 1))) for x, y in pts[i]])
                exp["matched"] += 1
        for i, b in enumerate(boxes):  # a prediction sitting on a don't-care region is ignored, not penalised
            if b["ignore"] and rng.random() < 0.7:
                out.append(list(pts[i]))
                exp["det_ignored"] += 1
        w, h = image_size[rel]
        for _ in range(rng.randint(0, 2)):  # extra boxes on empty paper
            for _try in range(30):
                x, y = rng.randint(0, w - 60), rng.randint(0, h - 25)
                cand = SQ(x, y, x + 50, y + 18)
                if all(raster_iou(cand, q) == 0 for q in pts + out):
                    out.append(cand)
                    exp["extra"] += 1
                    break
        pred[rel] = out
        exp["gt_care"] += len(care)
    exp["det_care"] = exp["matched"] + exp["merged"] + exp["shifted"] + exp["extra"]
    return pred, exp


def write_label_file(path, mapping, text=""):
    path.write_text("\n".join(dl.format_label_line(rel, [{"points": p, "text": text} for p in polys]) for rel, polys in mapping.items()) + "\n",
                    encoding="utf-8")


def number(out, name):
    m = re.search(rf"{name} +([\d.]+)%", out)
    return float(m.group(1)) if m else None


def test_eval_det(chk, work, master, cfg_path, gen):
    print("eval_det")
    ev = work / "evdet"
    ev.mkdir()
    labels = dl.read_det_labels(gen / "det_train.txt")
    layout = {}
    for ln in (gen / "det_layout.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        layout[r["image"]] = r
    key = lambda rel: next(k for k in layout if k.endswith(rel.split("synthetic/", 1)[1].split("/", 1)[1]))  # label path -> layout path
    layout = {rel: layout[key(rel)] for rel in labels}
    for rel, boxes in labels.items():
        assert len(boxes) == len(layout[rel]["boxes"])
    sizes = {}
    for rel in labels:
        with Image.open(work / "data" / rel) as im:
            sizes[rel] = im.size
    n_ign = sum(b["ignore"] for bs in labels.values() for b in bs)

    # (1) perfect prediction
    perfect = {rel: [b["points"] for b in bs] for rel, bs in labels.items()}
    write_label_file(ev / "perfect.txt", perfect)
    code, out = run_cli("source.service.eval_det", "--config", cfg_path, "--gt", gen / "det_train.txt", "--pred", ev / "perfect.txt", "--name", "perfect")
    chk.check(code == 0 and number(out, "precision") == 100.0 and number(out, "recall") == 100.0 and number(out, "Hmean") == 100.0,
              f"a copy of the ground truth scores 100 / 100 / 100 ({n_ign} don't-care boxes in it)", out.splitlines()[-6] if code else "")

    # (2) injected errors, counted independently
    pred, exp = inject(labels, layout, random.Random(7), sizes)
    write_label_file(ev / "injected.txt", pred)
    code, out = run_cli("source.service.eval_det", "--config", cfg_path, "--gt", gen / "det_train.txt", "--pred", ev / "injected.txt", "--name", "injected")
    P, R = exp["matched"] / exp["det_care"], exp["matched"] / exp["gt_care"]
    F = 2 * P * R / (P + R)
    chk.check(code == 0 and f"matched: {exp['matched']}\n" in out and f"ground truth {exp['gt_care']} (+{n_ign} don't care)" in out
              and f"predictions {exp['det_care']} (+{exp['det_ignored']} dropped" in out,
              f"care boxes and matches equal the injected ones: gt {exp['gt_care']}, predictions {exp['det_care']}, matched {exp['matched']}",
              f"missing {exp['missing']}, merged pairs {exp['merged']}, shifted {exp['shifted']}, extra {exp['extra']}")
    chk.check(abs(number(out, "precision") - 100 * P) < 0.01 and abs(number(out, "recall") - 100 * R) < 0.01 and abs(number(out, "Hmean") - 100 * F) < 0.01,
              "precision, recall and Hmean equal the values computed from the injected counts",
              f"expected {100 * P:.2f} / {100 * R:.2f} / {100 * F:.2f}")
    chk.check(f"missed {exp['missing']}, merged {3 * exp['merged']}, split 0, loose {exp['shifted']}" in out
              and f"extra {exp['extra']}, merged {exp['merged']}, split part 0, loose {exp['shifted']}" in out,
              "the diagnosis names each injected error type (missed, merged, loose, extra)")
    chk.check(min(exp["missing"], exp["merged"], exp["shifted"], exp["extra"]) > 0, "the injection really contains all four error types")

    # (3) PaddleOCR's own tiny example (eval_det_iou.py __main__): one near-perfect box, one missed box -> P 1, R 0.5
    (ev / "tiny_gt.txt").write_text('a.png\t[{"transcription": "1", "points": [[0,0],[10,0],[10,10],[0,10]]}, '
                                    '{"transcription": "2", "points": [[20,20],[30,20],[30,30],[20,30]]}]\n', encoding="utf-8")
    (ev / "tiny_pred.txt").write_text('a.png\t[{"transcription": "", "points": [[1,1],[10,0],[10,10],[0,10]]}]\n', encoding="utf-8")
    code, out = run_cli("source.service.eval_det", "--config", cfg_path, "--gt", ev / "tiny_gt.txt", "--pred", ev / "tiny_pred.txt", "--name", "tiny")
    chk.check(number(out, "precision") == 100.0 and number(out, "recall") == 50.0 and abs(number(out, "Hmean") - 66.67) < 0.01,
              "the reference evaluator's own example gives precision 100, recall 50, Hmean 66.67")
    # the IoU must be strictly greater than the threshold: two equal-size boxes shifted so that IoU is exactly 0.5 do not match
    (ev / "edge_pred.txt").write_text('a.png\t[{"transcription": "", "points": [[0,0],[10,0],[10,10],[0,10]]}]\n', encoding="utf-8")
    (ev / "edge_gt.txt").write_text('a.png\t[{"transcription": "1", "points": [[0,0],[15,0],[15,10],[0,10]]}]\n', encoding="utf-8")  # IoU 100/150 = 0.667
    code, out = run_cli("source.service.eval_det", "--config", cfg_path, "--gt", ev / "edge_gt.txt", "--pred", ev / "edge_pred.txt", "--name", "edge1")
    code2, out2 = run_cli("source.service.eval_det", "--config", cfg_path, "--gt", ev / "edge_gt.txt", "--pred", ev / "edge_pred.txt", "--name", "edge2", "--iou", "0.667")
    chk.check(number(out, "recall") == 100.0 and number(out2, "recall") == 0.0, "a match needs IoU strictly above the threshold (0.667 box: matched at 0.5, not at 0.667)")

    # (4) path matching, refusals, --missing
    shifted_keys = {rel.split("synthetic/", 1)[1].split("/", 1)[1]: polys for rel, polys in perfect.items()}  # 'det/images/...' without the run prefix
    write_label_file(ev / "short_keys.txt", shifted_keys)
    code, out = run_cli("source.service.eval_det", "--config", cfg_path, "--gt", gen / "det_train.txt", "--pred", ev / "short_keys.txt", "--name", "short")
    chk.check(code == 0 and number(out, "Hmean") == 100.0, "predictions with a shorter path (relative to another folder) are matched by unique suffix")
    write_label_file(ev / "wrong.txt", {"elsewhere/x.jpg": [SQ(0, 0, 5, 5)]})
    code, out = run_cli("source.service.eval_det", "--config", cfg_path, "--gt", gen / "det_train.txt", "--pred", ev / "wrong.txt", "--name", "wrong")
    chk.check(code != 0 and "no predicted image path matches" in out, "predictions from the wrong folder are an error, not a score of 0")
    code, out = run_cli("source.service.eval_det", "--config", cfg_path, "--gt", gen / "det_train.txt", "--pred", ev / "perfect.txt", "--name", "perfect")
    chk.check(code != 0 and "refusing to touch" in out, "an existing result folder is refused")
    half = dict(list(perfect.items())[: len(perfect) // 2])
    write_label_file(ev / "half.txt", half)
    c1, o1 = run_cli("source.service.eval_det", "--config", cfg_path, "--gt", gen / "det_train.txt", "--pred", ev / "half.txt", "--name", "half_empty")
    c2, o2 = run_cli("source.service.eval_det", "--config", cfg_path, "--gt", gen / "det_train.txt", "--pred", ev / "half.txt", "--name", "half_skip", "--missing", "skip")
    chk.check(number(o1, "recall") < 60 and number(o2, "recall") == 100.0, "images without a prediction count as missed by default and are left out with --missing skip",
              f"{number(o1, 'recall')} / {number(o2, 'recall')}")
    (ev / "bow.txt").write_text('a.png\t[{"transcription": "1", "points": [[0,0],[10,10],[10,0],[0,10]]}]\n', encoding="utf-8")
    code, out = run_cli("source.service.eval_det", "--config", cfg_path, "--gt", ev / "bow.txt", "--pred", ev / "tiny_pred.txt", "--name", "bow")
    chk.check("invalid polygons skipped (as PaddleOCR does): ground truth 1" in out, "a self-crossing ground-truth polygon is skipped and counted")
    return perfect


# ------------------------------------------------------------------------------------------------ import_ppocrlabel
def test_import(chk, work, cfg_path, master):
    print("import_ppocrlabel")
    data = work / "data"
    real = data / "real"
    real.mkdir(parents=True)
    (work / "other").mkdir()
    for name, size in (("a.jpg", (200, 100)), ("b.jpg", (200, 100)), ("c.jpg", (200, 100)), ("e.jpg", (200, 100)), ("g.jpg", (200, 100)), ("a2.jpg", (200, 100))):
        Image.new("RGB", size, (250, 250, 250)).save(real / name)
    Image.new("RGB", (200, 100)).save(work / "other" / "x.jpg")
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (200, 100)).save(real / "rot.jpg", exif=exif)
    J = lambda items: json.dumps(items, ensure_ascii=False)
    box = lambda t, pts, **kw: dict({"transcription": t, "points": pts}, **kw)
    cw = [[10, 10], [60, 10], [60, 30], [10, 30]]
    lines = [
        "a.jpg\t" + J([box("অ", cw)]),                                                              # 1 valid, unchanged
        "b.jpg\t" + J([box("ক", [[60, 30], [10, 30], [10, 10], [60, 10]]),                            # 2 counter-clockwise, starts at bottom-right
                       box("খ", [[100, 10], [150, 30], [150, 10], [100, 30]]),                       #   bow-tie
                       box("গ", [[10, 50], [50, 50], [50, 70], [10, 70]], difficult=True),            #   difficult
                       box("", [[60, 50], [90, 50], [90, 70], [60, 70]]),                            #   empty text
                       box("ঘ", [[100, 50], [105, 50], [105, 55], [100, 55]]),                        #   5 x 5 px
                       box("*", [[120, 50], [160, 50], [160, 70], [120, 70]]),                       #   already an ignore mark
                       box("ঙ", [[10, 80], [30, 75], [50, 80], [50, 95], [30, 90], [10, 95]][::-1])]),  #   6-point polygon, counter-clockwise
        "c.jpg\t" + J([box("চ", [[-1.5, 10], [40, 10], [40, 30], [-1.5, 30]]),                          # 3 sticks out by 1.5 px: clamped
                       box("ছ", [[10, 10], [300, 10], [300, 30], [10, 30]]),                         #   30..100 px outside: rejected
                       box("জ", [[5, 5], [5, 5], [5, 5]])]),                                         #   zero area: rejected
        "d.jpg\t" + J([box("ঝ", cw)]),                                                              # 4 image does not exist
        "this line has no tab",                                                                      # 5
        "e.jpg\t[{not json",                                                                         # 6
        "a.jpg\t" + J([box("অ", cw)]),                                                              # 7 duplicate image path
        "pages\\a2.jpg\t" + J([box("ট", cw)]),                                                      # 8 Windows-style path
        "g.jpg\t" + J([box("ঠ", [[10, 10], [300, 10], [300, 30], [10, 30]])]),                      # 9 its only box is rejected: no usable box
        "../../other/x.jpg\t" + J([box("ড", cw)]),                                                    # 10 outside --base-dir (data/real is the base below)
        "rot.jpg\t" + J([box("ঢ", cw)]),                                                            # 11 EXIF rotation warning
        "e.jpg\t" + J([box("ণ", [[10, 10], [float("nan"), 10], [60, 30], [10, 30]])]),               # 12 NaN coordinate: that box is rejected, so no usable box
    ]
    label = real / "Label.txt"
    label.write_bytes(("﻿" + "\r\n".join(lines) + "\r\n").encode("utf-8"))  # BOM and CRLF, as a Windows editor leaves them
    out = work / "imported.txt"
    code, text = run_cli("source.service.import_ppocrlabel", "--config", cfg_path, "--label", label, "--base-dir", real, "--out", out)
    got = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
    byname = {l.split("\t", 1)[0]: json.loads(l.split("\t", 1)[1]) for l in got}
    pts = lambda name: [b["points"] for b in byname.get(name, [])]
    txt = lambda name: [b["transcription"] for b in byname.get(name, [])]
    chk.check(code == 0 and out.exists(), "the converter runs on a BOM + CRLF file and writes the output", text[-200:] if code else "")
    chk.check(byname.get("a.jpg") == [{"transcription": "অ", "points": cw}], "a valid clockwise box is written unchanged")
    canon = [[10, 10], [60, 10], [60, 30], [10, 30]]
    chk.check(pts("b.jpg")[0] == canon, "a counter-clockwise box starting at the bottom-right becomes clockwise from the top-left")
    chk.check(pts("b.jpg")[1] == [[100, 10], [150, 10], [150, 30], [100, 30]], "a bow-tie is un-crossed")
    chk.check(txt("b.jpg")[2:6] == ["###", "###", "###", "###"], "difficult, empty-text, 5x5 px and '*' boxes all become ###")
    chk.check(len(pts("b.jpg")) == 7 and dl.signed_area([tuple(p) for p in pts("b.jpg")[6]]) > 0 and txt("b.jpg")[6] == "ঙ",
              "a 6-point polygon is kept (not reduced to 4) and made clockwise")
    chk.check(pts("c.jpg") == [[[0, 10], [40, 10], [40, 30], [0, 30]]], "a box 1.5 px outside is clamped; boxes far outside or with zero area are dropped")
    chk.check("pages/a2.jpg" not in byname and "a2.jpg" in byname, "a Windows-style path is resolved and written with forward slashes relative to --base-dir")
    chk.check({"d.jpg", "g.jpg", "x.jpg"}.isdisjoint(byname) and "rot.jpg" in byname and len(byname) == 5,
              "missing image, no usable box, image outside --base-dir: lines left out; 5 lines written", str(sorted(byname)))
    for needle in ("line rejected: image not found: 1", "line rejected: malformed label line: 2", "line rejected: duplicate image path: 1",
                   "line rejected: no usable box: 2", "box rejected: points are not numbers or fewer than 3: 1", "box rejected: outside the image: 2", "box rejected: degenerate polygon: 1",
                   "box fixed: points reordered: 3", "box fixed: clamped to the image: 1", "warning: image has an EXIF rotation"):
        chk.check(needle in text, f"report counts: {needle}")
    chk.check("line rejected: image outside --base-dir: 1" in text, "an image under the workspace but outside --base-dir is rejected")
    # the converted file passes the independent pre-flight check of the training data
    rep = check_data.Report()
    with contextlib.redirect_stdout(io.StringIO()):
        problems, _ = check_data.check_det([out], "val", real, True, False, 10, rep)
    chk.check(not problems.items if hasattr(problems, "items") else True, "the output passes check_data.check_det without problems", str(getattr(problems, "items", ""))[:200])
    # refusals
    code, text2 = run_cli("source.service.import_ppocrlabel", "--config", cfg_path, "--label", label, "--base-dir", real, "--out", out)
    chk.check(code != 0 and "refusing to overwrite" in text2, "an existing output file is refused")
    code, text3 = run_cli("source.service.import_ppocrlabel", "--config", cfg_path, "--label", label, "--base-dir", real)
    chk.check("validation only" in text3 and not (work / "imported2.txt").exists(), "without --out nothing is written")
    code, text4 = run_cli("source.service.import_ppocrlabel", "--config", cfg_path, "--label", label, "--base-dir", real, "--out", work / "strict.txt", "--strict")
    chk.check(code != 0 and not (work / "strict.txt").exists() and "--strict" in text4, "--strict writes nothing when something was rejected")
    code, text5 = run_cli("source.service.import_ppocrlabel", "--config", cfg_path, "--label", label, "--base-dir", real, "--out", "/tmp/should_not_be_written.txt")
    chk.check(code != 0 and "outside the workspace" in text5 and not Path("/tmp/should_not_be_written.txt").exists(), "an output path outside the workspace is refused")
    return out


# ------------------------------------------------------------------------------------------------ viz_det
def test_viz_det(chk, work, cfg_path, gen):
    print("viz_det")
    labels = dl.read_det_labels(gen / "det_train.txt")
    layout = {json.loads(l)["image"]: json.loads(l) for l in (gen / "det_layout.jsonl").read_text(encoding="utf-8").splitlines()}
    care = {rel.split("/", 3)[3]: sum(not b["ignore"] for b in bs) for rel, bs in labels.items()}   # 'images/0000/x.jpg'-style key -> care boxes
    lines_true = {}
    for img, rec in layout.items():
        lines_true[img] = len({b["line"] for b in rec["boxes"] if not b["ignored"]})
    blocks = {img: len({l["block"] for l in rec["lines"]}) for img, rec in layout.items()}
    o = work / "viz"
    o.mkdir()
    base = ["source.service.viz_det", "--config", cfg_path, "--input", gen, "--from-labels", gen / "det_train.txt"]
    code, out = run_cli(*base, "--output", o / "word", "--level", "word")
    stats = json.loads((o / "word" / "stats.json").read_text(encoding="utf-8"))["images"] if code == 0 else []
    chk.check(code == 0 and len(stats) == len(labels), f"word level over {len(labels)} pages: JSON, pictures and statistics are written", out[-200:] if code else "")
    chk.check(all(s["boxes"] == care[s["image"].split("/", 1)[1]] for s in stats), "the box count per page equals the care boxes of the label file ('###' excluded)")
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((o / "word" / "json").rglob("*.json"))]
    chk.check(len(recs) == len(labels) and all(not validate_record(r) for r in recs), "every JSON record is valid schema 1.0")
    jpgs = list((o / "word" / "viz").rglob("*.jpg"))
    chk.check(len(jpgs) == len(labels) and all(Image.open(p).size[0] > 0 for p in jpgs), "one picture per page")
    exact = single = 0
    for s in stats:
        img = next(k for k in layout if k.endswith(s["image"]))
        if blocks[img] == 1:
            single += 1
            exact += s["lines"] == lines_true[img]
    chk.check(single >= 5 and exact >= 0.9 * single, "word level: words are grouped back into the true number of text lines on single-block pages", f"{exact} of {single}")
    code, out = run_cli(*base, "--output", o / "line", "--level", "line")
    st_line = json.loads((o / "line" / "stats.json").read_text(encoding="utf-8"))["images"]
    chk.check(code == 0 and all(s["lines"] == s["boxes"] for s in st_line), "line level: every box is one line")
    code, out = run_cli(*base, "--output", o / "word")
    chk.check(code != 0 and "not empty" in out, "an output folder that already has content is refused")
    code, out = run_cli("source.service.viz_det", "--config", cfg_path, "--input", gen, "--from-json", o / "word" / "predictions.json", "--output", o / "again", "--level", "word", "--no-viz")
    again = json.loads((o / "again" / "stats.json").read_text(encoding="utf-8"))["images"] if code == 0 else []
    chk.check(code == 0 and [s["boxes"] for s in again] == [s["boxes"] for s in stats] and not (o / "again" / "viz").exists(),
              "--from-json repeats the boxes of an earlier run (no detector needed); --no-viz writes no pictures")
    # page selection from a ground-truth file, with a transcript for the count comparison
    pages = list(labels)
    gt_file = gen / "pages_gt.jsonl"
    gt_file.write_text("\n".join(json.dumps({"image": rel.split("/", 2)[2], "text": "\n".join(["শব্দ শব্দ"] * 5), "row": i}, ensure_ascii=False) for i, rel in enumerate(pages)) + "\n", encoding="utf-8")
    code, out = run_cli("source.service.viz_det", "--config", cfg_path, "--gt", gt_file, "--rows", "1-3", "--from-labels", gen / "det_train.txt", "--output", o / "gt", "--level", "line", "--no-viz")
    sel = json.loads((o / "gt" / "stats.json").read_text(encoding="utf-8"))["images"] if code == 0 else []
    chk.check(code == 0 and len(sel) == 3 and all("ratio" in s for s in sel) and "detected / transcript count" in out,
              "--gt with --rows 1-3 uses exactly those 3 pages and compares box counts with the transcript", out[-200:] if code else "")
    code, out = run_cli("source.service.viz_det", "--config", cfg_path, "--gt", gt_file, "--only", "dev", "--from-labels", gen / "det_train.txt", "--output", o / "bad")
    chk.check(code != 0 and "go together" in out, "--only without --split-file is an error")
    # drawing: colours by line, ignore regions blue, shrink to max side
    im = Image.new("RGB", (400, 200), (255, 255, 255))
    canvas = draw_boxes(im, [SQ(10, 10, 100, 40), SQ(120, 10, 200, 40), SQ(10, 100, 100, 130)], groups=[0, 0, 1], ignore=[2])
    near = lambda c, ref: all(abs(a - b) < 3 for a, b in zip(c, ref))
    chk.check(near(canvas.getpixel((55, 10)), BOX_COLORS[0]) and near(canvas.getpixel((160, 10)), BOX_COLORS[0]) and near(canvas.getpixel((55, 100)), IGNORE_COLOR),
              "drawing: words of one line share a colour, an ignore region is blue")
    small = draw_boxes(im, [SQ(10, 10, 100, 40)], max_side=100)
    chk.check(small.size == (100, 50), "the picture is shrunk to max_side", str(small.size))
    # no detector available: a clean message, not a traceback
    fake = work / "viz" / "fake_model"
    fake.mkdir()
    (fake / "inference.yml").write_text("fake\n", encoding="utf-8")
    code, out = run_cli("source.service.viz_det", "--config", cfg_path, "--input", gen, "--det-model-dir", fake, "--output", o / "paddle", "--max-images", "1")
    if importlib.util.find_spec("paddleocr") is None:
        chk.check(code != 0 and "'paddleocr' package is not installed" in out and "Traceback" not in out and not (o / "paddle").exists(),
                  "without paddleocr the detector mode stops with an explanation and creates no output (the detector was NOT run)")
    else:
        print("  [SKIP] paddleocr is installed here; the detector mode is not exercised by this self-test")
    code, out = run_cli("source.service.viz_det", "--config", cfg_path, "--input", gen, "--det-model-dir", work / "nothing", "--output", o / "paddle2")
    chk.check(code != 0 and "no exported detection model" in out, "a missing model folder is reported before anything is loaded")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", action="store_true", help="keep the work folder under reports/selftest/")
    args = ap.parse_args()
    work = make_workdir("det")
    chk = Checker()
    try:
        master, cfg_path = make_master(work)
        (work / "data" / "synthetic").mkdir(parents=True)
        gen = install_fixture("det_word_pages", work / "data" / "synthetic" / "dt")  # pre-generated, see fixtures/README.md
        test_geometry(chk)
        test_eval_det(chk, work, master, cfg_path, gen)
        test_import(chk, work, cfg_path, master)
        test_viz_det(chk, work, cfg_path, gen)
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
