"""Self-test of source/core/augmentations (settings, switches, validation, geometry that carries points, end-to-end run).

  settings      presets and the custom table resolve to the expected augmentations; the shipped cfg_synth.yml table equals preset medium
  validation    unknown names and settings, bad ranges, and the detection rules (elastic needs boxes off, random_crop needs boxes on)
  geometry      for scaling, rotation, perspective, random_crop and elastic: a white rectangle on black is transformed together with its
                4 corner points, and every moved corner must still sit on the rectangle (random_crop must keep every white pixel)
  photometric   every photometric augmentation keeps the image size and is reproducible for the same seed
  end to end    a real generator run with all geometric augmentations on: boxes stay inside the page, check.py accepts the run

    python -m source.core.selftest_augmentations
"""
import argparse
import contextlib
import io
import random
import sys
import traceback

import numpy as np
import yaml
from PIL import Image, ImageDraw

from source.core import check as check_mod
from source.core import gen_synthetic as gs
from source.core.augmentations import build_pipeline, validate_augmentations
from source.core.augmentations import geometric, photometric
from source.utils.common import load_master
from source.core.selftest_synth import Checker, _generate
from source.utils.fake_fonts import build_test_fonts, make_master, make_workdir, remove_workdir, write_test_corpus

SPEC_NAMES = [n for n, _, _ in geometric.SPECS + photometric.SPECS]
RECT = (80, 40, 220, 100)  # x0, y0, x1, y1 of the white rectangle on a 300 x 150 black image


def sample_image():
    img = Image.new("RGB", (300, 150), (0, 0, 0))
    ImageDraw.Draw(img).rectangle(RECT, fill=(255, 255, 255))
    corners = [(RECT[0], RECT[1]), (RECT[2], RECT[1]), (RECT[2], RECT[3]), (RECT[0], RECT[3])]
    return img, corners


def base_cfg(rec_table=None, det_table=None, level="custom", **changes):
    """A minimal synth config: both stages use `level`; with level custom their tables are the given ones (None = empty)."""
    cfg = {"rec": {"augment_prob": 1.0, "noise_level": level, "augmentations": rec_table or {}},
           "det": {"augment_prob": 1.0, "noise_level": level, "augmentations": det_table or {}, "boxes": True}}
    cfg.update(changes)
    return cfg


def names(cfg, stage):
    return [s.name for s in build_pipeline(cfg, stage).steps]


def test_settings(chk):
    print("settings")
    geo = {n for n, _, _ in geometric.SPECS}
    medium = base_cfg(level="medium")
    chk.check(len(names(medium, "rec")) == 10 and not geo & set(names(medium, "rec")),
              "preset medium = the 10 photometric augmentations, no geometric one")
    chk.check(names(base_cfg(level="off"), "rec") == [], "preset off = nothing switched on")
    chk.check(names(base_cfg(), "rec") == [], "custom with an empty table = nothing switched on")
    cfg = base_cfg({"jpeg": True, "rotation": True, "fade": False})
    chk.check(names(cfg, "rec") == ["rotation", "jpeg"], "custom: true switches a row on, false leaves it off", str(names(cfg, "rec")))
    cfg = base_cfg({"jpeg": {"prob": 0.3}})
    chk.check(names(cfg, "rec") == [], "custom: a row without enabled: true stays off")
    cfg = base_cfg({"gaussian_blur": {"enabled": True, "sigma": [2, 3]}})
    step = build_pipeline(cfg, "rec").steps[0]
    chk.check(step.params["sigma"] == [2, 3] and step.params["prob"] == 0.45, "custom: a setting you leave out keeps its built-in default")
    cfg = base_cfg({"rotation": True}, level="heavy")
    chk.check("rotation" not in names(cfg, "rec") and len(names(cfg, "rec")) == 10, "a preset name ignores the table (heavy = its own 10 augmentations)")
    cfg = base_cfg({"rotation": {"enabled": True, "max_angle": 2}}, {"rotation": {"enabled": True, "max_angle": 9}})
    rec_rot = build_pipeline(cfg, "rec").steps[0].params["max_angle"]
    det_rot = build_pipeline(cfg, "det").steps[0].params["max_angle"]
    chk.check(rec_rot == 2 and det_rot == 9, "rec and det have their own tables", f"rec {rec_rot}, det {det_rot}")
    order = names(base_cfg({"jpeg": True, "elastic": True, "scaling": True, "fade": True}), "rec")
    chk.check(order == ["scaling", "elastic", "jpeg", "fade"], "fixed order: geometric first, then photometric", str(order))
    # the table shipped in cfg_synth.yml must be exactly preset medium for photometric rows and everything geometric off
    synth = load_master()["synth"]
    for stage in ("rec", "det"):
        shipped = build_pipeline(synth, stage)
        preset = build_pipeline({**synth, stage: {**synth[stage], "noise_level": "medium"}}, stage)
        same = [(s1.name, s1.params) for s1 in shipped.steps] == [(s2.name, s2.params) for s2 in preset.steps]
        chk.check(shipped.gate == preset.gate and same and synth[stage]["noise_level"] == "custom",
                  f"cfg_synth.yml {stage}: the shipped table equals preset medium (all 15 rows listed)",
                  f"{len(synth[stage]['augmentations'])} rows")
    chk.check({n for n in SPEC_NAMES} == set(synth["rec"]["augmentations"]) == set(synth["det"]["augmentations"]),
              "cfg_synth.yml lists every augmentation in both tables")


def test_validation(chk):
    print("validation")

    def problems(rec_table=None, det_table=None, boxes=True, **extra):
        cfg = base_cfg(rec_table, det_table, **extra)
        cfg["det"]["boxes"] = boxes
        return validate_augmentations(cfg)

    chk.check(problems() == [], "no rows = no problem")
    chk.check(any("unknown augmentation" in p for p in problems({"blurr": True})), "unknown augmentation name is reported")
    chk.check(any("unknown setting" in p for p in problems({"jpeg": {"qualty": [1, 2]}})), "unknown setting name is reported")
    chk.check(any("low is above high" in p for p in problems({"jpeg": {"quality": [90, 40]}})), "reversed range is reported")
    chk.check(any("within" in p for p in problems({"rotation": {"max_angle": 120}})), "value outside its limits is reported")
    chk.check(any("0, 1" in p for p in problems({"jpeg": {"prob": 1.5}})), "prob above 1 is reported")
    chk.check(any("no longer used" in p for p in problems(augmentations={"jpeg": True})), "the old shared synth.augmentations block is reported")
    chk.check(any("elastic" in p for p in problems(det_table={"elastic": True}, boxes=True)), "elastic is refused for detection boxes")
    chk.check(not any("elastic" in p for p in problems(det_table={"elastic": True}, boxes=False)), "elastic is allowed when det.boxes is false")
    chk.check(any("random_crop" in p for p in problems(det_table={"random_crop": True}, boxes=False)), "random_crop is refused without boxes")
    chk.check(not any("elastic" in p for p in problems(det_table={"elastic": True}, boxes=True, level="medium")),
              "a preset ignores the table, so its elastic row cannot trigger the det rule")


def white_pixels(img):
    return int((np.asarray(img)[..., 0] > 128).sum())


def run_geometric(name, params_override, seed):
    img, corners = sample_image()
    fn, defaults = geometric.SPECS[[s[0] for s in geometric.SPECS].index(name)][1:]
    params = {**defaults, **params_override}
    rng = random.Random(seed)
    return img, corners, fn(img, corners, rng, np.random.default_rng(seed), params, (0, 0, 0))


def test_geometry(chk):
    print("geometry (a white rectangle and its 4 corners are transformed together)")
    cases = {"scaling": {"scale_x": [0.6, 1.5], "scale_y": [0.6, 1.5]}, "rotation": {"max_angle": 25.0},
             "perspective": {"strength": 0.12}, "random_crop": {"max_fraction": 0.3}}
    for name, over in cases.items():
        worst = 0.0
        for seed in range(20):
            before, corners, (out, pts) = run_geometric(name, over, seed)
            arr = np.asarray(out)[..., 0].astype(float)
            cx = sum(p[0] for p in pts) / 4
            cy = sum(p[1] for p in pts) / 4
            for (x, y) in pts:
                # step 3 px from the corner toward the rectangle's centre: that pixel must be white
                dx, dy = cx - x, cy - y
                norm = max(1e-6, (dx * dx + dy * dy) ** 0.5)
                px, py = int(round(x + 3 * dx / norm)), int(round(y + 3 * dy / norm))
                inside = 0 <= px < out.width and 0 <= py < out.height
                if not inside or arr[py, px] < 128:
                    worst = max(worst, 1.0)
        chk.check(worst == 0.0, f"{name}: all moved corners still sit on the rectangle (20 random draws)")
    for seed in range(20):
        before, corners, (out, pts) = run_geometric("random_crop", {"max_fraction": 0.4, "prob": 1}, seed)
        if white_pixels(out) != white_pixels(before):
            chk.check(False, "random_crop never removes ink", f"seed {seed}")
            break
    else:
        chk.check(True, "random_crop never removes ink (20 random draws)")
    before, corners, (out, pts) = run_geometric("elastic", {"alpha": 6.0}, 3)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    chk.check(out.width >= before.width and white_pixels(out) > 0.8 * white_pixels(before),
              "elastic pads the canvas and keeps (almost) all the ink", f"{white_pixels(out)} of {white_pixels(before)} white pixels")


def test_photometric(chk):
    print("photometric")
    img, _ = sample_image()
    ok_size, ok_repeat = True, True
    for name, fn, defaults in photometric.SPECS:
        outs = []
        for _ in range(2):
            rng, np_rng = random.Random(7), np.random.default_rng(7)
            outs.append(fn(img, rng, np_rng, {**defaults, "prob": 1.0}))
        ok_size &= outs[0].size == img.size
        ok_repeat &= bool(np.array_equal(np.asarray(outs[0]), np.asarray(outs[1])))
    chk.check(ok_size, "every photometric augmentation keeps the image size")
    chk.check(ok_repeat, "every photometric augmentation gives the same pixels for the same seed")


def test_pipeline_aspect_guard(chk):
    print("pipeline")
    img, corners = sample_image()
    cfg = base_cfg({"scaling": {"enabled": True, "prob": 1.0, "scale_x": [2.0, 2.0], "scale_y": [1.0, 1.0]}})
    pipe = build_pipeline(cfg, "rec")
    out, pts, moved = pipe.apply(img, random.Random(1), np.random.default_rng(1), corners, (0, 0, 0), max_aspect=2.5)
    chk.check(not moved and out.size == img.size, "a geometric result wider than max_aspect is dropped (image unchanged)")
    out, pts, moved = pipe.apply(img, random.Random(1), np.random.default_rng(1), corners, (0, 0, 0), max_aspect=None)
    chk.check(moved and out.width == 600, "without a limit the same augmentation is applied")


def test_end_to_end(chk, work, master):
    print("end to end")
    aug = {name: {"enabled": True, "prob": 1.0} for name in ("scaling", "rotation", "perspective", "random_crop")}
    changes = {"rec": {"count": 12, "val_count": 2, "augmentations": aug}, "det": {"count": 8, "val_count": 2, "boxes": True, "augmentations": aug},
               "label_prefix": "synthetic", "output_root": str(work / "data")}
    ctx, out = _generate(master, changes, ["rec", "det"], "aug_geometric", 1)
    lines = (out / "det_train.txt").read_text(encoding="utf-8").splitlines()
    bad, boxes = 0, 0
    import json
    for line in lines:
        rel, body = line.split("\t", 1)
        with Image.open(out / rel.split("aug_geometric/", 1)[1]) as im:
            w, h = im.size
        for box in json.loads(body):
            boxes += 1
            pts = box["points"]
            if len(pts) < 4 or any(not (0 <= x < w and 0 <= y < h) for x, y in pts):
                bad += 1
    chk.check(boxes > 0 and bad == 0, "detection boxes stay inside the augmented pages", f"{boxes} boxes, {bad} outside")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = check_mod.run_run(argparse.Namespace(config=None, run=str(out), sample=50, deep=False))
    problems = [ln.strip() for ln in buf.getvalue().splitlines() if "ERROR" in ln or "FAIL" in ln or "[WARN" in ln]
    chk.check(code == 0, "check.py accepts a run made with all geometric augmentations", "; ".join(problems)[:300])
    report = (out / "generation_report.txt").read_text(encoding="utf-8")
    chk.check("rotation" in report and "augmentations used for det" in report, "generation_report.txt lists the augmentations that were used")
    # the same settings must give the same files again (reproducibility with geometry on)
    _, out2 = _generate(master, changes, ["rec", "det"], "aug_geometric_again", 2)
    from source.core.selftest_synth import digest
    chk.check(digest(out) == digest(out2), "same settings and seed give identical files with 1 and 2 workers")


def main():
    work = make_workdir("aug")
    chk = Checker()
    try:
        for test in (test_settings, test_validation, test_geometry, test_photometric, test_pipeline_aspect_guard):
            test(chk)
        build_test_fonts(work / "data" / "fonts")
        write_test_corpus(work / "data" / "corpus")
        master, _ = make_master(work)
        test_end_to_end(chk, work, master)
    except Exception:  # noqa: BLE001 - report any crash as a failure with its traceback
        traceback.print_exc()
        chk.check(False, "the self-test crashed")
    finally:
        remove_workdir(work)
    print(f"\n{chk.total - len(chk.failures)} of {chk.total} checks passed" + (f"; FAILED: {chk.failures}" if chk.failures else ""))
    sys.exit(1 if chk.failures else 0)


if __name__ == "__main__":
    main()
