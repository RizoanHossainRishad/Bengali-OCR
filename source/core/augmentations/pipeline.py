"""Turns the augmentation settings in cfg_synth.yml into a ready-to-run `Pipeline`, and applies it to one image.

Each stage (rec, det) has `noise_level` and an `augmentations` table. `noise_level` chooses where the settings come from:

    custom                      use the stage's own `augmentations` table exactly as written (the default in cfg_synth.yml)
    off | mild | medium | heavy a ready-made bundle from presets.py; the table is IGNORED (switch to `custom` to use it)

In the table every augmentation is one row: `name: {enabled: true, prob: 0.45, <its settings>}` (or just `true` / `false`).
A row that is missing is off. A setting that is missing from a row falls back to the default in photometric.py / geometric.py.

Applying the pipeline to one image:

    gate   one draw against `<stage>.augment_prob`: "is this image touched at all?"
    step   for each enabled augmentation, in the fixed order geometric -> photometric: one draw against its own `prob`, then the effect.
"""
from source.core.augmentations import geometric, photometric
from source.core.augmentations.presets import PRESETS

GEOMETRIC = {name: (fn, defaults) for name, fn, defaults in geometric.SPECS}
PHOTOMETRIC = {name: (fn, defaults) for name, fn, defaults in photometric.SPECS}
ORDER = [name for name, _, _ in geometric.SPECS] + [name for name, _, _ in photometric.SPECS]  # application order
SPECS = {**GEOMETRIC, **PHOTOMETRIC}

# Allowed values per parameter: (lowest, highest). `prob` is always 0..1. Ranges are written [low, high] in the yml file.
LIMITS = {
    ("gaussian_blur", "sigma"): (0, 20), ("shadow", "strength"): (0, 1), ("gaussian_noise", "sigma"): (0, 100),
    ("gaussian_noise", "color_prob"): (0, 1), ("speckle", "fraction"): (0, 0.2), ("low_resolution", "scale"): (0.05, 1),
    ("jpeg", "quality"): (1, 100), ("brightness_contrast", "contrast"): (0.1, 3),
    ("brightness_contrast", "brightness"): (0.1, 3), ("fade", "amount"): (0, 1),
    ("scaling", "scale_x"): (0.3, 3), ("scaling", "scale_y"): (0.3, 3), ("rotation", "max_angle"): (0, 45),
    ("perspective", "strength"): (0, 0.3), ("random_crop", "max_fraction"): (0, 0.4), ("elastic", "alpha"): (0, 30),
    ("elastic", "cell"): (4, 200),
}
STAGES = ("rec", "det")
CUSTOM = "custom"           # noise_level value that means "use the augmentations table"
LEVELS = [*PRESETS, CUSTOM]  # every value noise_level may have


class Step:
    def __init__(self, name, params):
        self.name, self.params = name, params
        self.fn = SPECS[name][0]
        self.geometric = name in GEOMETRIC


class Pipeline:
    """The enabled augmentations of one stage, in application order, plus the "touch this image at all" chance."""

    def __init__(self, steps, gate, source=""):
        self.steps, self.gate, self.source = steps, gate, source  # source: where the settings came from, for the report

    def apply(self, img, rng, np_rng, pts=None, fill=(255, 255, 255), max_aspect=None):
        """Returns (image, points, moved). `moved` is True when a geometric augmentation changed the geometry.

        pts         points that must keep following the picture (see geometric.py); None = nothing to follow
        fill        colour for canvas that rotation / perspective add
        max_aspect  if given and a geometric result is wider than this (width / height), the geometric part is dropped
        """
        pts = list(pts or [])
        if not self.steps or rng.random() >= self.gate:
            return img, pts, False
        original, original_pts, moved = img, pts, False
        for step in self.steps:
            if step.geometric and rng.random() < step.params["prob"]:
                img, pts = step.fn(img, pts, rng, np_rng, step.params, fill)
                moved = True
        if moved and max_aspect and img.width / img.height > max_aspect:
            img, pts, moved = original, original_pts, False
        for step in self.steps:
            if not step.geometric and rng.random() < step.params["prob"]:
                img = step.fn(img, rng, np_rng, step.params)
        return img, pts, moved

    def describe(self):
        """One readable line per enabled augmentation, for generation_report.txt."""
        if not self.steps:
            return [f"  source: {self.source}", f"  (no augmentation is switched on; gate augment_prob={self.gate})"]
        lines = [f"  source: {self.source}", f"  gate: {self.gate:g} of the images are augmented at all"]
        for s in self.steps:
            shown = ", ".join(f"{k}={v}" for k, v in s.params.items())
            lines.append(f"  {s.name:<20} {'geometric ' if s.geometric else 'photometric'}  {shown}")
        return lines


def _entry(value):
    """`true` / `false` / dict / None  ->  dict of overrides."""
    if value is None:
        return {}
    if isinstance(value, bool):
        return {"enabled": value}
    return dict(value)


def build_pipeline(cfg, stage):
    """The Pipeline of `stage` ("rec" or "det") for the synth config `cfg` (call validate_augmentations first)."""
    sc = cfg[stage]
    level = sc.get("noise_level", "medium")
    state = {}
    for name in ORDER:
        defaults = SPECS[name][1]
        state[name] = [False, {k: (list(v) if isinstance(v, list) else v) for k, v in defaults.items()}]
    if level == CUSTOM:
        for name, value in (sc.get("augmentations") or {}).items():
            over = _entry(value)
            state[name][0] = bool(over.pop("enabled", False))  # a row only counts when it says enabled: true
            state[name][1].update(over)
        source = f"the {stage}.augmentations table (noise_level: custom)"
    else:
        for name, params in PRESETS[level].items():  # a preset entry is on, even with prob 0 (the draw is still made, see presets.py)
            state[name][0] = True
            state[name][1].update(params)
        source = f"preset {level} (the {stage}.augmentations table is ignored)"
    steps = []
    for name in ORDER:
        enabled, params = state[name]
        if enabled:
            if name == "jpeg":
                params["quality"] = [int(q) for q in params["quality"]]  # random.randint needs whole numbers
            steps.append(Step(name, params))
    return Pipeline(steps, sc["augment_prob"], source)


def _check_param(where, name, key, default, value, problems):
    label = f"{where}.{name}.{key}"
    lo, hi = (0, 1) if key == "prob" else LIMITS.get((name, key), (None, None))
    if isinstance(default, bool):
        if not isinstance(value, bool):
            problems.append(f"{label} must be true or false")
    elif isinstance(default, list):
        ok = isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
        if not ok:
            problems.append(f"{label} must be a range like [low, high]")
        elif value[0] > value[1]:
            problems.append(f"{label}: low is above high ({value[0]} > {value[1]})")
        elif lo is not None and not (lo <= value[0] and value[1] <= hi):
            problems.append(f"{label} must stay within [{lo}, {hi}]")
    else:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            problems.append(f"{label} must be a number")
        elif lo is not None and not (lo <= value <= hi):
            problems.append(f"{label} must be within [{lo}, {hi}]")


def validate_augmentations(cfg):
    """List of human-readable problems with the augmentation settings (empty = fine)."""
    problems = []
    if cfg.get("augmentations"):
        problems.append("synth.augmentations is no longer used: put the table under synth.rec.augmentations and synth.det.augmentations")
    for stage in STAGES:
        where = f"synth.{stage}.augmentations"
        layer = cfg.get(stage, {}).get("augmentations")
        if layer is None:
            continue
        if not isinstance(layer, dict):
            problems.append(f"{where} must be a table like {{gaussian_blur: {{enabled: true, prob: 0.3}}}}")
            continue
        for name, value in layer.items():
            if name not in SPECS:
                problems.append(f"{where}: unknown augmentation '{name}'; known: {', '.join(ORDER)}")
                continue
            if value is None or isinstance(value, bool):
                continue
            if not isinstance(value, dict):
                problems.append(f"{where}.{name} must be true, false or a mapping of settings")
                continue
            for key, v in value.items():
                if key == "enabled":
                    if not isinstance(v, bool):
                        problems.append(f"{where}.{name}.enabled must be true or false")
                elif key in SPECS[name][1]:
                    _check_param(where, name, key, SPECS[name][1][key], v, problems)
                else:
                    problems.append(f"{where}.{name}: unknown setting '{key}'; known: enabled, {', '.join(SPECS[name][1])}")
    if problems or "det" not in cfg:
        return problems
    for stage in STAGES:
        if cfg[stage].get("noise_level", "medium") not in LEVELS:
            return problems  # reported by the caller; the pipeline cannot be built without a valid level
    boxes = cfg["det"].get("boxes", True)
    names = {s.name for s in build_pipeline(cfg, "det").steps}
    if boxes and "elastic" in names:
        problems.append("elastic distortion cannot be used for detection pages with boxes (polygons cannot follow the warp); "
                        "set enabled: false for det or set synth.det.boxes: false")
    if not boxes and "random_crop" in names:
        problems.append("random_crop for detection pages needs boxes (it uses them so text is never cut); "
                        "set enabled: false for det or set synth.det.boxes: true")
    return problems


def describe_all():
    """A table of every augmentation with its kind, defaults and what each preset does (for --list-augmentations)."""
    lines = [f"{'name':<20} {'kind':<11} defaults  (presets that switch it on)"]
    for name in ORDER:
        on = [p for p in ("mild", "medium", "heavy") if name in PRESETS[p]]
        shown = ", ".join(f"{k}={v}" for k, v in SPECS[name][1].items())
        lines.append(f"{name:<20} {'geometric' if name in GEOMETRIC else 'photometric':<11} {shown}   ({', '.join(on) or 'none: off unless you enable it'})")
    return lines
