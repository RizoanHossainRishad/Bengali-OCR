"""The four `noise_level` presets: off, mild, medium, heavy.

A preset is a ready-made bundle: a dict {augmentation name: parameters}. Whatever is listed is switched on with those parameters;
anything not listed is off. A stage uses a preset when its `noise_level` in cfg_synth.yml is that preset's name; with `noise_level: custom`
the stage's own `augmentations` table is used instead (see pipeline.build_pipeline). All presets leave the geometric augmentations off.

The numbers below are the original hand-tuned damage levels of this project, kept in their original form so the first block of
code is easy to compare with older documentation. `_from_levels` only renames them to the per-augmentation parameters.
Behaviour is unchanged: the same config and seed give the same pixels as before the augmentations were made configurable.
"""

# How strong each level is. p = chance of the "common" effects; the others are their own chances.
_LEVELS = {
    "mild":   dict(p=0.30, blur=(0.3, 0.8), noise=(2, 6), scale=(0.70, 0.90), jpeg=(55, 92), contrast=(0.85, 1.10),
                   shadow=0.0, motion=0.0, speckle=0.0, bleed=0.0, fade=0.0),
    "medium": dict(p=0.45, blur=(0.3, 1.2), noise=(3, 12), scale=(0.55, 0.85), jpeg=(35, 90), contrast=(0.75, 1.15),
                   shadow=0.20, motion=0.08, speckle=0.10, bleed=0.15, fade=0.10),
    "heavy":  dict(p=0.65, blur=(0.6, 1.8), noise=(8, 26), scale=(0.40, 0.75), jpeg=(15, 70), contrast=(0.55, 1.10),
                   shadow=0.45, motion=0.25, speckle=0.35, bleed=0.30, fade=0.30),
}


def _from_levels(c):
    return {
        "gaussian_blur": {"prob": c["p"], "sigma": list(c["blur"])},
        "motion_blur": {"prob": c["motion"]},
        "shadow": {"prob": c["shadow"]},
        "ink_bleed": {"prob": c["bleed"]},
        "gaussian_noise": {"prob": c["p"], "sigma": list(c["noise"])},
        # heavier levels also allow more dust (the old code switched on the speckle chance: 0.2 and above = up to 2 %)
        "speckle": {"prob": c["speckle"], "fraction": [0.0005, 0.01 if c["speckle"] < 0.2 else 0.02]},
        "low_resolution": {"prob": c["p"] * 0.7, "scale": list(c["scale"])},
        "jpeg": {"prob": c["p"], "quality": list(c["jpeg"])},
        "brightness_contrast": {"prob": c["p"], "contrast": list(c["contrast"]), "brightness": [0.80, 1.18]},
        "fade": {"prob": c["fade"]},
    }


PRESETS = {"off": {}, **{name: _from_levels(c) for name, c in _LEVELS.items()}}
