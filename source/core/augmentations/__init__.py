"""Image augmentations of the synthetic data generator, switchable and tunable from source/config/cfg_synth.yml.

  photometric.py   colour / sharpness effects (blur, noise, JPEG, brightness, contrast ...): never move pixels
  geometric.py     position effects (rotation, perspective, scaling, random crop, elastic): move pixels, and carry points along
  presets.py       the noise_level presets off / mild / medium / heavy
  pipeline.py      reads the settings, builds the Pipeline, applies it, validates it

Used by source/core/gen_synthetic.py:  build_pipeline(cfg, stage).apply(...)
"""
from source.core.augmentations.pipeline import (  # noqa: F401
    CUSTOM,
    LEVELS,
    ORDER,
    PRESETS,
    Pipeline,
    build_pipeline,
    describe_all,
    validate_augmentations,
)
