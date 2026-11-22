"""Predefined values used by the synthetic data generator.

Label and dictionary constants live in shared_constants.py (an identical copy exists in the Paddle_OCR project) and are
re-exported here so that `from source.constants.ocr_constants import ...` works for every module.
"""
from source.constants.shared_constants import (  # noqa: F401  (re-exported)
    BENGALI_BLOCK,
    BENGALI_DIGITS,
    CTC_STEPS,
    DEFAULT_PUNCT,
    DET_IGNORE_TEXTS,
    DET_MIN_TEXT_SIZE,
    EXTRA_PUNCTUATION,
    HASANTA,
    INVISIBLE_DROP,
    NUKTA,
    NUKTA_BASES,
    PRECOMPOSED_NUKTA,
    PUNCT_OPENING,
    PUNCT_STRIP,
    ZWJ,
    ZWNJ,
)

GENERATOR_VERSION = "2.0"       # bump when the generator's output for the same config and seed changes
MANIFEST_NAME = "manifest.json"  # written next to the label files of every run, read by Paddle_OCR's check_data.py
MANIFEST_SCHEMA = 1

FONT_EXTENSIONS = (".ttf", ".otf")  # .ttc collections are ignored on purpose (only face 0 would be usable)
# OpenType script tags that Bengali shaping tables are registered under (new "bng2" and legacy "beng").
GSUB_BENGALI_TAGS = ("bng2", "beng")
SYNTH_REC_IMAGE_EXT = ".png"   # lossless crops
SYNTH_DET_IMAGE_EXT = ".jpg"   # pages are large; JPEG also adds realistic compression artefacts
SYNTH_TEXT_KINDS = ("bengali", "english", "mixed", "numeric", "graphemes")
SYNTH_UNITS = ("line", "word")
SYNTH_PUNCT_POLICIES = ("split", "attach")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
