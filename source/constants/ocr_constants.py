"""Predefined values used by the OCR training, evaluation and inference code of this project.

Label and dictionary constants live in shared_constants.py (an identical copy exists in the Synthetic_data project) and are
re-exported here so that `from source.constants.ocr_constants import ...` keeps working everywhere.

Values marked [verified in source] were read from PaddleOCR v3.7.0 code; none of them was confirmed by a run.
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

RECOMMENDED_PADDLEOCR_TAG = "v3.7.0"

# --- detection ---------------------------------------------------------------------------------
# DetResizeForTest default max_side_limit. [verified in source]
DET_MAX_SIDE_LIMIT = 4000

# --- checkpoints / training wrappers -----------------------------------------------------------
CKPT_SUFFIXES = (".pdparams", ".pdopt", ".states")

# probe_batch_size.py: candidate batch sizes (ascending) and OOM detection
PROBE_CANDIDATES = {
    "det": [2, 4, 6, 8, 12, 16, 24, 32],
    "rec": [16, 32, 48, 64, 96, 128, 192, 256],
}
OOM_REGEX = r"out of memory|ResourceExhausted|cudaErrorMemoryAllocation|CUDA error.{0,40}memory|\bOOM\b"
TRAIN_LOG_MARKER = "global_step"  # PaddleOCR logs "epoch: [1/3], global_step: N, ..." for each logged step

# --- inference output schema -------------------------------------------------------------------
SCHEMA_VERSION = "1.0"
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
DEFAULT_DET_MODEL_NAME = "PP-OCRv5_mobile_det"  # Global.model_name of the det template
DEFAULT_REC_MODEL_NAME = "PP-OCRv5_mobile_rec"  # Global.model_name of the rec template

# --- data exchanged with the Synthetic_data project --------------------------------------------
MANIFEST_NAME = "manifest.json"  # written by Synthetic_data/source/core/gen_synthetic.py, read by check_data.py
MANIFEST_SCHEMA = 1
