"""Request/response models of the model-testing API (Pydantic). The item/record layout is the project's
inference schema 1.0 (source/core/tools/schema/ocr_schema.py); this file only describes it for FastAPI."""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class ModelInfo(BaseModel):
    id: str                  # what a client sends back, e.g. "run:rec" or "pretrained:PP-OCRv5_mobile_det_infer"
    kind: str                # "det" or "rec"
    model_name: str          # Global.model_name from the model's inference.yml
    source: str              # "custom" (ModelSpec in engine.py), "run" (source/models/<run>/inference), "pretrained" or "extra"
    folder: str              # short name, for display only
    available: bool = True   # False: listed so the reason is visible, but it cannot be selected
    problem: Optional[str] = None  # why it is not available (missing file, wrong kind, ...)


class ModelList(BaseModel):
    det: List[ModelInfo]
    rec: List[ModelInfo]


class Health(BaseModel):
    status: str
    paddleocr_installed: bool
    default_device: str
    viz_font: Optional[str]  # font used to draw recognized text on the returned picture (None = boxes and numbers only)
    max_upload_mb: int
    default_text_form: str   # text_form used when a request sends none (labels.nukta_form of cfg_train.yml)


class OcrItem(BaseModel):
    box: List[List[float]]   # polygon [[x, y], ...]
    bbox: List[float]        # [x0, y0, x1, y1]
    text: str
    confidence: Optional[float]


class OcrResponse(BaseModel):
    schema_version: str
    engine: str
    image: str
    image_width: Optional[int]
    image_height: Optional[int]
    error: Optional[str]
    items: List[OcrItem]
    det_model: str
    rec_model: str
    device: str
    timing_ms: float
    settings: Dict[str, Any]  # the detector / recognizer / processing values this run used (shapes as [C, H, W])
    text_form: str           # how the item texts were processed: "nfc", "precomposed" or "raw" (see processing.py)
    visualization_png_base64: Optional[str]


class LineResponse(BaseModel):
    text: str
    confidence: Optional[float]
    rec_model: str
    device: str
    timing_ms: float
    text_form: str           # how `text` was processed: "nfc", "precomposed" or "raw" (CER/WER always compare normalized texts)
    expected: Optional[str] # the reference text after the project's label normalization (only if one was sent)
    cer: Optional[float]     # character errors / reference characters, over code points
    wer: Optional[float]     # word errors / reference words
