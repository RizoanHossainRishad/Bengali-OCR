"""Model-testing API: upload an image, get the text the fine-tuned (or official) models read from it.

Run from the project root:
    .venv\\Scripts\\python.exe -m source.adapters.api.main            # http://127.0.0.1:8000  (docs at /docs)
    .venv\\Scripts\\python.exe -m uvicorn source.adapters.api.main:app --port 8000

Endpoints
    GET  /health      is the API up, is paddleocr installed, which font draws the text
    GET  /models      exported detection and recognition models that were found (ids to send back)
    POST /ocr         full page: detector + recognizer, schema-1.0 items in reading order, optional picture
    POST /recognize   one cropped text line: recognizer only; with `expected` it also returns CER and WER

Safety: no authentication, so it listens on 127.0.0.1 only unless OCR_API_HOST says otherwise; do not expose it.
Clients pick models by id, never by path. Uploads are capped (size and pixels), decoded with Pillow and re-encoded
to a temp PNG that is deleted afterwards. The locked test split must not be used here (see CLAUDE.md).
Your own models (checkpoint .pdparams/.pdopt, config, dictionary, exported folders) are declared in engine.py,
CUSTOM_MODELS and SETTINGS; restart the API after editing it.
Recognized text is normalized by processing.py before it is returned (text_form: nfc | precomposed | raw).
Environment: OCR_API_HOST, OCR_API_PORT, OCR_DEFAULT_DEVICE (default gpu:0), OCR_VIZ_FONT, OCR_EXTRA_MODEL_ROOTS.
"""
import base64
import contextlib
import importlib.util
import io
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Annotated, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from source.adapters.api.engine import HUB, ExportError, discover_models, find_viz_font
from source.adapters.api.processing import FORM_PATTERN, process_text, resolve_form
from source.adapters.api.schemas import Health, LineResponse, ModelList, ModelInfo, OcrResponse
from source.core.tools.schema.ocr_schema import make_item, make_record
from source.utils.common import load_master
from source.utils.text.text_metrics import char_errors, word_errors
from source.utils.text.unicode_text import normalize_label

MAX_UPLOAD_MB = 20
MAX_PIXELS = 40_000_000
DEVICE_PATTERN = r"^(cpu|gpu(:\d+)?)$"
DEFAULT_DEVICE = os.environ.get("OCR_DEFAULT_DEVICE", "gpu:0")

log = logging.getLogger("ocr_api")
app = FastAPI(title="Paddle_OCR model testing API", version="1.0")
MASTER = load_master()


def viz_index_size(size):
    """Height in pixels of the box numbers on the returned picture: 1/40 of the width, between 14 and 72. The UI shows the
    picture in a column about a third of the screen wide, so the number must scale with the image or it shrinks to dots."""
    return max(14, min(72, round(size[0] / 40)))


def _shape(height, width, what, multiple=1):
    """(3, height, width) for a fixed input size, None when neither is given. Both or neither: half a shape is an error."""
    if height is None and width is None:
        return None
    if height is None or width is None:
        raise HTTPException(422, f"{what}: send both height and width, or neither")
    if height % multiple or width % multiple:
        raise HTTPException(422, f"{what}: height and width must be multiples of {multiple}")
    return (3, height, width)


def _models():
    return discover_models(MASTER)


def _pick(models, model_id, kind):
    entry = models.get(model_id)
    if entry is None:
        raise HTTPException(404, f"unknown model id {model_id!r}; GET /models lists what exists. "
                                 "Export a trained run first with source/adapters/paddleocr/export_model.sh.")
    if not entry.available:
        raise HTTPException(422, f"model {model_id!r} cannot be used: {entry.problem}")
    if entry.kind != kind:
        raise HTTPException(422, f"model {model_id!r} is a {entry.kind} model, a {kind} model is needed here")
    return entry


def _load_upload(upload):
    data = upload.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if not data:
        raise HTTPException(400, "the uploaded file is empty")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"file is larger than {MAX_UPLOAD_MB} MB")
    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height > MAX_PIXELS:  # checked before decoding: the header is enough
            raise HTTPException(422, f"image has more than {MAX_PIXELS // 1_000_000} megapixels")
        im.load()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise HTTPException(415, f"not a readable image: {type(e).__name__}") from e
    return ImageOps.exif_transpose(im).convert("RGB")


@contextlib.contextmanager
def _temp_png(im):
    """Write the image to a temp PNG for the engine (it takes a path) and always delete it."""
    fd, name = tempfile.mkstemp(suffix=".png", prefix="ocr_api_")
    os.close(fd)
    try:
        im.save(name)
        yield Path(name)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(name)


def _timed_inference(fn):
    """Run fn() holding the engine lock; map missing-paddleocr and engine failures to HTTP errors."""
    start = time.perf_counter()
    try:
        with HUB.lock:
            result = fn()
    except SystemExit as e:  # raised by the engines when paddleocr is not importable
        raise HTTPException(503, str(e) or "paddleocr is not installed") from e
    except ExportError as e:  # a checkpoint spec could not be exported on first use
        log.error("%s", e)
        raise HTTPException(500, f"model export failed: {e}") from e
    except HTTPException:
        raise
    except Exception as e:
        log.exception("inference failed")
        raise HTTPException(500, f"inference failed: {type(e).__name__}: {e}") from e
    return result, round((time.perf_counter() - start) * 1000, 1)


@app.get("/health", response_model=Health)
def health():
    return Health(status="ok", paddleocr_installed=importlib.util.find_spec("paddleocr") is not None,
                  default_device=DEFAULT_DEVICE, viz_font=find_viz_font(), max_upload_mb=MAX_UPLOAD_MB,
                  default_text_form=resolve_form(None, MASTER))


@app.get("/models", response_model=ModelList)
def models():
    entries = [ModelInfo(id=e.id, kind=e.kind, model_name=e.model_name, source=e.source, folder=e.label,
                         available=e.available, problem=e.problem) for e in _models().values()]
    return ModelList(det=[e for e in entries if e.kind == "det"], rec=[e for e in entries if e.kind == "rec"])


@app.post("/ocr", response_model=OcrResponse)
def ocr(
    file: Annotated[UploadFile, File(description="page image (png, jpg, bmp, tif, webp)")],
    det_model: Annotated[str, Form()],
    rec_model: Annotated[str, Form()],
    device: Annotated[str, Form(pattern=DEVICE_PATTERN)] = DEFAULT_DEVICE,
    limit_side_len: Annotated[Optional[int], Form(ge=32, le=4096)] = None,
    limit_type: Annotated[Optional[str], Form(pattern="^(min|max)$")] = None,
    det_thresh: Annotated[Optional[float], Form(ge=0.0, le=1.0)] = None,
    det_box_thresh: Annotated[Optional[float], Form(ge=0.0, le=1.0)] = None,
    unclip_ratio: Annotated[Optional[float], Form(gt=0.0, le=5.0)] = None,
    rec_score_thresh: Annotated[float, Form(ge=0.0, le=1.0)] = 0.0,
    visualize: Annotated[bool, Form()] = True,
    draw_text: Annotated[bool, Form(description="also draw the recognized text on the picture (default: boxes and numbers only)")] = False,
    text_form: Annotated[Optional[str], Form(pattern=FORM_PATTERN, description="nfc | precomposed | raw; default: labels.nukta_form")] = None,
    drop_empty_lines: Annotated[bool, Form(description="drop lines whose text is empty after text_form processing")] = False,
    det_input_height: Annotated[Optional[int], Form(ge=32, le=4096, description="detector: resize EVERY page to this fixed size (with det_input_width, multiples of 32)")] = None,
    det_input_width: Annotated[Optional[int], Form(ge=32, le=4096)] = None,
    rec_input_height: Annotated[Optional[int], Form(ge=16, le=160, description="recognizer: resize EVERY line crop to this fixed size (with rec_input_width)")] = None,
    rec_input_width: Annotated[Optional[int], Form(ge=16, le=2048)] = None,
    rec_batch_size: Annotated[Optional[int], Form(ge=1, le=64, description="line crops recognized per batch (speed and memory only)")] = None,
):
    form = resolve_form(text_form, MASTER)
    det_shape = _shape(det_input_height, det_input_width, "detector input size", 32)
    rec_shape = _shape(rec_input_height, rec_input_width, "recognizer input size")
    models_now = _models()
    det, rec = _pick(models_now, det_model, "det"), _pick(models_now, rec_model, "rec")
    im = _load_upload(file)

    # same defaults as validation in cfg_train.yml, so a test here sees what the trainer's eval sees
    sd = MASTER["det"]
    det_params = {"text_det_limit_side_len": limit_side_len or int(sd["eval_limit_side_len"]),
                  "text_det_limit_type": limit_type or sd["eval_limit_type"]}
    for key, value in (("text_det_thresh", det_thresh), ("text_det_box_thresh", det_box_thresh),
                       ("text_det_unclip_ratio", unclip_ratio)):
        if value is not None:
            det_params[key] = value
    # engine-level (init) options of PaddleOCR; they are part of the engine cache key, so a change loads a fresh engine
    for key, value in (("text_det_input_shape", det_shape), ("text_rec_input_shape", rec_shape),
                       ("text_recognition_batch_size", rec_batch_size)):
        if value is not None:
            det_params[key] = value

    def run():
        engine = HUB.page_engine(det, rec, device, det_params)
        with _temp_png(im) as path:
            return engine(path)

    raw, ms = _timed_inference(run)
    items = [make_item(it["box"], process_text(it["text"], form), it["confidence"]) for it in raw
             if it["confidence"] is None or it["confidence"] >= rec_score_thresh]
    if drop_empty_lines:
        items = [it for it in items if it["text"].strip()]
    name = Path(file.filename or "upload.png").name
    record = make_record(name, im.width, im.height, items, f"paddleocr:{det.id}+{rec.id}")

    picture = None
    if visualize:
        from source.utils.viz.ocr_viz import draw_items  # Pillow only
        buf = io.BytesIO()
        draw_items(im, record["items"], font_path=find_viz_font() if draw_text else None, draw_text=draw_text,
                   index_size=viz_index_size(im.size), index_badge=True).save(buf, format="PNG")
        picture = base64.b64encode(buf.getvalue()).decode("ascii")
    return OcrResponse(**record, det_model=det.id, rec_model=rec.id, device=device, timing_ms=ms, text_form=form,
                       settings={**det_params, "rec_score_thresh": rec_score_thresh, "drop_empty_lines": drop_empty_lines},
                       visualization_png_base64=picture)


@app.post("/recognize", response_model=LineResponse)
def recognize(
    file: Annotated[UploadFile, File(description="ONE cropped text line")],
    rec_model: Annotated[str, Form()],
    device: Annotated[str, Form(pattern=DEVICE_PATTERN)] = DEFAULT_DEVICE,
    expected: Annotated[Optional[str], Form(max_length=2000)] = None,
    text_form: Annotated[Optional[str], Form(pattern=FORM_PATTERN, description="nfc | precomposed | raw; default: labels.nukta_form")] = None,
    rec_input_height: Annotated[Optional[int], Form(ge=16, le=160, description="resize the crop to this fixed size (with rec_input_width)")] = None,
    rec_input_width: Annotated[Optional[int], Form(ge=16, le=2048)] = None,
):
    form = resolve_form(text_form, MASTER)
    rec_shape = _shape(rec_input_height, rec_input_width, "recognizer input size")
    rec = _pick(_models(), rec_model, "rec")
    im = _load_upload(file)

    def run():
        engine = HUB.line_engine(rec, device, rec_shape)
        with _temp_png(im) as path:
            return engine(path)

    (text, score), ms = _timed_inference(run)
    ref = cer = wer = None
    if expected is not None and expected.strip():
        nukta = MASTER["labels"]["nukta_form"]  # CER/WER always compare normalized texts, whatever text_form was asked for
        ref, hyp = normalize_label(expected, nukta), normalize_label(text, nukta)
        if ref:
            cer = round(char_errors(ref, hyp)[0] / len(ref), 4)
            wer = round(word_errors(ref, hyp)[0] / max(1, len(ref.split())), 4)
    return LineResponse(text=process_text(text, form), confidence=None if score is None else round(score, 4),
                        rec_model=rec.id, device=device, timing_ms=ms, text_form=form, expected=ref, cer=cer, wer=wer)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("source.adapters.api.main:app", host=os.environ.get("OCR_API_HOST", "127.0.0.1"),
                port=int(os.environ.get("OCR_API_PORT", "8000")))
