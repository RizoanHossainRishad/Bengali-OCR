"""HTTP client for the model-testing API (source/adapters/api/main.py). The Streamlit page uses this and nothing
else to reach the models, so the UI never imports Paddle. Needs only `requests`."""
import base64
from typing import Optional
from urllib.parse import urlsplit

import requests

DEFAULT_API_URL = "http://127.0.0.1:8000"
QUICK_TIMEOUT = 5      # health / models
INFER_TIMEOUT = 180    # the first call of a model pair loads it (seconds), later calls take well under a second


class ApiError(Exception):
    """The API answered with an error, or could not be reached. str(e) is safe to show to a user."""


def _origin(url):
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}" if parts.netloc else url


def _detail(response):
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        return response.text[:300]
    if isinstance(detail, list):  # FastAPI validation errors: [{"loc": [...], "msg": "..."}]
        return "; ".join(f"{'.'.join(str(x) for x in d.get('loc', [])[1:])}: {d.get('msg', '')}" for d in detail)
    return str(detail)


def _request(method, url, timeout, **kwargs):
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.ConnectionError as e:
        raise ApiError(f"cannot reach the API at {_origin(url)}. Start it with: "
                       r".venv\Scripts\python.exe -m source.adapters.api.main") from e
    except requests.Timeout as e:
        raise ApiError(f"the API at {_origin(url)} did not answer within {timeout} s") from e
    if response.status_code != 200:
        raise ApiError(f"API error {response.status_code}: {_detail(response)}")
    return response.json()


def health(api_url):
    return _request("GET", f"{api_url.rstrip('/')}/health", QUICK_TIMEOUT)


def list_models(api_url):
    """{"det": [{id, kind, model_name, source, folder}], "rec": [...]}"""
    return _request("GET", f"{api_url.rstrip('/')}/models", QUICK_TIMEOUT)


def _form(**fields):
    """Drop None values and turn the rest into the strings a multipart form carries."""
    return {k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in fields.items() if v is not None}


def ocr_page(api_url, image_bytes, filename, det_model, rec_model, device=None, limit_side_len=None, limit_type=None,
             det_thresh=None, det_box_thresh=None, unclip_ratio=None, rec_score_thresh=0.0, visualize=True,
             draw_text=False, text_form=None, drop_empty_lines=False, det_input_height=None,
             det_input_width=None, rec_input_height=None, rec_input_width=None, rec_batch_size=None):
    """Full page. Returns the API's JSON; `picture_png` (bytes or None) is decoded from the base64 field.
    The picture has numbered boxes only; draw_text=True also draws the recognized text on it.
    text_form: "nfc", "precomposed" or "raw" (None = the API's default, see processing.py)."""
    data = _form(det_model=det_model, rec_model=rec_model, device=device, limit_side_len=limit_side_len,
                 limit_type=limit_type, det_thresh=det_thresh, det_box_thresh=det_box_thresh,
                 unclip_ratio=unclip_ratio, rec_score_thresh=rec_score_thresh, visualize=visualize,
                 draw_text=draw_text, text_form=text_form, drop_empty_lines=drop_empty_lines,
                 det_input_height=det_input_height, det_input_width=det_input_width, rec_input_height=rec_input_height,
                 rec_input_width=rec_input_width, rec_batch_size=rec_batch_size)
    result = _request("POST", f"{api_url.rstrip('/')}/ocr", INFER_TIMEOUT,
                      files={"file": (filename, image_bytes)}, data=data)
    b64: Optional[str] = result.pop("visualization_png_base64", None)
    result["picture_png"] = base64.b64decode(b64) if b64 else None
    return result


def recognize_line(api_url, image_bytes, filename, rec_model, device=None, expected=None, text_form=None, rec_input_height=None,
                   rec_input_width=None):
    """One cropped line, recognizer only. With `expected` the result also holds cer and wer."""
    data = _form(rec_model=rec_model, device=device, expected=expected if expected and expected.strip() else None,
                 text_form=text_form, rec_input_height=rec_input_height, rec_input_width=rec_input_width)
    return _request("POST", f"{api_url.rstrip('/')}/recognize", INFER_TIMEOUT,
                    files={"file": (filename, image_bytes)}, data=data)
