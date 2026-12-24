"""Engine-agnostic OCR result schema (version 1.0). Keep this format stable.

The same JSON is meant to be written by other OCR systems later so they can be compared on one test set.
Nothing in this module depends on PaddleOCR.

Per-image file  <name>.json
{
  "schema_version": "1.0",
  "engine": "paddleocr-finetuned",
  "image": "sub/dir/page1.png",       path relative to the input folder, forward slashes
  "image_width": 1200,
  "image_height": 800,
  "error": null,                      a message string if this image failed, otherwise null
  "items": [                          text lines in reading order (see order_items)
    {
      "box": [[x, y], [x, y], [x, y], [x, y]],   polygon, points as the engine returned them, pixels
      "bbox": [x_min, y_min, x_max, y_max],      axis-aligned box derived from "box"
      "text": "recognized text",                 raw engine output, no normalization applied
      "confidence": 0.9876                       recognition score in [0, 1], or null if the engine has none
    }
  ]
}

Combined file  predictions.json
{ "schema_version": "1.0", "engine": "...", "settings": {...}, "num_images": N, "images": [ <per-image objects> ] }
"""
import json
from pathlib import Path
from statistics import median

from source.constants.ocr_constants import SCHEMA_VERSION


def _num(v):
    return round(float(v), 1)


def make_item(box, text, confidence):
    """Build one result item. `box` is a polygon [[x, y], ...]; `confidence` may be None."""
    pts = [[_num(p[0]), _num(p[1])] for p in box]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return {
        "box": pts,
        "bbox": [min(xs), min(ys), max(xs), max(ys)],
        "text": str(text),
        "confidence": None if confidence is None else round(float(confidence), 4),
    }


def order_items(items):
    """Reading order: group into rows by vertical centre, rows top to bottom, left to right inside a row.

    A new row starts when the vertical centre is more than half the median box height below the row's first
    box. Deterministic for identical input, so results of different engines can be aligned.
    """
    if len(items) < 2:
        return list(items)
    heights = [max(1.0, it["bbox"][3] - it["bbox"][1]) for it in items]
    tol = 0.5 * median(heights)
    by_y = sorted(items, key=lambda it: ((it["bbox"][1] + it["bbox"][3]) / 2, it["bbox"][0]))
    rows, row_ref = [], None
    for it in by_y:
        yc = (it["bbox"][1] + it["bbox"][3]) / 2
        if row_ref is None or yc - row_ref > tol:
            rows.append([])
            row_ref = yc
        rows[-1].append(it)
    return [it for row in rows for it in sorted(row, key=lambda it: it["bbox"][0])]


def make_record(image_rel, width, height, items, engine, error=None):
    return {
        "schema_version": SCHEMA_VERSION,
        "engine": engine,
        "image": image_rel,
        "image_width": width,
        "image_height": height,
        "error": error,
        "items": order_items(items),
    }


def make_combined(records, engine, settings):
    return {
        "schema_version": SCHEMA_VERSION,
        "engine": engine,
        "settings": settings,
        "num_images": len(records),
        "images": records,
    }


def validate_record(rec):
    """Return a list of human-readable problems (empty list = valid)."""
    problems = []
    if rec.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version must be {SCHEMA_VERSION!r}")
    for key, typ in (("engine", str), ("image", str)):
        if not isinstance(rec.get(key), typ):
            problems.append(f"'{key}' must be {typ.__name__}")
    for key in ("image_width", "image_height"):
        v = rec.get(key)
        if v is not None and not isinstance(v, int):
            problems.append(f"'{key}' must be int or null")
    if rec.get("error") is not None and not isinstance(rec["error"], str):
        problems.append("'error' must be a string or null")
    items = rec.get("items")
    if not isinstance(items, list):
        return problems + ["'items' must be a list"]
    for i, it in enumerate(items):
        box = it.get("box")
        if not (isinstance(box, list) and len(box) >= 3 and all(isinstance(p, list) and len(p) == 2 for p in box)):
            problems.append(f"items[{i}].box must be a polygon [[x, y], ...] with >= 3 points")
        bb = it.get("bbox")
        if not (isinstance(bb, list) and len(bb) == 4):
            problems.append(f"items[{i}].bbox must be [x_min, y_min, x_max, y_max]")
        if not isinstance(it.get("text"), str):
            problems.append(f"items[{i}].text must be a string")
        c = it.get("confidence")
        if c is not None and not (isinstance(c, (int, float)) and 0.0 <= c <= 1.0):
            problems.append(f"items[{i}].confidence must be null or within [0, 1]")
    return problems


def _dump(obj, level=0):
    """Indented JSON where every result item (and any list of plain values) stays on ONE line.

    A structural walk, not a regex, so text that happens to contain brackets is never touched.
    """
    pad = "  " * level
    if isinstance(obj, dict) and "box" in obj and "bbox" in obj:  # one result item
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        parts = [f"{pad}  {json.dumps(k, ensure_ascii=False)}: {_dump(v, level + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(parts) + f"\n{pad}}}"
    if isinstance(obj, list):
        if not obj:
            return "[]"
        if not any(isinstance(x, (dict, list)) for x in obj):
            return json.dumps(obj, ensure_ascii=False)
        return "[\n" + ",\n".join(f"{pad}  {_dump(x, level + 1)}" for x in obj) + f"\n{pad}]"
    return json.dumps(obj, ensure_ascii=False)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _dump(obj) + "\n"
    assert json.loads(text) == obj, "internal error: compact serializer changed the data"
    path.write_text(text, encoding="utf-8")
