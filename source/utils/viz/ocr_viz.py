"""Draw OCR results (schema items) on an image with Pillow. Optional; used by --visualize."""
from PIL import Image, ImageDraw, ImageFont, features

_warned = set()


def _warn_once(key, message):
    if key not in _warned:
        _warned.add(key)
        print(f"WARNING: {message}")


def load_font(font_path, size):
    """Return a font for drawing recognized text, or None if no font was given / it cannot be loaded.

    Bengali conjuncts need complex text layout. Pillow does that only when built with libraqm; without it
    the glyphs are drawn one by one and conjuncts will look wrong (the JSON text is unaffected).
    """
    if not font_path:
        _warn_once("nofont", "no --font given: drawing boxes and index numbers only (Bengali text needs a Bengali font)")
        return None
    try:
        if features.check("raqm"):
            return ImageFont.truetype(font_path, size, layout_engine=ImageFont.Layout.RAQM)
        _warn_once("noraqm", "Pillow was built without libraqm: Bengali conjuncts may be drawn incorrectly in the visualization")
        return ImageFont.truetype(font_path, size)
    except Exception as e:  # unreadable font file
        _warn_once("badfont", f"cannot load font {font_path}: {e}")
        return None


def _index_font(size):
    """Font for the box numbers. size=None is Pillow's small built-in bitmap font (the historical look)."""
    if not size:
        return ImageFont.load_default()
    try:
        return ImageFont.load_default(size=size)  # scalable built-in font, Pillow >= 10.1 with FreeType
    except Exception:
        return ImageFont.load_default()


def draw_items(image, items, font_path=None, font_size=18, draw_text=True, index_size=None, index_badge=False):
    """Return a copy of `image` with every item's polygon, its index and (if a font is available) its text.

    draw_text=False draws boxes and numbers only and never loads a font; the caller then shows the text elsewhere,
    matched by the number. index_size sets the number's height in pixels and index_badge puts it on a filled red label
    above the box (inside the box when there is no room above), so it stays readable on a large page.
    """
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    text_font = load_font(font_path, font_size) if draw_text else None
    index_font = _index_font(index_size)
    for i, it in enumerate(items):
        pts = [tuple(p) for p in it["box"]]
        draw.line(pts + [pts[0]], fill=(0, 170, 0), width=2)
        x0, y0 = it["bbox"][0], it["bbox"][1]
        if index_badge:
            left, top, right, bottom = draw.textbbox((0, 0), str(i), font=index_font)
            w, h, pad = right - left, bottom - top, 2
            ty = y0 - h - 2 * pad if y0 - h - 2 * pad >= 0 else y0 + pad  # above the box if it fits, else just inside
            draw.rectangle((x0, ty - pad, x0 + w + 2 * pad, ty + h + pad), fill=(220, 0, 0))
            draw.text((x0 + pad - left, ty - top), str(i), fill=(255, 255, 255), font=index_font)
        else:
            draw.text((x0 + 2, y0 + 2), str(i), fill=(220, 0, 0), font=index_font)
        if text_font is not None and it["text"]:
            label = it["text"]
            left, top, right, bottom = draw.textbbox((x0, max(0, y0 - font_size - 4)), label, font=text_font)
            draw.rectangle((left - 1, top - 1, right + 1, bottom + 1), fill=(255, 255, 255))
            draw.text((left, top), label, fill=(0, 0, 200), font=text_font)
    return canvas


BOX_COLORS = [(0, 150, 0), (210, 0, 0), (0, 0, 220), (210, 120, 0), (150, 0, 170), (0, 150, 170)]
IGNORE_COLOR = (0, 120, 255)


def draw_boxes(image, polys, groups=None, ignore=(), max_side=None):
    """Return a copy of `image` with every polygon drawn. `groups[i]` (e.g. the text line of word i) picks the colour so that
    words of one line share a colour; indexes in `ignore` are drawn in blue. With `max_side` the picture is shrunk first
    (boxes scaled with it) so that a large page does not produce a huge file. Pillow only."""
    canvas = image.convert("RGB")
    scale = 1.0
    if max_side and max(canvas.size) > max_side:
        scale = max_side / max(canvas.size)
        canvas = canvas.resize((max(1, round(canvas.width * scale)), max(1, round(canvas.height * scale))), Image.LANCZOS)
    draw = ImageDraw.Draw(canvas)
    ignore = set(ignore)
    for i, poly in enumerate(polys):
        pts = [(x * scale, y * scale) for x, y in poly]
        color = IGNORE_COLOR if i in ignore else BOX_COLORS[(groups[i] if groups else 0) % len(BOX_COLORS)]
        draw.line(pts + [pts[0]], fill=color, width=2)
    return canvas
