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


def draw_items(image, items, font_path=None, font_size=18):
    """Return a copy of `image` with every item's polygon, its index and (if a font is available) its text."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    text_font = load_font(font_path, font_size)
    index_font = ImageFont.load_default()
    for i, it in enumerate(items):
        pts = [tuple(p) for p in it["box"]]
        draw.line(pts + [pts[0]], fill=(0, 170, 0), width=2)
        x0, y0 = it["bbox"][0], it["bbox"][1]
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
