"""Detection labels and polygon geometry, with no PaddlePaddle, shapely or OpenCV (numpy-free pure Python).

Label file format (PaddleOCR detection training, the same file the Synthetic_data generator writes):
    <image path><TAB>[{"transcription": "text or ###", "points": [[x, y], [x, y], [x, y], [x, y]]}, ...]
"###" and "*" mean "ignore this region" (DetLabelEncode). The image path is relative to paths.data_dir.

Geometry is in image coordinates (y grows downwards). A polygon with a POSITIVE shoelace sum runs clockwise on screen; the
canonical order of a 4-point box is clockwise starting at the top-left corner.

Intersection area uses Sutherland-Hodgman clipping, exact when at least one polygon is convex (every box a detector or
a labelling tool produces normally is). When BOTH are concave the clip polygon is replaced by its convex hull and the
result is flagged `approximate`, so callers can count how often that happened.
"""
import json
import math

from source.constants.ocr_constants import DET_IGNORE_TEXTS

EPS = 1e-9


class LabelError(ValueError):
    """A label line or box that cannot be used; the message says why."""


# ------------------------------------------------------------------------------------------------ geometry
def signed_area(pts):
    """Shoelace sum / 2. Positive = clockwise on screen (y down)."""
    n = len(pts)
    return 0.5 * sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))


def area(pts):
    return abs(signed_area(pts))


def bbox(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def is_convex(pts):
    n = len(pts)
    signs = {(_cross(pts[i], pts[(i + 1) % n], pts[(i + 2) % n]) > EPS) - (_cross(pts[i], pts[(i + 1) % n], pts[(i + 2) % n]) < -EPS)
             for i in range(n)}
    signs.discard(0)
    return len(signs) <= 1


def _segments_cross(a, b, c, d):
    """True when open segments ab and cd properly cross (touching ends do not count)."""
    d1, d2, d3, d4 = _cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b)
    return ((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS)) and ((d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS))


def is_simple(pts):
    """No two non-adjacent edges cross (a 'bow-tie' quad is not simple)."""
    n = len(pts)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # adjacent through the closing edge
            if _segments_cross(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]):
                return False
    return True


def convex_hull(pts):
    pts = sorted(set((float(x), float(y)) for x, y in pts))
    if len(pts) <= 2:
        return pts
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _clockwise(pts):
    return list(pts) if signed_area(pts) >= 0 else list(reversed(pts))


def _clip(subject, clip):
    """Sutherland-Hodgman: `subject` clipped by the CONVEX polygon `clip`; both clockwise on screen (positive area)."""
    out = [tuple(p) for p in subject]
    n = len(clip)
    for i in range(n):
        a, b = clip[i], clip[(i + 1) % n]
        inside = lambda p: _cross(a, b, p) >= -EPS
        src, out = out, []
        if not src:
            break
        prev = src[-1]
        for cur in src:
            if inside(cur):
                if not inside(prev):
                    out.append(_line_hit(prev, cur, a, b))
                out.append(tuple(cur))
            elif inside(prev):
                out.append(_line_hit(prev, cur, a, b))
            prev = cur
    return out


def _line_hit(p, q, a, b):
    """Point where line pq meets line ab."""
    x1, y1, x2, y2, x3, y3, x4, y4 = p[0], p[1], q[0], q[1], a[0], a[1], b[0], b[1]
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < EPS:
        return (float(x2), float(y2))
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def intersection_area(a, b):
    """(area of overlap, approximate flag). See the module docstring."""
    ax0, ay0, ax1, ay1 = bbox(a)
    bx0, by0, bx1, by1 = bbox(b)
    if ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0:
        return 0.0, False
    a, b = _clockwise(a), _clockwise(b)
    approx = False
    if is_convex(b):
        clip, subject = b, a
    elif is_convex(a):
        clip, subject = a, b
    else:
        clip, subject, approx = _clockwise(convex_hull(b)), a, True
    inter = _clip(subject, clip)
    return (area(inter) if len(inter) >= 3 else 0.0), approx


def iou(a, b):
    """(intersection over union, approximate flag)."""
    inter, approx = intersection_area(a, b)
    union = area(a) + area(b) - inter
    return (inter / union if union > EPS else 0.0), approx


def order_clockwise(pts):
    """Canonical order of a polygon. 4 points: sorted clockwise around the centroid, starting at the point nearest the
    top-left corner (smallest x + y, as in PaddleOCR's DetLabelEncode.order_points_clockwise), which also un-crosses a
    bow-tie. More points: order kept, only reversed if it ran counter-clockwise."""
    pts = [(float(x), float(y)) for x, y in pts]
    if len(pts) == 4:
        cx, cy = sum(p[0] for p in pts) / 4, sum(p[1] for p in pts) / 4
        pts = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))  # y down: increasing angle = clockwise on screen
        start = min(range(4), key=lambda i: (pts[i][0] + pts[i][1], pts[i][1]))
        return pts[start:] + pts[:start]
    return _clockwise(pts)


# ------------------------------------------------------------------------------------------------ label files
def parse_points(points):
    """[[x, y], ...] -> list of float pairs. Raises LabelError on anything else (NaN and infinity included)."""
    if not isinstance(points, list) or len(points) < 3:
        raise LabelError("'points' must be a list of at least 3 [x, y] pairs")
    out = []
    for q in points:
        try:
            x, y = float(q[0]), float(q[1])
            if len(q) != 2 or not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError
        except (TypeError, ValueError, IndexError):
            raise LabelError(f"bad point {q!r}") from None
        out.append((x, y))
    return out


def parse_label_line(line, check_boxes=True):
    """'<path><TAB><json list>' -> (path, [{"points": [(x, y), ...], "text": str, "ignore": bool, "raw": dict}, ...]).
    Raises LabelError. Only the first tab splits the line, as in PaddleOCR's SimpleDataSet. With check_boxes=False the boxes
    are returned as {"raw": item} without looking inside, so that a caller can judge each box on its own."""
    if "\t" not in line:
        raise LabelError("no tab between the image path and the JSON")
    rel, js = line.split("\t", 1)
    rel = rel.strip().replace("\\", "/")
    if not rel:
        raise LabelError("empty image path")
    try:
        items = json.loads(js)
    except ValueError as e:
        raise LabelError(f"the label is not valid JSON ({e})") from None
    if not isinstance(items, list):
        raise LabelError("the label JSON is not a list")
    if not check_boxes:
        return rel, [{"raw": it} for it in items]
    boxes = []
    for i, it in enumerate(items):
        if not isinstance(it, dict) or "points" not in it:
            raise LabelError(f"box {i} has no 'points'")
        text = str(it.get("transcription", ""))
        boxes.append({"points": parse_points(it["points"]), "text": text, "ignore": text in DET_IGNORE_TEXTS, "raw": it})
    return rel, boxes


def read_det_labels(path):
    """{image path: [box, ...]} from a detection label file. Raises LabelError with file:line on the first bad line."""
    labels = {}
    with open(path, "r", encoding="utf-8") as f:
        for no, line in enumerate(f, 1):
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            try:
                rel, boxes = parse_label_line(line)
            except LabelError as e:
                raise LabelError(f"{path}:{no}: {e}") from None
            if rel in labels:
                raise LabelError(f"{path}:{no}: duplicate image {rel!r}")
            labels[rel] = boxes
    return labels


def format_label_line(rel, boxes):
    """boxes: [{"points": [(x, y), ...], "text": str}] -> one label line (coordinates rounded to 1 decimal, no '.0')."""
    fmt = lambda v: int(v) if float(v).is_integer() else round(float(v), 1)
    items = [{"transcription": b["text"], "points": [[fmt(x), fmt(y)] for x, y in b["points"]]} for b in boxes]
    return rel + "\t" + json.dumps(items, ensure_ascii=False)


# ------------------------------------------------------------------------------------------------ matching image keys
def align_keys(wanted, available):
    """Map every key of `wanted` to a key of `available`: exact match first, otherwise a UNIQUE path-suffix match
    ('images/1.png' against 'synthetic/run/images/1.png'). Returns (mapping, unmatched wanted keys, ambiguous keys)."""
    mapping, missing, ambiguous = {}, [], []
    avail = list(available)
    for k in wanted:
        if k in available:
            mapping[k] = k
            continue
        cands = [a for a in avail if a.endswith("/" + k) or k.endswith("/" + a)]
        if len(cands) == 1:
            mapping[k] = cands[0]
        elif cands:
            ambiguous.append(k)
        else:
            missing.append(k)
    return mapping, missing, ambiguous
