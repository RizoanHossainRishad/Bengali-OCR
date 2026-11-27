"""Turn word (or line) boxes into page text: group boxes into lines, order them, join them with a punctuation policy.

Input items are schema-1.0 style dicts (see ocr_schema.py): {"box": [[x, y], ...], "text": "..."}; "bbox" is used when
"box" is missing. Nothing here depends on PaddleOCR or on how the boxes were produced.

How lines are found (works for rotated pages and blocks with different tilt):
  1. every box gets an angle from its longer edge (short boxes borrow the page's median angle, because the direction of
     a one-letter box is noise);
  2. two boxes are on the same line when their angles agree, and the offset between their centres PERPENDICULAR to the
     text direction is at most `line_tol` times their mean height;
  3. same-line is transitive (union-find), so a line is a connected group;
  4. inside a line, boxes are sorted along the text direction; lines are sorted top to bottom.

Known limits: columns closer together than `max_gap` mean heights are still joined into one line; reading order of
whole columns/blocks is plain top to bottom, not a layout analysis.
"""
import math
from statistics import median

import numpy as np

from source.constants.ocr_constants import DEFAULT_PUNCT, PUNCT_OPENING, PUNCT_STRIP

PUNCT_POLICIES = ("attach", "space")


def _edge_angle(v):
    ang = math.degrees(math.atan2(v[1], v[0]))
    if ang > 90:
        ang -= 180
    elif ang <= -90:
        ang += 180
    return ang


def _geometry(item):
    """(cx, cy, w, h, angle in degrees) of one item. The text direction is the edge of the box closest to horizontal
    (not the longer edge: a narrow, tall box such as a danda would otherwise look like text turned by 90 degrees)."""
    pts = item.get("box")
    if not pts and item.get("bbox"):
        x0, y0, x1, y1 = item["bbox"]
        pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    p = np.asarray(pts, dtype=float)
    e1, e2 = p[1] - p[0], p[2] - p[1]
    if abs(_edge_angle(e1)) <= abs(_edge_angle(e2)):
        base, other = e1, e2
    else:
        base, other = e2, e1
    c = p.mean(axis=0)
    return float(c[0]), float(c[1]), float(np.linalg.norm(base)), max(1.0, float(np.linalg.norm(other))), _edge_angle(base)


def group_lines(items, line_tol=0.5, max_angle_diff=15.0, max_gap=3.0):
    """Group items into text lines. Returns [[item index, ...], ...] with lines top to bottom, items left to right.

    line_tol    allowed perpendicular centre offset, as a fraction of the mean height of the two boxes
    max_gap     boxes whose horizontal gap exceeds this many mean heights are NOT linked, which keeps two
                columns or two side-by-side blocks apart. None disables the limit (default 3.0)
    """
    n = len(items)
    if n == 0:
        return []
    cx, cy, w, h, ang = (np.array(v) for v in zip(*[_geometry(it) for it in items]))
    reliable = w >= 2 * h
    page_angle = float(np.median(ang[reliable])) if reliable.any() else 0.0
    ang = np.where(reliable, ang, page_angle)

    mean_ang = np.radians((ang[:, None] + ang[None, :]) / 2)
    dx, dy = cx[None, :] - cx[:, None], cy[None, :] - cy[:, None]
    along = dx * np.cos(mean_ang) + dy * np.sin(mean_ang)
    perp = -dx * np.sin(mean_ang) + dy * np.cos(mean_ang)
    mean_h = (h[:, None] + h[None, :]) / 2
    # The tolerance is relative to the TALLER box: a quote mark or comma is small and sits above or below the line's
    # centre, so a tolerance based on its own height would never accept it.
    ref_h = np.maximum(h[:, None], h[None, :])
    linked = (np.abs(perp) <= line_tol * ref_h) & (np.abs(ang[:, None] - ang[None, :]) <= max_angle_diff)
    if max_gap is not None:
        gap = np.abs(along) - (w[:, None] + w[None, :]) / 2
        linked &= gap <= max_gap * mean_h

    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in zip(*np.nonzero(np.triu(linked, 1))):
        parent[find(int(i))] = find(int(j))
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    theta_page = math.radians(page_angle)
    lines = []
    for members in groups.values():
        theta = math.radians(float(np.mean(ang[members])))
        members.sort(key=lambda i: cx[i] * math.cos(theta) + cy[i] * math.sin(theta))
        lines.append(members)
    lines.sort(key=lambda m: float(np.mean([-cx[i] * math.sin(theta_page) + cy[i] * math.cos(theta_page) for i in m])))
    return lines


def _is_punct_only(text):
    return bool(text) and all(c in PUNCT_STRIP for c in text)


AMBIGUOUS_QUOTES = "\"'"  # straight quotes: the character alone does not say whether it opens or closes


def join_words(words, punct=DEFAULT_PUNCT, opening=None):
    """Join word strings into one line. attach: a closing mark (danda, comma ...) is glued to the previous word and an
    opening mark to the next one; space: plain single spaces.

    opening[i] (optional) says whether token i, if it is punctuation only, opens a phrase. Without it the character
    decides (PUNCT_OPENING); rebuild_page() fills it from the box gaps for straight quotes."""
    if punct not in PUNCT_POLICIES:
        raise ValueError(f"punct must be one of {PUNCT_POLICIES}")
    if punct == "space":
        return " ".join(words)
    is_open = [(opening[i] if opening is not None and opening[i] is not None else wd[:1] in PUNCT_OPENING)
               for i, wd in enumerate(words)]
    out, glue_next = "", False
    for i, wd in enumerate(words):
        only = _is_punct_only(wd)
        if i == 0 or glue_next or (only and not is_open[i]):
            out += wd
        else:
            out += " " + wd
        glue_next = only and is_open[i]
    return out


def _opening_flags(line, items):
    """For straight quotes standing alone: True (opens) if the gap before the box is larger than the gap after it."""
    flags = [None] * len(line)
    for k, idx in enumerate(line):
        t = str(items[idx].get("text", ""))
        if not t or any(c not in AMBIGUOUS_QUOTES for c in t):
            continue
        xs = lambda i: [pt[0] for pt in (items[i].get("box") or [[items[i]["bbox"][0], 0], [items[i]["bbox"][2], 0]])]
        left, right = min(xs(idx)), max(xs(idx))
        gap_prev = left - max(xs(line[k - 1])) if k > 0 else float("inf")
        gap_next = min(xs(line[k + 1])) - right if k + 1 < len(line) else float("inf")
        flags[k] = gap_prev > gap_next
    return flags


def rebuild_page(items, line_tol=0.5, punct=DEFAULT_PUNCT, max_gap=3.0, line_sep="\n"):
    """Page text from word boxes. Items with empty text are ignored. Returns (text, lines) where lines are lists of
    indices into `items` (the original list), top to bottom."""
    keep = [i for i, it in enumerate(items) if str(it.get("text", "")).strip()]
    sub = [items[i] for i in keep]
    lines = [[keep[j] for j in line] for line in group_lines(sub, line_tol, max_gap=max_gap)]
    text = line_sep.join(join_words([items[i]["text"] for i in line], punct, _opening_flags(line, items)) for line in lines)
    return text, lines
