"""Geometric augmentations: they move pixels (rotate, stretch, warp, crop).

Unlike the photometric ones, these change where the text is. So every function also receives and returns `pts`: a flat list of
(x, y) points that must keep following the picture. What the points are depends on the sample:
  recognition crop    the 4 corners of the ink box   (guard: the text must never be cut off)
  detection page      every corner of every text box (so the labels stay correct)
  detection, no boxes empty list                     (nothing to follow)

Every function has the same shape: `fn(img, pts, rng, np_rng, p, fill) -> (img, pts)`.
  fill  the colour used for new canvas that appears when the image is rotated or warped (the background's mean colour)

All of them enlarge the canvas where needed (`expand`), so no text is lost at the edges. Only `random_crop` shrinks it, and it never
removes the area covered by `pts`. Elastic distortion cannot move polygons exactly, so the pipeline refuses it for detection boxes.

The order of random draws inside each function is part of the reproducibility contract.
"""
import math

import numpy as np
from PIL import Image

from source.utils.synth_render import rotate_points


def _solve_homography(src, dst):
    """The 8 coefficients (a..h) of the projective map  (x, y) -> ((a x + b y + c) / (g x + h y + 1), (d x + e y + f) / (g x + h y + 1))
    that sends the four `src` points onto the four `dst` points."""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rhs.append(u)
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs.append(v)
    return np.linalg.solve(np.array(rows, dtype=np.float64), np.array(rhs, dtype=np.float64))


def _apply_homography(c, point):
    x, y = point
    d = c[6] * x + c[7] * y + 1.0
    return ((c[0] * x + c[1] * y + c[2]) / d, (c[3] * x + c[4] * y + c[5]) / d)


def scaling(img, pts, rng, np_rng, p, fill):
    """Resize by a random factor per axis (`keep_aspect: true` uses the same factor for both)."""
    sx = rng.uniform(*p["scale_x"])
    sy = sx if p["keep_aspect"] else rng.uniform(*p["scale_y"])
    nw, nh = max(8, round(img.width * sx)), max(8, round(img.height * sy))
    out = img.resize((nw, nh), Image.BICUBIC)
    fx, fy = nw / img.width, nh / img.height
    return out, [(x * fx, y * fy) for x, y in pts]


def rotation(img, pts, rng, np_rng, p, fill):
    """Rotate by a random angle in [-max_angle, +max_angle] degrees; the canvas grows to hold the whole image."""
    angle = rng.uniform(-p["max_angle"], p["max_angle"])
    out = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=fill)
    return out, rotate_points(pts, angle, img.size, out.size) if pts else []


def perspective(img, pts, rng, np_rng, p, fill):
    """Pretend the camera looked at the page from the side: every corner moves by up to `strength` x the image size."""
    w, h = img.size
    dx, dy = p["strength"] * w, p["strength"] * h
    corners = [(0, 0), (w, 0), (w, h), (0, h)]
    moved = [(cx + rng.uniform(-dx, dx), cy + rng.uniform(-dy, dy)) for cx, cy in corners]
    min_x, min_y = min(m[0] for m in moved), min(m[1] for m in moved)
    moved = [(mx - min_x, my - min_y) for mx, my in moved]  # shift so the warped image starts at (0, 0)
    out_size = (max(8, math.ceil(max(m[0] for m in moved))), max(8, math.ceil(max(m[1] for m in moved))))
    forward = _solve_homography(corners, moved)
    backward = _solve_homography(moved, corners)  # PIL wants the map from output pixels back to input pixels
    out = img.transform(out_size, Image.PERSPECTIVE, tuple(backward), Image.BICUBIC, fillcolor=fill)
    return out, [_apply_homography(forward, pt) for pt in pts]


def random_crop(img, pts, rng, np_rng, p, fill):
    """Trim up to `max_fraction` of the width/height from each side, but never into the area covered by `pts`.
    With no points there is nothing to protect, so the image is left alone."""
    if not pts:
        return img, pts
    w, h = img.size
    min_x, max_x = min(q[0] for q in pts), max(q[0] for q in pts)
    min_y, max_y = min(q[1] for q in pts), max(q[1] for q in pts)
    frac = p["max_fraction"]
    left = rng.uniform(0, min(frac * w, max(0.0, min_x - 1)))
    right = rng.uniform(0, min(frac * w, max(0.0, w - max_x - 1)))
    top = rng.uniform(0, min(frac * h, max(0.0, min_y - 1)))
    bottom = rng.uniform(0, min(frac * h, max(0.0, h - max_y - 1)))
    l, t, r, b = int(left), int(top), w - int(right), h - int(bottom)
    if r - l < 8 or b - t < 8:
        return img, pts
    return img.crop((l, t, r, b)), [(x - l, y - t) for x, y in pts]


def elastic(img, pts, rng, np_rng, p, fill):
    """Wavy, rubber-sheet distortion: every pixel is pushed by a smooth random vector of at most `alpha` pixels.
    `cell` is the size in pixels of one wave (larger = smoother). The image is padded first, so nothing is cut off.
    Detection polygons cannot follow this warp exactly, which is why it is refused for detection pages with boxes."""
    alpha, cell = float(p["alpha"]), max(4, int(p["cell"]))
    pad = math.ceil(alpha) + 1
    src = np.pad(np.asarray(img), ((pad, pad), (pad, pad), (0, 0)), mode="edge").astype(np.float32)
    h, w = src.shape[:2]
    gh, gw = h // cell + 3, w // cell + 3
    fields = []
    for _ in range(2):  # a coarse random grid, enlarged smoothly to full size
        grid = np_rng.uniform(-1, 1, (gh, gw)).astype(np.float32)
        smooth = np.asarray(Image.fromarray(grid, "F").resize((w, h), Image.BICUBIC))
        fields.append(np.clip(smooth, -1, 1) * alpha)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sy = np.clip(yy + fields[0], 0, h - 1)
    sx = np.clip(xx + fields[1], 0, w - 1)
    y0, x0 = np.floor(sy).astype(np.int32), np.floor(sx).astype(np.int32)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (sy - y0)[..., None], (sx - x0)[..., None]
    out = (src[y0, x0] * (1 - fy) * (1 - fx) + src[y0, x1] * (1 - fy) * fx
           + src[y1, x0] * fy * (1 - fx) + src[y1, x1] * fy * fx)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB"), [(x + pad, y + pad) for x, y in pts]


# name -> (function, {parameter: default}). All are OFF unless a preset or your config turns them on.
# This list is also the ORDER in which they are applied. random_crop comes before elastic on purpose (see elastic's docstring).
SPECS = [
    ("scaling", scaling, {"prob": 0.5, "scale_x": [0.85, 1.15], "scale_y": [0.85, 1.15], "keep_aspect": False}),
    ("rotation", rotation, {"prob": 0.5, "max_angle": 3.0}),
    ("perspective", perspective, {"prob": 0.5, "strength": 0.04}),
    ("random_crop", random_crop, {"prob": 0.5, "max_fraction": 0.08}),
    ("elastic", elastic, {"prob": 0.3, "alpha": 4.0, "cell": 24}),
]
