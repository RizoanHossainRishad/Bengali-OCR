"""Photometric augmentations: they change colours and sharpness, never the position of any pixel.

That makes them safe for every kind of sample: the text, and the detection polygons, stay exactly where they were drawn.

Every function has the same shape: `fn(img, rng, np_rng, p) -> img`.
  img     a PIL RGB image
  rng     python `random.Random` of this sample (all scalar random choices come from it)
  np_rng  numpy Generator of this sample (only for per-pixel noise)
  p       the resolved parameters of this augmentation (see `SPECS`, one entry per function below)
The decision "does this augmentation fire for this image?" (the `prob` parameter) is taken by the pipeline, not here.

The order of random draws inside each function is part of the reproducibility contract (same seed -> same pixels).
Do not reorder them without bumping GENERATOR_VERSION.
"""
import io
import math

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from source.utils.synth_render import luminance


def _to_image(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def gaussian_blur(img, rng, np_rng, p):
    """Soft focus. A small crop cannot take a big blur, so the upper sigma is capped by the image height."""
    lo, hi = p["sigma"]
    hi = min(hi, max(lo + 0.1, img.height / 30))
    return img.filter(ImageFilter.GaussianBlur(rng.uniform(lo, hi)))


def motion_blur(img, rng, np_rng, p):
    """Camera shake: a 5x5 line kernel that points horizontally, vertically or diagonally."""
    k = [0] * 25
    kind = rng.choice(["h", "v", "d1", "d2"])
    for i in range(5):
        idx = {"h": 2 * 5 + i, "v": i * 5 + 2, "d1": i * 5 + i, "d2": i * 5 + (4 - i)}[kind]
        k[idx] = 1
    return img.filter(ImageFilter.Kernel((5, 5), k, scale=5))


def shadow(img, rng, np_rng, p):
    """Uneven illumination: a smooth dark ramp across the image in a random direction."""
    yy, xx = np.mgrid[0:img.height, 0:img.width].astype(np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    ramp = xx * math.cos(ang) + yy * math.sin(ang)
    ramp = (ramp - ramp.min()) / max(1e-6, ramp.max() - ramp.min())
    arr = np.asarray(img).astype(np.float32) * (1 - rng.uniform(*p["strength"]) * ramp)[..., None]
    return _to_image(arr)


def ink_bleed(img, rng, np_rng, p):
    """Worn or bleeding print: thicken or thin the strokes by one pixel. Skipped on very small images."""
    if img.height < 28:
        return img
    dark_text = luminance(tuple(np.asarray(img).reshape(-1, 3).mean(axis=0))) > 128
    return img.filter(ImageFilter.MinFilter(3) if (dark_text == (rng.random() < 0.7)) else ImageFilter.MaxFilter(3))


def gaussian_noise(img, rng, np_rng, p):
    """Sensor grain. Mostly grey noise, sometimes independent per colour channel (`color_prob`)."""
    arr = np.asarray(img).astype(np.float32)
    sigma = rng.uniform(*p["sigma"])
    shape = arr.shape if rng.random() < p["color_prob"] else arr.shape[:2] + (1,)
    return _to_image(arr + np_rng.normal(0, sigma, shape))


def speckle(img, rng, np_rng, p):
    """Salt-and-pepper dust: random black and white pixels. `fraction` is the share of pixels touched."""
    arr = np.asarray(img).copy()
    n = int(arr.shape[0] * arr.shape[1] * rng.uniform(*p["fraction"]))
    ys, xs = np_rng.integers(0, arr.shape[0], n), np_rng.integers(0, arr.shape[1], n)
    arr[ys, xs] = np_rng.choice([0, 255], size=(n, 1))
    return Image.fromarray(arr, "RGB")


def low_resolution(img, rng, np_rng, p):
    """A low-resolution source: shrink to `scale` of the size, then enlarge again."""
    f = rng.uniform(*p["scale"])
    small = img.resize((max(8, int(img.width * f)), max(8, int(img.height * f))), Image.BILINEAR)
    return small.resize(img.size, Image.BILINEAR)


def jpeg(img, rng, np_rng, p):
    """JPEG compression artefacts: save and reload at a random quality."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(*p["quality"]))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def brightness_contrast(img, rng, np_rng, p):
    """Contrast and brightness factors (1.0 = unchanged). Use [1, 1] for one of them to leave it alone."""
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(*p["contrast"]))
    return ImageEnhance.Brightness(img).enhance(rng.uniform(*p["brightness"]))


def fade(img, rng, np_rng, p):
    """Faded print: pull every pixel toward the image's mean colour by `amount`."""
    mean = Image.new("RGB", img.size, tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(axis=0)))
    return Image.blend(img, mean, rng.uniform(*p["amount"]))


# name -> (function, {parameter: default}). Defaults equal the "medium" preset, so `enabled: true` alone gives a sensible effect.
# This list is also the ORDER in which the augmentations are applied.
SPECS = [
    ("gaussian_blur", gaussian_blur, {"prob": 0.45, "sigma": [0.3, 1.2]}),
    ("motion_blur", motion_blur, {"prob": 0.08}),
    ("shadow", shadow, {"prob": 0.20, "strength": [0.15, 0.55]}),
    ("ink_bleed", ink_bleed, {"prob": 0.15}),
    ("gaussian_noise", gaussian_noise, {"prob": 0.45, "sigma": [3, 12], "color_prob": 0.3}),
    ("speckle", speckle, {"prob": 0.10, "fraction": [0.0005, 0.01]}),
    ("low_resolution", low_resolution, {"prob": 0.315, "scale": [0.55, 0.85]}),
    ("jpeg", jpeg, {"prob": 0.45, "quality": [35, 90]}),
    ("brightness_contrast", brightness_contrast, {"prob": 0.45, "contrast": [0.75, 1.15], "brightness": [0.80, 1.18]}),
    ("fade", fade, {"prob": 0.10, "amount": [0.2, 0.5]}),
]
