"""Edit-distance metrics (CER, WER) and a bootstrap confidence interval. No project-specific logic.

rapidfuzz is used when installed (it is already a PaddleOCR requirement and about 100x faster); otherwise a plain
dynamic-programming fallback is used, which is fine for tests but slow on thousands of long pages.
"""
import numpy as np

try:  # pragma: no cover - depends on the environment
    from rapidfuzz.distance import Levenshtein as _Lev
except ImportError:  # pragma: no cover
    _Lev = None

HAS_RAPIDFUZZ = _Lev is not None


def edit_distance(a, b):
    """Levenshtein distance between two sequences (strings or lists of hashable items)."""
    if _Lev is not None:
        return _Lev.distance(a, b)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def char_errors(ref, hyp):
    """(edit distance, reference length) over code points."""
    return edit_distance(ref, hyp), len(ref)


def word_errors(ref, hyp):
    """(edit distance, reference length) over whitespace-separated words."""
    r, h = ref.split(), hyp.split()
    return edit_distance(r, h), len(r)


def bootstrap_ci(errors, lengths, n_boot=1000, seed=0, level=0.95):
    """Micro-averaged error rate (sum errors / sum reference length) and its bootstrap interval over PAGES.

    Returns (rate, low, high). Pages are resampled with replacement, so the interval reflects page-to-page variation,
    which is the right unit when a few books dominate the data.
    """
    e, n = np.asarray(errors, dtype=float), np.asarray(lengths, dtype=float)
    if len(e) == 0 or n.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(e), size=(n_boot, len(e)))
    rates = e[idx].sum(axis=1) / np.maximum(n[idx].sum(axis=1), 1)
    lo, hi = np.quantile(rates, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(e.sum() / n.sum()), float(lo), float(hi)
