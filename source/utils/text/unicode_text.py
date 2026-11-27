"""Unicode helpers for Bengali + English OCR labels (character classes and evaluation slices)."""
import re
import string
import unicodedata

from source.constants.ocr_constants import (
    BENGALI_BLOCK,
    BENGALI_DIGITS,
    CTC_STEPS,
    EXTRA_PUNCTUATION,
    INVISIBLE_DROP,
    PRECOMPOSED_NUKTA,
    ZWJ,
    ZWNJ,
)


def is_bengali(c):
    return BENGALI_BLOCK[0] <= ord(c) <= BENGALI_BLOCK[1]


def is_digit(c):
    return c in string.digits or BENGALI_DIGITS[0] <= ord(c) <= BENGALI_DIGITS[1]


def category(c):
    if is_bengali(c):
        return "bengali-digit" if is_digit(c) else "bengali"
    if c in (ZWJ, ZWNJ):
        return "zero-width"
    if c in string.ascii_letters:
        return "ascii-letter"
    if c in string.digits:
        return "ascii-digit"
    if c in string.punctuation or c in EXTRA_PUNCTUATION:
        return "punctuation"
    if c == " ":
        return "space"
    return "other"


def slice_names(text):
    """Evaluation slices of a line: bengali-only / english-only / mixed / neither, plus 'digits'."""
    has_bn = any(is_bengali(c) and not is_digit(c) for c in text)
    has_en = any(c in string.ascii_letters for c in text)
    if has_bn and has_en:
        names = ["mixed"]
    elif has_bn:
        names = ["bengali-only"]
    elif has_en:
        names = ["english-only"]
    else:
        names = ["neither"]
    if any(is_digit(c) for c in text):
        names.append("digits")
    return names


def normalize_label(text, nukta_form="nfc"):
    """The ONE normalization every label goes through (synthetic now, real labels later).

    nfc          Unicode NFC. This DECOMPOSES the letters ড় ঢ় য় into base + nukta (U+09BC).
    precomposed  NFC, then rejoin those three letters into their single code points (U+09DC, U+09DD, U+09DF).
    Both: tabs/newlines become spaces, runs of spaces collapse, invisible marks without a visual form are
    removed (see INVISIBLE_DROP). ZWJ, ZWNJ and the hasanta are never touched because they change shaping.
    """
    if nukta_form not in ("nfc", "precomposed"):
        raise ValueError(f"nukta_form must be 'nfc' or 'precomposed', got {nukta_form!r}")
    text = unicodedata.normalize("NFC", text)
    if nukta_form == "precomposed":
        for precomposed, decomposed in PRECOMPOSED_NUKTA.items():
            text = text.replace(decomposed, precomposed)
    for c in INVISIBLE_DROP:
        text = text.replace(c, "")
    text = re.sub(r"[\t\r\n\u00a0]", " ", text)
    return re.sub(" +", " ", text).strip()


def ctc_steps_needed(text):
    """CTC time steps a label needs: its length plus one blank per pair of adjacent equal characters."""
    return len(text) + sum(1 for a, b in zip(text, text[1:]) if a == b)


def fits_ctc(text, steps=CTC_STEPS):
    return ctc_steps_needed(text) <= steps


def _allowed_chars():
    bn = {chr(c) for c in range(BENGALI_BLOCK[0], BENGALI_BLOCK[1] + 1) if unicodedata.name(chr(c), None)}
    return bn | set(string.ascii_letters + string.digits + string.punctuation) | set(EXTRA_PUNCTUATION) | {" ", ZWJ, ZWNJ}


# Characters the recognition dictionary is meant to contain: the Bengali block, printable ASCII, common typographic
# punctuation and the joiners. Anything else in a corpus line (Arabic, Georgian, CJK ... from transliterated foreign
# names) would add classes the model can never learn.
ALLOWED_CHARS = frozenset(_allowed_chars())


def has_foreign_chars(text):
    return any(c not in ALLOWED_CHARS for c in text)
