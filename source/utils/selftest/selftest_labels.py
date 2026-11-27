"""Exact-value test of the label rules that both projects depend on.

THIS FILE IS IDENTICAL IN Paddle_OCR AND Synthetic_data (selftest_shared checks that). Every expected value below is written as
literal code points (\\uXXXX); nothing is derived from the constants or from the functions under test. If this test fails, the
label normalization changed: labels made before and after the change are not comparable and the recognizer would see the same
picture under two different labels.

    python -m source.utils.selftest.selftest_labels
"""
import sys

from source.constants import shared_constants as C
from source.utils.text.unicode_text import fits_ctc, normalize_label

failures, total = [], 0


def check(cond, name, detail=""):
    global total
    total += 1
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


def cps(text):
    return " ".join(f"U+{ord(c):04X}" for c in text)


def test_constants():
    print("constants (exact values)")
    check(C.PRECOMPOSED_NUKTA == {"ড়": "ড়", "ঢ়": "ঢ়", "য়": "য়"},
          "PRECOMPOSED_NUKTA maps U+09DC/09DD/09DF to base + U+09BC", str(C.PRECOMPOSED_NUKTA))
    expected_strip = ["।", "॥", ",", ";", ":", "!", "?", '"', "'", "‘", "’", "“", "”", "(", ")", "[", "]",
                      "{", "}", "<", ">", "…", "–", "—", "|", ".", "/", "\\", "-"]
    check(list(C.PUNCT_STRIP) == expected_strip, "PUNCT_STRIP is exactly these 29 characters, in this order", cps(C.PUNCT_STRIP))
    check(C.PUNCT_OPENING == "([{<‘“", "PUNCT_OPENING", cps(C.PUNCT_OPENING))
    check(C.NUKTA == "়" and C.HASANTA == "্" and C.ZWJ == "‍" and C.ZWNJ == "‌",
          "NUKTA, HASANTA, ZWJ, ZWNJ code points")
    check(C.INVISIBLE_DROP == "​﻿‎‏⁠", "INVISIBLE_DROP", cps(C.INVISIBLE_DROP))
    check(C.EXTRA_PUNCTUATION == "।॥‘’“”–—…•°₹%", "EXTRA_PUNCTUATION", cps(C.EXTRA_PUNCTUATION))
    check(C.NUKTA_BASES == "ডঢয", "NUKTA_BASES", cps(C.NUKTA_BASES))
    check(C.BENGALI_BLOCK == (0x0980, 0x09FF) and C.BENGALI_DIGITS == (0x09E6, 0x09EF), "Bengali block and digit ranges")
    check(C.DEFAULT_PUNCT == "attach" and C.CTC_STEPS == 40 and C.DET_MIN_TEXT_SIZE == 8 and C.DET_IGNORE_TEXTS == ("###", "*"),
          "DEFAULT_PUNCT, CTC_STEPS, DET_MIN_TEXT_SIZE, DET_IGNORE_TEXTS")


# (name, input, expected for "nfc", expected for "precomposed"); both expectations are hand-written
TABLE = [
    ("precomposed U+09DC (ড়)", "ড়", "ড়", "ড়"),
    ("decomposed U+09A1 U+09BC (ড়)", "ড়", "ড়", "ড়"),
    ("precomposed U+09DD (ঢ়)", "ঢ়", "ঢ়", "ঢ়"),
    ("decomposed U+09A2 U+09BC (ঢ়)", "ঢ়", "ঢ়", "ঢ়"),
    ("precomposed U+09DF (য়)", "য়", "য়", "য়"),
    ("decomposed U+09AF U+09BC (য়)", "য়", "য়", "য়"),
    ("nukta letters inside a word", "পড়া ঢ়াকা", "পড়া ঢ়াকা", "পড়া ঢ়াকা"),
    ("ZWJ is kept (ক্‍ষ)", "ক্‍ষ", "ক্‍ষ", "ক্‍ষ"),
    ("ZWNJ is kept", "ক্‌ষ", "ক্‌ষ", "ক্‌ষ"),
    ("hasanta conjunct ক্ষ is kept", "ক্ষ", "ক্ষ", "ক্ষ"),
    ("danda with a space before it keeps the space", "আমি ।", "আমি ।", "আমি ।"),
    ("danda without a space stays glued", "আমি।", "আমি।", "আমি।"),
    ("two spaces before a danda collapse to one", "আমি  ।", "আমি ।", "আমি ।"),
    ("double danda", "কথা ॥", "কথা ॥", "কথা ॥"),
    ("tab, CR and LF become single spaces", "a\tb\r\nc", "a b c", "a b c"),
    ("no-break space becomes a space", "a b", "a b", "a b"),
    ("invisible marks are removed", "a​b﻿c‎d‏e⁠f", "abcdef", "abcdef"),
    ("leading and trailing spaces are removed", "  x  ", "x", "x"),
    ("two vowel signs compose to U+09CB (ো)", "কো", "কো", "কো"),
    ("Latin e + combining acute composes", "é", "é", "é"),
    ("empty string", "", "", ""),
]


def test_normalize():
    print("normalize_label on a hand-written table")
    for name, text, want_nfc, want_pre in TABLE:
        got_nfc, got_pre = normalize_label(text, "nfc"), normalize_label(text, "precomposed")
        check(got_nfc == want_nfc, f"nfc: {name}", f"got {cps(got_nfc)} want {cps(want_nfc)}" if got_nfc != want_nfc else "")
        check(got_pre == want_pre, f"precomposed: {name}", f"got {cps(got_pre)} want {cps(want_pre)}" if got_pre != want_pre else "")
    check(normalize_label("ড়") == "ড়", "the default form is nfc")
    for form in (None, "NFC", "decomposed", ""):
        try:
            normalize_label("x", form)
            ok = False
        except ValueError:
            ok = True
        check(ok, f"an unknown form {form!r} raises ValueError")
    once = normalize_label("ড়  ।\t")
    check(normalize_label(once) == once, "normalizing twice changes nothing (idempotent)")


def test_ctc():
    print("CTC length rule")
    check(fits_ctc("a" * 40) is False and fits_ctc("ab" * 20) is True, "40 equal characters need 79 steps, 40 distinct-neighbour characters need 40")
    check(fits_ctc("ক" * 20) is True and fits_ctc("ক" * 21) is False, "20 equal characters fit (39 steps), 21 do not (41 steps)")


def main():
    test_constants()
    test_normalize()
    test_ctc()
    print(f"\n{total - len(failures)} of {total} checks passed" + (f"; FAILED: {failures}" if failures else ""))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
