"""Fixtures for the self-test (source/core/selftest_synth.py): stand-in fonts, a tiny corpus, a master config.

The fonts draw one rectangle per character (every character a different size), so they are NOT real Bengali shapes. They
are enough to test layout, labels, polygons and determinism; they cannot test how real glyphs or conjuncts look. Test
fixtures include the cases the font policy must handle: a font with Bengali + Latin + a Bengali shaping table, one
without the shaping table, one with Bengali only, one with Latin only, a legacy ANSI-style font with no Bengali code
points, and a corrupt file.
"""
import shutil
from pathlib import Path

import yaml
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

from source.utils.common import DEFAULT_MASTER, ROOT

SELFTEST_ROOT = ROOT / "reports" / "selftest"

BN_TEXT = """আমি বাংলায় গান গাই এবং বাংলার মানুষের জন্য কাজ করি
আজকের আবহাওয়া খুব সুন্দর এবং আকাশ পরিষ্কার আছে
ড়াক্তার সাহেব বললেন যে রোগীর অবস্থা এখন অনেক ভালো
সে বাজার থেকে মাছ আর সবজি কিনে বাড়ি ফিরল
শিক্ষার্থীরা পরীক্ষার জন্য প্রস্তুতি নিচ্ছে এবং নিয়মিত পড়ালেখা করছে
বাংলাদেশের রাজধানী ঢাকা একটি ঘনবসতিপূর্ণ শহর
নদীর তীরে বসে একজন বৃদ্ধ জাল বুনছিলেন ধীরে ধীরে
সে বলল, “আমি যাব।” তারপর (অ আ) গেল ।
এই প্রকল্পের কাজ আগামী মাসের মধ্যেই শেষ হবে বলে আশা করা যাচ্ছে
== শিরোনাম ==
এই লাইনে বিদেশি অক্ষর ا আছে
"""
EN_TEXT = """The quick brown fox jumps over the lazy dog near the river
Please submit the application form before the deadline
Annual report and financial statement for the year ended
"""
MIXED_TEXT = """আমি আজ Facebook এ একটা post করেছি এবং সবাই like দিয়েছে
আপনার order number হলো ABC-1234 অনুগ্রহ করে সংরক্ষণ করুন
"""


def _box_glyph(width, height):
    pen = TTGlyphPen(None)
    pen.moveTo((40, 0))
    pen.lineTo((40, height))
    pen.lineTo((width - 40, height))
    pen.lineTo((width - 40, 0))
    pen.closePath()
    return pen.glyph()


def build_font(path, codepoints, bengali_shaping):
    names = {cp: f"u{cp:04X}" for cp in codepoints}
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef"] + list(names.values()))
    fb.setupCharacterMap(names)
    glyphs, metrics = {".notdef": _box_glyph(500, 700)}, {".notdef": (500, 0)}
    for cp, name in names.items():
        if cp == 0x20:
            glyphs[name], metrics[name] = TTGlyphPen(None).glyph(), (300, 0)
        else:
            h, w = 300 + (cp % 13) * 30, 500 + (cp % 11) * 20  # 143 distinct shapes over consecutive code points
            glyphs[name], metrics[name] = _box_glyph(w, h), (w, 0)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": Path(path).stem, "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=800, usWinAscent=800, usWinDescent=200, sTypoDescender=-200)
    fb.setupPost()
    if bengali_shaping:
        addOpenTypeFeaturesFromString(
            fb.font, "languagesystem DFLT dflt;\nlanguagesystem bng2 dflt;\n"
                     f"feature liga {{ sub {names[0x995]} by {names[0x995]}; }} liga;")
    fb.save(str(path))


def build_test_fonts(font_dir):
    font_dir = Path(font_dir)
    font_dir.mkdir(parents=True, exist_ok=True)
    bn = list(range(0x980, 0x9FF)) + [0x964, 0x965, 0x2018, 0x2019, 0x2013, 0x201C, 0x201D, 0x2026]
    ascii_ = list(range(0x20, 0x7F))
    build_font(font_dir / "FakeBnShapedA.ttf", sorted(set(bn + ascii_)), True)
    build_font(font_dir / "FakeBnShapedB.ttf", sorted(set(bn + ascii_)), True)
    build_font(font_dir / "FakeBnNoShaping.ttf", sorted(set(bn + ascii_)), False)
    build_font(font_dir / "FakeBnOnlyNoLatin.ttf", sorted(set(bn + [0x20])), True)
    build_font(font_dir / "FakeLatinOnly.ttf", ascii_, False)
    build_font(font_dir / "FakeLegacyAnsi.ttf", ascii_ + list(range(0xA0, 0x100)), False)  # SutonnyMJ-like
    (font_dir / "Corrupt.ttf").write_bytes(b"not a font")
    (font_dir / "readme.txt").write_text("ignored")


def write_test_corpus(corpus_dir, repeat=5):
    corpus_dir = Path(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    (corpus_dir / "bn.txt").write_text(BN_TEXT * repeat, encoding="utf-8")
    (corpus_dir / "en.txt").write_text(EN_TEXT * repeat, encoding="utf-8")
    (corpus_dir / "mixed.txt").write_text(MIXED_TEXT * repeat, encoding="utf-8")


def make_workdir(name):
    """A fresh folder under reports/selftest/ (inside the workspace). The caller removes it with remove_workdir."""
    SELFTEST_ROOT.mkdir(parents=True, exist_ok=True)
    work = SELFTEST_ROOT / name
    if work.exists():
        raise FileExistsError(f"{work} exists from an earlier run; remove it yourself and rerun")
    work.mkdir()
    return work


def remove_workdir(work):
    """Remove a work folder created by make_workdir, and only that: the path must sit directly under SELFTEST_ROOT."""
    work = Path(work).resolve()
    if work.parent != SELFTEST_ROOT.resolve():
        raise ValueError(f"refusing to remove {work}: not a direct child of {SELFTEST_ROOT}")
    shutil.rmtree(work)
    try:
        SELFTEST_ROOT.rmdir()  # only if now empty
    except OSError:
        pass


def make_master(work, fonts_dir=None, corpus_dir=None, **synth_overrides):
    """cfg_synth.yml with every path pointed into `work` and a small synth section. Returns (master dict, config path)."""
    work = Path(work)
    m = yaml.safe_load(open(DEFAULT_MASTER, encoding="utf-8"))
    data = work / "data"
    m["paths"]["data_dir"] = str(data)
    sy = m["synth"]
    sy.update(output_root=str(data / "synthetic"), fonts_dir=str(fonts_dir or data / "fonts"),
              corpus_dir=str(corpus_dir or data / "corpus"), latin_fonts_dir=None, exclude_fonts=[], label_prefix="", dictionary_path=None,
              backgrounds_dir=str(data / "backgrounds"), workers=2, val_percent=30, layout="run",
              text_mix={"bengali": 0.4, "english": 0.15, "mixed": 0.2, "numeric": 0.2, "graphemes": 0.05})
    sy["rec"].update(count=60, val_count=10)
    sy["det"].update(count=12, val_count=3)
    sy.update(synth_overrides)
    path = work / "cfg.yml"
    path.write_text(yaml.safe_dump(m, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return m, path
