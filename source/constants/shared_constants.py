"""Label and dictionary constants shared by the training project (Paddle_OCR) and the synthetic data project (Synthetic_data).

THIS FILE MUST BE BYTE-IDENTICAL IN BOTH PROJECTS (source/constants/shared_constants.py), as must source/utils/text/unicode_text.py.
Neither project imports the other; instead `python -m source.utils.selftest.selftest_shared` fails when the two copies differ.
Change it in both places in the same step.

Values marked [verified in source] were read from PaddleOCR v3.7.0 code; none of them was confirmed by a run.
"""

# --- recognition limits ------------------------------------------------------------------------
# In training mode the PPLCNetV3 recognition backbone pools its output to a fixed number of CTC time
# steps whatever the image width is (ppocr/modeling/backbones/rec_lcnetv3.py). [verified in source]
CTC_STEPS = 40

# --- detection label rules ---------------------------------------------------------------------
# MakeShrinkMap ignores boxes whose bounding box is smaller than this on either side. [verified in source]
DET_MIN_TEXT_SIZE = 8
DET_IGNORE_TEXTS = ("###", "*")  # transcriptions PaddleOCR treats as "ignore this region" (DetLabelEncode)

# --- Bengali / Unicode -------------------------------------------------------------------------
BENGALI_BLOCK = (0x0980, 0x09FF)
BENGALI_DIGITS = (0x09E6, 0x09EF)
ZWNJ = "\u200c"
ZWJ = "\u200d"
HASANTA = "্"  # virama; never strip it
NUKTA = "়"
# NFC decomposes these three composition-excluded letters into base + NUKTA (checked with unicodedata).
PRECOMPOSED_NUKTA = {"\u09dc": "\u09a1\u09bc", "\u09dd": "\u09a2\u09bc", "\u09df": "\u09af\u09bc"}
NUKTA_BASES = "ডঢয"
# Danda/double danda live in the Devanagari block but are used in Bengali text.
EXTRA_PUNCTUATION = "।॥‘’“”–—…•°₹%"
# Invisible characters with no visual form; removed from labels. ZWJ/ZWNJ are NOT in this list (they change shaping).
INVISIBLE_DROP = "\u200b\ufeff\u200e\u200f\u2060"

# --- punctuation and word joining --------------------------------------------------------------
# Characters stripped from the START or END of a whitespace token when punctuation is split from words.
# Symbols that belong to a number or name (% $ ৳ ₹ ° + @ # & *) are deliberately NOT here.
PUNCT_STRIP = "।॥,;:!?\"'‘’“”()[]{}<>…–—|./\\-"
# Of those, the ones that open a phrase: glued to the NEXT word. All other stripped characters glue to the PREVIOUS word.
PUNCT_OPENING = "([{<‘“"
# Default for BOTH the generator (synth.punct: a word keeps its danda/comma) and the page reader (reading_order.rebuild_page
# punct="attach": a closing mark is glued to the previous word). The two settings are different things with the same
# name: one decides what a crop/polygon contains, the other how recognized words are joined into text.
DEFAULT_PUNCT = "attach"
