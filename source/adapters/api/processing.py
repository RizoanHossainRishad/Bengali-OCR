"""Text processing the API applies to what the recognizer returns, before a client sees it.

Why this exists: the recognizer picks characters from rec_dict.txt, and that dictionary holds BOTH spellings of the
three Bengali nukta letters (ড় ঢ় য় as one code point U+09DC/09DD/09DF, and as base letter + nukta U+09BC). The model was
trained on labels that went through normalize_label, so it mostly writes one form, but nothing forces it to. Unicode
NFC itself DECOMPOSES those three letters (they are composition-excluded), so "NFC" and "precomposed" are two different
choices for Bengali. The same normalization the labels, the evaluation and the CER/WER use is applied here, so the text a
client sees is the text that was scored.

Forms (the `text_form` field of /ocr and /recognize; omitted = the project's labels.nukta_form in cfg_train.yml):
    nfc          Unicode NFC: ড় ঢ় য় = base + U+09BC. The form the model is trained on by default.
    precomposed  NFC, then ড় ঢ় য় rejoined into U+09DC U+09DD U+09DF (what some fonts, fields and databases expect).
    raw          nothing is changed: exactly what the recognizer produced (to see what the model really emits).
Both normalizing forms also turn tabs/newlines/NBSP into spaces, collapse runs of spaces, trim the ends and drop invisible
marks with no visual form (BOM, ZWSP, LRM/RLM, word joiner). ZWJ, ZWNJ and the hasanta are never touched: they change shaping.
"""
from source.utils.text.unicode_text import normalize_label

FORMS = ("nfc", "precomposed", "raw")
FORM_PATTERN = r"^(nfc|precomposed|raw)$"  # for the FastAPI Form() validation


def resolve_form(requested, master):
    """The form to use: the requested one, or the project default when the client sent none."""
    if requested is None:
        return master["labels"]["nukta_form"]
    if requested not in FORMS:
        raise ValueError(f"text_form must be one of {FORMS}, got {requested!r}")
    return requested


def process_text(text, form):
    """One recognized line, processed as `form` says. Never raises for text; only an unknown form is an error."""
    if form not in FORMS:
        raise ValueError(f"text_form must be one of {FORMS}, got {form!r}")
    return text if form == "raw" else normalize_label(text, form)
