"""Text sources for synthetic OCR data. Pure text: nothing here draws an image.

Five kinds of text (names in SYNTH_TEXT_KINDS):
  bengali    chunks of real Bengali corpus lines
  english    chunks of real English corpus lines
  mixed      natural Bengali+English corpus lines, or a Bengali chunk with English words spliced in
  numeric    dates, phone numbers, prices, ids ... in Bengali and ASCII digits (needs no corpus)
  graphemes  random Bengali syllables built from a common-conjunct inventory (needs no corpus).
             This is NOT real language; it only guarantees that rare conjuncts and vowel signs appear.

Corpus files are UTF-8 text, one sentence/paragraph per line, any mix of languages: each line is classified by
script automatically. Lines are hashed into train/val by content, so the same line can never land in both.
"""
import re
import string
import unicodedata
import zlib
from pathlib import Path

from source.constants.ocr_constants import DEFAULT_PUNCT, HASANTA, NUKTA, PUNCT_OPENING, PUNCT_STRIP, SYNTH_TEXT_KINDS
from source.utils.text.unicode_text import has_foreign_chars, is_bengali, is_digit, normalize_label

# ---- Bengali building blocks (all derived from Unicode names, no typed lists that could hide a typo) -----
BN_CONSONANTS = [chr(c) for c in range(0x0995, 0x09BA) if unicodedata.name(chr(c), None)]
BN_VOWEL_SIGNS = [chr(c) for c in (0x09BE, 0x09BF, 0x09C0, 0x09C1, 0x09C2, 0x09C3, 0x09C7, 0x09C8, 0x09CB, 0x09CC)]
BN_INDEPENDENT_VOWELS = [chr(c) for c in (0x0985, 0x0986, 0x0987, 0x0988, 0x0989, 0x098A, 0x098B, 0x098F,
                                          0x0990, 0x0993, 0x0994)]
BN_MODIFIERS = [chr(0x0981), chr(0x0982), chr(0x0983)]  # candrabindu, anusvara, visarga
KHANDA_TA = chr(0x09CE)
BN_DIGITS = [chr(c) for c in range(0x09E6, 0x09F0)]
RA = chr(0x09B0)
YA = chr(0x09AF)

# Frequent conjuncts, written as consonant + hasanta + consonant. Validated by unit test (pattern C H C).
_CONJUNCT_PAIRS = (
    "কক কট কত কন কম কর কল কষ খর গগ গধ গন গম গর গল ঘন ঙক ঙখ ঙগ ঙঘ চচ চছ চঞ জজ জঞ জব ঞচ ঞজ টট টর ডড ণড ণঠ ণট "
    "তত তথ তন তব তম তর থব দগ দদ দধ দব দম দর ধন ধম ধর নট নড নত নথ নদ নধ নন নব নম নস পট পত পন পপ পর পল পস "
    "ফর বজ বদ বধ বব বভ বর ভর মন মপ মব মভ মম মর মল লক লগ লট লড লপ লব লম লল শচ শন শব শম শর শল ষক ষট ষঠ ষণ "
    "ষপ ষম সক সখ সট সত সথ সন সপ সফ সব সম সল হন হব হম হর হল"
).split()


def _build_conjuncts():
    out = []
    for pair in _CONJUNCT_PAIRS:
        a, b = pair[0], pair[1]
        out.append(a + HASANTA + b)
    out += [c + HASANTA + YA for c in "কগঘতথদধনপবভমলশষসহ"]       # ya-phala
    out += [c + HASANTA + RA for c in "কখগঘচজটডতথদধনপফবভমশষসহ"]  # ra-phala
    out += ["ক" + HASANTA + "ষ", "জ" + HASANTA + "ঞ", "ক" + HASANTA + "ষ" + HASANTA + "ম"]
    return list(dict.fromkeys(out))


BN_CONJUNCTS = _build_conjuncts()


def random_bengali_word(rng):
    """One pseudo-word of 1-4 syllables. Valid Bengali orthography patterns, but not a dictionary word."""
    parts = []
    if rng.random() < 0.10:
        parts.append(rng.choice(BN_INDEPENDENT_VOWELS))
    for _ in range(rng.randint(1, 4)):
        r = rng.random()
        if r < 0.22:
            onset = rng.choice(BN_CONJUNCTS)
        elif r < 0.30:
            onset = RA + HASANTA + rng.choice(BN_CONSONANTS)  # reph
        else:
            onset = rng.choice(BN_CONSONANTS)
        if len(onset) == 1 and onset in "ডঢয" and rng.random() < 0.15:
            onset += NUKTA
        syl = onset + (rng.choice(BN_VOWEL_SIGNS) if rng.random() < 0.72 else "")
        if rng.random() < 0.10:
            syl += rng.choice(BN_MODIFIERS)
        parts.append(syl)
    if rng.random() < 0.03:
        parts.append(KHANDA_TA)
    return "".join(parts)


def random_graphemes_line(rng, max_chars):
    words = []
    while True:
        w = random_bengali_word(rng)
        if len(" ".join(words + [w])) > max_chars:
            break
        words.append(w)
        if rng.random() < 0.3:
            break
    return " ".join(words) if words else random_bengali_word(rng)[:max_chars]


# ---- numeric fields ----------------------------------------------------------------------------------
_BN_MONTHS = ["জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন", "জুলাই", "আগস্ট", "সেপ্টেম্বর", "অক্টোবর",
              "নভেম্বর", "ডিসেম্বর"]
_EN_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_BN_MAP = {ord(a): b for a, b in zip(string.digits, BN_DIGITS)}


def to_bn_digits(s):
    return s.translate(_BN_MAP)


def _digits(rng, n):
    return "".join(rng.choice(string.digits) for _ in range(n))


def _money(rng):
    whole = rng.choice([rng.randint(1, 999), rng.randint(1000, 99999), rng.randint(100000, 9999999)])
    s = f"{whole:,}"
    if rng.random() < 0.5:
        s += "." + _digits(rng, 2)
    return s


def numeric_text(rng):
    """A random numeric field. Each call picks one template and one digit script (Bengali or ASCII)."""
    d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1990, 2035)
    templates = [
        lambda: f"{d:02d}/{m:02d}/{y}",
        lambda: f"{d:02d}-{m:02d}-{y}",
        lambda: f"{d} {_BN_MONTHS[m - 1]} {y}",
        lambda: f"{d} {_EN_MONTHS[m - 1]} {y}",
        lambda: f"01{rng.randint(3, 9)}{_digits(rng, 8)}",
        lambda: f"01{rng.randint(3, 9)}{_digits(rng, 2)}-{_digits(rng, 6)}",
        lambda: f"+880 1{rng.randint(3, 9)}{_digits(rng, 2)}-{_digits(rng, 6)}",
        lambda: f"৳ {_money(rng)}",
        lambda: f"Tk. {_money(rng)}",
        lambda: f"{_money(rng)} টাকা",
        lambda: f"{rng.randint(0, 100)}.{rng.randint(0, 99):02d}%",
        lambda: f"{rng.randint(1, 12)}:{rng.randint(0, 59):02d} {rng.choice(['AM', 'PM'])}",
        lambda: f"{rng.randint(1, 12)}:{rng.randint(0, 59):02d}",
        lambda: f"ক্রমিক নং {rng.randint(1, 9999)}",
        lambda: f"{rng.choice(['INV', 'REF', 'ID', 'NO'])}-{rng.randint(2015, 2026)}-{_digits(rng, rng.randint(4, 6))}",
        lambda: f"NID: {_digits(rng, rng.choice([10, 13, 17]))}",
        lambda: str(rng.randint(0, 10 ** rng.randint(1, 9))),
        lambda: f"{rng.randint(1, 99)}.{rng.randint(0, 999)}",
        lambda: f"Rs. {_money(rng)}",
        lambda: f"{_digits(rng, 4)}-{_digits(rng, 4)}",
    ]
    text = rng.choice(templates)()
    return to_bn_digits(text) if rng.random() < 0.5 else text


# ---- word-level tokens ---------------------------------------------------------------------------------
# A token is (text, gap_before, is_punct). gap_before is "space" (normal word gap) or "tight" (drawn directly against the
# previous token, as a closing danda or comma is in real typography). Both punctuation policies share one layout; they
# differ only in what counts as one unit (one crop / one detection polygon).
PUNCT_ONLY_CHOICES = ["।", ",", ".", "?", ":", ";", "!", "(", ")", "‘", "’", "“", "”", "-", "–", "…", "॥"]
PUNCT_ONLY_WEIGHTS = [8, 6, 5, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
BN_SUFFIXES = ["এ", "এর", "কে", "টা", "টি", "গুলো", "ই", "ও", "র", "তে"]  # case/emphasis suffixes written after a hyphen


def split_punct(token):
    """(leading punctuation, core, trailing punctuation) of one whitespace token. A punctuation-only token is all lead."""
    i = 0
    while i < len(token) and token[i] in PUNCT_STRIP:
        i += 1
    if i == len(token):
        return token, "", ""
    j = len(token)
    while token[j - 1] in PUNCT_STRIP:
        j -= 1
    return token[:i], token[i:j], token[j:]


def tokenize(text, policy):
    """Split a normalized line into tokens [(text, gap_before, is_punct)].

    attach  one token per whitespace word, punctuation stays inside it ("বাংলাদেশ।"). A punctuation-only word is merged
            into its neighbour (closing marks into the previous word, opening marks into the next one), so the danda
            never floats free and "word ।" is canonicalised to "word।".
    split   leading marks, the word, and trailing marks become separate tokens; marks sit "tight" against the word.
    """
    words = text.split()
    merged = []  # whitespace words after merging stray punctuation into a neighbour
    pending_open = ""
    for w in words:
        lead, core, trail = split_punct(w)
        if not core:  # punctuation only
            if w[0] in PUNCT_OPENING:
                pending_open += w
            elif merged:
                merged[-1] += w
            else:
                merged.append(w)
            continue
        merged.append(pending_open + w)
        pending_open = ""
    if pending_open:
        merged.append(pending_open)
    out = []
    for w in merged:
        if policy == "attach":
            out.append((w, "space", split_punct(w)[1] == ""))
            continue
        lead, core, trail = split_punct(w)
        if not core:
            out.append((w, "space", True))
            continue
        if lead:
            out.append((lead, "space", True))
        out.append((core, "tight" if lead else "space", False))
        if trail:
            out.append((trail, "tight", True))
    return out


def join_tokens(tokens):
    """The canonical text of a token list (what a perfect reader would output)."""
    return "".join(("" if i == 0 or gap == "tight" else " ") + t for i, (t, gap, _) in enumerate(tokens))


# ---- corpus ------------------------------------------------------------------------------------------
_WIKI_HEADING = re.compile(r"^=+ .* =+$")


def line_kind(line):
    has_bn = any(is_bengali(c) and not is_digit(c) for c in line)
    has_en = any(c in string.ascii_letters for c in line)
    if has_bn and has_en:
        return "mixed"
    if has_bn:
        return "bengali"
    if has_en:
        return "english"
    return None


def in_val(line, val_percent):
    return zlib.crc32(line.encode("utf-8")) % 100 < val_percent


class Corpus:
    """Lines of the corpus folder, grouped by script and split into train/val by content hash (loaded once)."""

    def __init__(self, corpus_dir, val_percent, nukta_form, max_lines, drop_foreign=True):
        self.pools = {s: {"bengali": [], "english": [], "mixed": []} for s in ("train", "val")}
        self.en_words = []
        self.files = []
        self.dropped = {"heading": 0, "foreign_chars": 0}
        self.mixed_tokens = []  # natural words that contain both scripts, e.g. "Facebook-এ"
        root = Path(corpus_dir)
        n = 0
        if root.is_dir():
            for f in sorted(root.rglob("*.txt")):
                self.files.append(f)
                with open(f, "r", encoding="utf-8", errors="replace") as fh:
                    for raw in fh:
                        line = normalize_label(raw, nukta_form)
                        if _WIKI_HEADING.match(line):  # "== Heading ==" lines of Wikipedia plain-text extracts
                            self.dropped["heading"] += 1
                            continue
                        kind = line_kind(line)
                        if kind is None:
                            continue
                        if drop_foreign and has_foreign_chars(line):
                            self.dropped["foreign_chars"] += 1
                            continue
                        self.pools["val" if in_val(line, val_percent) else "train"][kind].append(line)
                        n += 1
                        if n >= max_lines:
                            break
                if n >= max_lines:
                    break
        for line in self.pools["train"]["mixed"]:
            self.mixed_tokens += [t for t in line.split() if line_kind(split_punct(t)[1]) == "mixed"]
        # English words to splice into Bengali text: from English lines and from the Latin words inside mixed lines
        for kind in ("english", "mixed"):
            for line in self.pools["train"][kind]:
                for w in line.split():
                    w = w.strip(string.punctuation)
                    if w.isascii() and w.isalpha() and 2 <= len(w) <= 14:
                        self.en_words.append(w)
                if len(self.en_words) > 200000:
                    break

    def size(self, split="train"):
        return {k: len(v) for k, v in self.pools[split].items()}


def chunk_line(line, rng, min_chars, max_chars):
    """A run of whole words from `line` with a random target length. None if no usable word exists."""
    words = line.split()
    if not words:
        return None
    target = rng.randint(min_chars, max_chars)
    for _ in range(8):
        i = rng.randrange(len(words))
        if len(words[i]) > max_chars:
            continue
        out = [words[i]]
        for w in words[i + 1:]:
            if len(" ".join(out + [w])) > target:
                break
            out.append(w)
        return " ".join(out)
    return None


class TextSampler:
    def __init__(self, corpus, split, mix, min_chars, max_chars):
        self.corpus, self.min_chars, self.max_chars = corpus, min_chars, max_chars
        self.pools = corpus.pools[split]
        self.split = split
        unknown = set(mix) - set(SYNTH_TEXT_KINDS)
        if unknown:
            raise ValueError(f"unknown text_mix kinds {sorted(unknown)}; allowed: {SYNTH_TEXT_KINDS}")
        self.kinds = [k for k in SYNTH_TEXT_KINDS if mix.get(k, 0) > 0]
        self.weights = [mix[k] for k in self.kinds]
        if not self.kinds:
            raise ValueError("text_mix has no kind with a positive weight")
        sizes = corpus.size(split)
        need = {"bengali": ["bengali"], "english": ["english"], "mixed": []}
        for kind in self.kinds:
            if kind in need and kind != "mixed" and not sizes[need[kind][0]]:
                raise ValueError(f"text_mix.{kind} > 0 but the corpus has no usable {kind} lines "
                                 f"in the {split} split (corpus files found: {len(corpus.files)}). Add corpus files or set its "
                                 "weight to 0.")
            if kind == "mixed" and not (sizes["mixed"] or (sizes["bengali"] and corpus.en_words)):
                raise ValueError(f"text_mix.mixed > 0 but the {split} split has neither mixed lines nor both Bengali "
                                 "and English lines. Add corpus files or set its weight to 0.")

    def choose_kind(self, rng):
        return rng.choices(self.kinds, self.weights)[0]

    def sample(self, rng, kind=None):
        """Returns (text, kind). Retries internally; raises RuntimeError only if the corpus is unusable."""
        for _ in range(20):
            k = kind or rng.choices(self.kinds, self.weights)[0]
            text = self._one(rng, k)
            if text:
                return text, k
        raise RuntimeError("could not draw any text; check corpus and text_mix")

    def _one(self, rng, kind):
        c = self.corpus
        pools = self.pools
        if kind == "numeric":
            return numeric_text(rng)
        if kind == "graphemes":
            return random_graphemes_line(rng, self.max_chars)
        if kind in ("bengali", "english"):
            return chunk_line(rng.choice(pools[kind]), rng, self.min_chars, self.max_chars)
        # mixed: prefer natural mixed lines half the time, otherwise splice English words into a Bengali chunk.
        # The result must really contain both scripts (a random chunk of a mixed line often has only one).
        if pools["mixed"] and (rng.random() < 0.5 or not (pools["bengali"] and c.en_words)):
            text = chunk_line(rng.choice(pools["mixed"]), rng, self.min_chars, self.max_chars)
            return text if text and line_kind(text) == "mixed" else None
        base = chunk_line(rng.choice(pools["bengali"]), rng, self.min_chars, self.max_chars)
        if not base:
            return None
        words = base.split()
        for _ in range(rng.randint(1, 2)):
            words.insert(rng.randint(0, len(words)), rng.choice(c.en_words))
        text = " ".join(words)
        return text if len(text) <= self.max_chars and line_kind(text) == "mixed" else None


    # ---- one word at a time (unit "word") ---------------------------------------------------------------
    def _mixed_word(self, rng):
        """A word that mixes scripts: a natural corpus one if there are enough, else English word + hyphen + Bengali suffix."""
        c = self.corpus
        if len(c.mixed_tokens) >= 50 and rng.random() < 0.7:
            return split_punct(rng.choice(c.mixed_tokens))[1]
        if c.en_words:
            return rng.choice(c.en_words) + "-" + rng.choice(BN_SUFFIXES)
        return None

    def sample_word(self, rng, kind=None, policy=DEFAULT_PUNCT, punct_only_share=0.0):
        """Returns (word text, kind). kind is 'punct' for a punctuation-only crop (split policy only)."""
        k = kind or self.choose_kind(rng)
        if policy == "split" and rng.random() < punct_only_share:
            return rng.choices(PUNCT_ONLY_CHOICES, PUNCT_ONLY_WEIGHTS)[0], "punct"
        if k == "mixed":
            w = self._mixed_word(rng)
            return (w, "mixed") if w else (None, k)
        for _ in range(30):
            text = self._one(rng, k)
            if not text:
                continue
            words = [t for t in tokenize(normalize_label(text), policy) if not t[2]]
            if k == "english":
                words = [t for t in words if line_kind(split_punct(t[0])[1]) == "english"]
            elif k == "bengali":
                words = [t for t in words if line_kind(split_punct(t[0])[1]) != "english"]
            if words:
                return rng.choice(words)[0], k
        return None, k
