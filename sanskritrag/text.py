"""Devanagari text handling: cleanup, quality checks, transliteration and tokens.

The "loose key" is the backbone of lexical search. Text is transliterated to IAST
and folded to plain ASCII, so कालीदास, कालिदास, kālidāsa, kAlidAsa and kalidasa
all meet at "kalidasa". That absorbs vowel-length differences, OCR slips and
however the reader chose to type the query.
"""

from __future__ import annotations

import re
import unicodedata

from indic_transliteration import sanscript

DEVA = re.compile(r"[\u0900-\u097F]")
DEVA_WORD = re.compile(r"[\u0900-\u0963\u0966-\u097F]+")
IAST_MARKS = set("āīūṛṝḷḹṅñṭḍṇśṣṃḥĀĪŪṚṜḶṄÑṬḌṆŚṢṂḤ")
WORD = re.compile(r"[\w\u0900-\u0963\u0966-\u097F]+")
SENTENCE_END = re.compile(r"(?<=[।॥?!])\s+|(?<=\.)\s+(?=[A-Z\u0900-\u097F(])")
# Characters that pypdf emits when a Devanagari font has no proper Unicode map.
JUNK = re.compile(r"[\u0100-\u02FF\uE000-\uF8FF\uFFFD]")

STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "to",
    "in",
    "is",
    "was",
    "who",
    "what",
    "why",
    "how",
    "did",
    "does",
    "do",
    "and",
    "or",
    "for",
    "with",
    "on",
    "at",
    "by",
    "from",
    "which",
    "when",
    "where",
    "that",
    "this",
    "story",
    "tell",
    "me",
    "about",
    "please",
    "explain",
    "are",
    "were",
    "his",
    "her",
    "their",
    "say",
    "said",
    "really",
    "one",
    "into",
    "after",
    "there",
    # Sanskrit particles and question words
    "इति",
    "च",
    "न",
    "एव",
    "अपि",
    "तत्",
    "सः",
    "सा",
    "कः",
    "किम्",
    "का",
    "खलु",
    "कथम्",
    "कति",
    "कुत्र",
    "किमर्थम्",
    "कदा",
    "वा",
    "तु",
    "हि",
    "आसीत्",
    "भवति",
    # Hindi function words
    "क्या",
    "कौन",
    "क्यों",
    "कैसे",
    "कब",
    "कहाँ",
    "से",
    "के",
    "की",
    "को",
    "ने",
    "में",
    "पर",
    "है",
    "हैं",
    "था",
    "थे",
    "थी",
    "और",
    "यह",
    "वह",
    "लोग",
    "दिया",
    "किया",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u200c", "").replace("\u200d", "")
    # Vedic accent marks: OCR often invents them, and they are not used in search.
    text = re.sub(r"[\u0951-\u0954]", "", text)
    # OCR and typists use "|" or "||" for the danda.
    text = re.sub(r"(?<=[\u0900-\u097F\s])\|\|", "॥", text)
    text = re.sub(r"(?<=[\u0900-\u097F\s])\|(?!\|)", "।", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def devanagari_share(text: str) -> float:
    letters = [c for c in text if c.isalpha() or unicodedata.category(c) in ("Mn", "Mc")]
    if not letters:
        return 0.0
    return sum(1 for c in letters if DEVA.match(c)) / len(letters)


def text_quality(text: str) -> dict[str, float]:
    """Signals that a PDF text layer has broken Devanagari.

    Broken layers drop conjuncts (no consonant-virama-consonant sequences), leave
    vowel signs stranded at word starts, and insert symbols from unrelated blocks.
    """
    words = DEVA_WORD.findall(text)
    if not words:
        return {"words": 0, "orphan": 0.0, "conjuncts": 0.0, "junk": 0.0}
    orphan = sum(1 for w in words if unicodedata.category(w[0]) in ("Mn", "Mc")) / len(words)
    conj = len(re.findall(r"[\u0915-\u0939]\u094D[\u0915-\u0939]", text)) / len(words)
    junk = len(JUNK.findall(text)) / max(len(text), 1)
    return {"words": len(words), "orphan": orphan, "conjuncts": conj, "junk": junk}


def is_garbled(text: str) -> bool:
    q = text_quality(text)
    if q["words"] < 15:
        return False
    return q["orphan"] > 0.05 or q["junk"] > 0.01 or q["conjuncts"] < 0.03


def to_iast(text: str) -> str:
    return sanscript.transliterate(text, sanscript.DEVANAGARI, sanscript.IAST)


def fold(text: str) -> str:
    """Lowercase ASCII skeleton of any Latin text, diacritics removed."""
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower()


def loose_key(text: str) -> str:
    """Script-independent form used for fuzzy lexical matching."""
    latin = fold(to_iast(text)) if DEVA.search(text) else fold(text)
    latin = re.sub(r"[^a-z0-9\s]", " ", latin)
    # Common doublings that vary between OCR, typing and transliteration schemes.
    latin = latin.replace("aa", "a").replace("ii", "i").replace("uu", "u").replace("ee", "i").replace("oo", "u")
    latin = re.sub(r"([bcdfghjklmnpqrstvwxyz])h", r"\1", latin)  # kh/k, sh/s, th/t...
    latin = latin.replace("w", "v").replace("ri", "r")  # people type "ri" for ṛ
    return re.sub(r"\s+", " ", latin).strip()


def detect_scheme(query: str) -> str:
    if DEVA.search(query):
        return "devanagari"
    if any(c in IAST_MARKS for c in query):
        return "iast"
    words = re.findall(r"[A-Za-z]+", query)
    if not words:
        return "other"
    content = [w for w in words if w.lower() not in STOPWORDS]
    # Harvard-Kyoto / ITRANS use capitals mid-word (kAlidAsa, rAma).
    if any(re.search(r"[a-z][AIURMHGJTDNS]", w) for w in content):
        return "hk"
    return "latin"


def to_devanagari(query: str) -> str | None:
    scheme = detect_scheme(query)
    if scheme == "iast":
        return sanscript.transliterate(query, sanscript.IAST, sanscript.DEVANAGARI)
    if scheme == "hk":
        return sanscript.transliterate(query, sanscript.HK, sanscript.DEVANAGARI)
    return None


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text) if w.lower() not in STOPWORDS and not w.isdigit()]


def char_ngrams(text: str, sizes: tuple[int, ...] = (3, 4)) -> list[str]:
    """Character n-grams of the loose key, per word. Sandhi glues words together;
    n-grams still overlap across the join, plain word matching does not."""
    grams: list[str] = []
    kept = " ".join(t for t in WORD.findall(text) if t.lower() not in STOPWORDS)
    for w in loose_key(kept).split():
        if len(w) < 2:
            continue
        padded = f"_{w}_"
        for n in sizes:
            grams.extend(padded[i : i + n] for i in range(max(1, len(padded) - n + 1)))
    return grams


def sentences(text: str) -> list[str]:
    out = []
    for para in re.split(r"\n{2,}", text):
        para = para.replace("\n", " ").strip()
        out.extend(s.strip() for s in SENTENCE_END.split(para) if s.strip())
    return out


def key_words(text: str) -> list[str]:
    """Loose forms of the content words in a text (stop words removed)."""
    kept = " ".join(t for t in WORD.findall(text) if t.lower() not in STOPWORDS)
    return [w for w in loose_key(kept).split() if len(w) >= 3]


def _grams(word: str) -> set[str]:
    padded = f"_{word}_"
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def word_coverage(query: str, passage: str, weight=None) -> float:
    """Share of the query's content words found in the passage, allowing for
    inflection and sandhi: a word counts if most of its trigrams sit inside one
    passage word. ``weight`` maps a word to its importance (default: length)."""
    q_words = list(dict.fromkeys(key_words(query)))
    if not q_words:
        return 0.0
    p_words = key_words(passage)
    # Also try neighbouring words joined, for compounds the passage writes apart.
    joined = [a + b for a, b in zip(p_words, p_words[1:], strict=False)]
    p_grams = [_grams(w) for w in set(p_words + joined)]
    total = found = 0.0
    for w in q_words:
        g = _grams(w)
        wt = weight(w) if weight else len(w)
        total += wt
        if any(len(g & pg) / len(g) >= 0.6 for pg in p_grams):
            found += wt
    return found / total if total else 0.0
