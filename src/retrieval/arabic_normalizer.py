"""Arabic text cleaning and BM25 lexical normalization preserving negation particles."""

from __future__ import annotations

import re


_MD_BOLD_RE = re.compile(r"\*\*")
_MD_BULLET_RE = re.compile(r"^\s*\\\*\s*", re.MULTILINE)
_SUP_TAG_RE = re.compile(r"</?sup>", re.IGNORECASE)
_TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL_RE = re.compile(r"\u0640+")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_PUNCT_AND_BRACKETS_RE = re.compile(r"[﴿﴾«»\(\)\[\]\{\}.,،؛:!؟?\-\u2013\u2014\"'`~/\\]+")

_ALEF_MAP = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ى": "ي",
    "ة": "ه",
    "٠": "0",
    "١": "1",
    "٢": "2",
    "٣": "3",
    "٤": "4",
    "٥": "5",
    "٦": "6",
    "٧": "7",
    "٨": "8",
    "٩": "9",
})


def clean_display_text(text: str) -> str:
    """Clean Markdown/HTML tags while preserving Arabic diacritics, verses, and footnote markers."""
    cleaned = _MD_BOLD_RE.sub("", text)
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    cleaned = _SUP_TAG_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def normalize_for_bm25(text: str) -> str:
    """Normalize Arabic text for BM25 without stripping negation/exception words (لا، إلا)."""
    cleaned = clean_display_text(text)
    cleaned = _TASHKEEL_RE.sub("", cleaned)
    cleaned = _TATWEEL_RE.sub("", cleaned)
    cleaned = cleaned.translate(_ALEF_MAP)
    cleaned = _PUNCT_AND_BRACKETS_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip().lower()


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize normalized Arabic/mixed-technical text into BM25 terms."""
    norm = normalize_for_bm25(text)
    return [tok for tok in norm.split() if tok]
