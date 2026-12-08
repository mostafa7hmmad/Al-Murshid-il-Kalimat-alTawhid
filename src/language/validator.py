"""Output sanitization, language validation, and internal BookCitation hydration."""

from __future__ import annotations

import re
from typing import Literal

from src.retrieval.hydrator import HydratedParent
from src.schemas.models import BookCitation, GeneratedAnswerPayload


_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_THOUGHT_TAG_RE = re.compile(r"<(?:think|thought|thinking|reasoning)>.*?</(?:think|thought|thinking|reasoning)>", re.DOTALL | re.IGNORECASE)
_INTERNAL_ID_RE = re.compile(r"\(?\b(?:PARENT_SEC_[A-Z0-9_]+|SEC_0[1-5](?:_[A-Z0-9_]+)+)\b\)?")
_THINKING_PREFIX_RE = re.compile(r"^(?:Thinking Process|Internal Reasoning|التفكير|خطوات التفكير)\s*:\s*.*?\n\n", re.DOTALL | re.IGNORECASE)
_ZUBDAH_TYPO_RE = re.compile(
    r"\bز[\u064B-\u065F]*ب[\u064B-\u065F]*ر[\u064B-\u065F]*ة(?=\s+(?:دعوة|الدعوة|الرسل|الرسالة|التوحيد|الكلام|المسألة))"
)


def sanitize_final_answer(text: str) -> str:
    """Strip any leaked thinking traces, internal Parent/Chunk IDs, or debug tags."""
    cleaned = _THOUGHT_TAG_RE.sub("", text or "")
    cleaned = _THINKING_PREFIX_RE.sub("", cleaned)
    cleaned = _INTERNAL_ID_RE.sub("", cleaned)
    cleaned = _ZUBDAH_TYPO_RE.sub("زُبدة", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def validate_arabic_output_text(text: str, min_arabic_chars: int = 8, min_ratio: float = 0.45) -> bool:
    """Verify generated Arabic user-facing text substantially uses Arabic script."""
    ar_cnt = len(_ARABIC_CHAR_RE.findall(text or ""))
    la_cnt = len(_LATIN_CHAR_RE.findall(text or ""))
    total = ar_cnt + la_cnt
    if total == 0:
        return False
    return ar_cnt >= min_arabic_chars and (ar_cnt / total) >= min_ratio


def validate_response_language(text: str, user_language: Literal["ar", "en"]) -> bool:
    """Validate response matches expected user language ('ar' or 'en')."""
    if user_language == "ar":
        return validate_arabic_output_text(text, min_arabic_chars=6, min_ratio=0.35)
    la_cnt = len(_LATIN_CHAR_RE.findall(text or ""))
    return la_cnt >= 10


def build_verified_citations(
    payload: GeneratedAnswerPayload,
    hydrated_parents: list[HydratedParent],
) -> list[BookCitation]:
    """Hydrate internal BookCitation records strictly from retrieved Parent Documents."""
    if not hydrated_parents or not payload.has_sufficient_evidence or not payload.is_in_domain:
        return []

    parent_map = {hp.parent_id: hp.document for hp in hydrated_parents}
    valid_ids = [pid for pid in payload.cited_parent_ids if pid in parent_map]

    ordered_ids = list(dict.fromkeys(valid_ids))
    if not ordered_ids:
        ordered_ids = [hydrated_parents[0].parent_id]

    citations: list[BookCitation] = []
    for pid in ordered_ids:
        doc = parent_map[pid]
        m = doc.metadata
        footnotes = [
            f"{ref['text']} (ص {ref.get('source_page', m['source_page_start'])})"
            for ref in (m.get("references") or [])
        ]
        citations.append(
            BookCitation(
                parent_id=pid,
                section_id=m["section_id"],
                section_title=m["section_title"],
                subsection_title=m.get("subsection_title"),
                topic_id=m.get("topic_id"),
                topic_title=m["retrieval_title"],
                page_start=int(m["source_page_start"]),
                page_end=int(m["source_page_end"]),
                content_types=list(m.get("block_types") or []),
                block_ids=list(m.get("block_ids") or []),
                footnotes=footnotes,
            )
        )
    return citations
