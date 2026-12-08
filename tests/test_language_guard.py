"""Unit tests for Layer 1 Arabic guard, Layer 3 validators, and citation grounding."""

from __future__ import annotations

from langchain_core.documents import Document

from src.language.detector import ArabicLanguageGuard, UNSUPPORTED_LANGUAGE_MESSAGE_AR
from src.language.validator import build_verified_citations, validate_arabic_output_text
from src.retrieval.hydrator import HydratedParent
from src.schemas.models import GeneratedAnswerPayload


def test_accepts_pure_and_mixed_technical_arabic() -> None:
    for q in [
        "ما معنى لا إله إلا الله؟",
        "اشرح شروط كلمة التوحيد.",
        "إيه الفرق بين BM25 وDense Retrieval؟",
        "كيف يعمل الـReranker؟",
    ]:
        res = ArabicLanguageGuard.validate(q)
        assert res.is_valid_arabic is True, f"Should accept: {q}"


def test_rejects_english_only_queries() -> None:
    for q in [
        "What are the conditions of La ilaha illa Allah?",
        "Explain BM25 vs dense retrieval",
        "Summarize the nullifiers of Islam",
    ]:
        res = ArabicLanguageGuard.validate(q)
        assert res.is_valid_arabic is False
        assert res.reason == "english_only"
        assert res.rejection_message_ar == UNSUPPORTED_LANGUAGE_MESSAGE_AR


def test_accepts_short_arabic_clarification_reply() -> None:
    res = ArabicLanguageGuard.validate("نعم", has_pending_clarification=True)
    assert res.is_valid_arabic is True


def test_citation_validator_filters_invented_parent_ids() -> None:
    doc = Document(
        page_content="[شرح المؤلف] العلم بمعناها نفيًا وإثباتًا.",
        metadata={
            "parent_id": "PARENT_SEC_03_TOPIC_01",
            "section_id": "SEC_03",
            "section_title": "شروط لا إله إلا الله",
            "subsection_id": None,
            "topic_id": "SEC_03_TOPIC_01",
            "retrieval_title": "العلم",
            "source_page_start": 27,
            "source_page_end": 28,
            "block_types": ["explanation", "hadith"],
            "block_ids": ["SEC_03_TOPIC_01_BLOCK_001"],
            "references": [{"text": "(١) صحيح مسلم", "source_page": 27}],
        },
    )
    hp = HydratedParent(parent_id="PARENT_SEC_03_TOPIC_01", document=doc, score=0.92, matching_child_count=1)
    payload = GeneratedAnswerPayload(
        has_sufficient_evidence=True,
        answer_ar="الشرط الأول من شروط لا إله إلا الله هو العلم بمعناها نفيًا وإثباتًا.",
        cited_parent_ids=["PARENT_SEC_03_TOPIC_01", "INVENTED_FAKE_ID"],
    )
    citations = build_verified_citations(payload, [hp])
    assert len(citations) == 1
    assert citations[0].parent_id == "PARENT_SEC_03_TOPIC_01"
    assert citations[0].page_start == 27
    assert citations[0].page_end == 28
    assert validate_arabic_output_text(payload.answer_ar) is True
