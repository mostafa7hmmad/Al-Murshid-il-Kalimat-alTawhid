"""Structured Pydantic schemas for query understanding, generation, citations, and responses."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class LanguageCheckResult(BaseModel):
    """Outcome of script/language inspection."""

    is_valid_arabic: bool
    user_language: Literal["ar", "en"] = "ar"
    reason: Literal["arabic_valid", "mixed_technical_arabic", "english_only", "empty_or_non_alpha"]
    arabic_char_count: int = 0
    latin_char_count: int = 0
    arabic_ratio: float = 0.0
    rejection_message_ar: str | None = None


class ClarificationDecision(BaseModel):
    """Structured output returned by Query Understanding (intent, language, clarity, Arabic search query)."""

    intent: Literal["aqeedah", "identity", "out_of_domain"] = "aqeedah"
    user_language: Literal["ar", "en"] = "ar"
    has_islamic_greeting: bool = False
    decision: Literal["clear", "ambiguous", "resolved", "topic_switch", "out_of_domain", "identity"] = "clear"
    needs_clarification: bool = False
    is_topic_switch: bool = False
    clarification_question: str | None = None
    clarification_question_ar: str | None = None
    search_query_ar: str | None = None
    resolved_query_ar: str | None = None
    ambiguity_reason_internal: str | None = None

    @model_validator(mode="after")
    def _sync_fields(self) -> "ClarificationDecision":
        if self.clarification_question and not self.clarification_question_ar:
            self.clarification_question_ar = self.clarification_question
        elif self.clarification_question_ar and not self.clarification_question:
            self.clarification_question = self.clarification_question_ar

        if self.search_query_ar and not self.resolved_query_ar:
            self.resolved_query_ar = self.search_query_ar
        elif self.resolved_query_ar and not self.search_query_ar:
            self.search_query_ar = self.resolved_query_ar
        return self


class BookCitation(BaseModel):
    """Verified internal book citation hydrated from SQLite Parent Docstore."""

    parent_id: str
    section_id: str
    section_title: str
    subsection_title: str | None = None
    topic_id: str | None = None
    topic_title: str
    page_start: int
    page_end: int
    content_types: list[str] = Field(default_factory=list)
    block_ids: list[str] = Field(default_factory=list)
    footnotes: list[str] = Field(default_factory=list)


class GeneratedAnswerPayload(BaseModel):
    """Structured output returned by Answer Generation LLM."""

    is_in_domain: bool = True
    has_sufficient_evidence: bool = True
    answer: str = ""
    answer_ar: str = ""
    cited_parent_ids: list[str] = Field(default_factory=list)
    evidence_notes_ar: str | None = None
    user_confused_flag: bool = False
    knowledge_limitation_flag: bool = False
    recommended_video_id: str | None = None

    @model_validator(mode="after")
    def _sync_answer(self) -> "GeneratedAnswerPayload":
        if self.answer and not self.answer_ar:
            self.answer_ar = self.answer
        elif self.answer_ar and not self.answer:
            self.answer = self.answer_ar
        return self


class RecommendedVideo(BaseModel):
    """Supplementary educational YouTube video recommendation with trigger context."""

    video_id: str
    topic_key: str
    title: str
    speaker: str
    duration: str
    url: str
    description: str
    scope_note_ar: str | None = None
    trigger_reason: Literal["llm_selected", "explicit_request", "debate_loop_10_turns", "knowledge_limitation"] = "llm_selected"
    transition_message_ar: str = ""


class ChatResponse(BaseModel):
    """Unified response contract returned by the backend orchestrator to the frontend."""

    session_id: str
    status: Literal[
        "answered",
        "clarification_needed",
        "out_of_domain",
        "unsupported_language",
        "insufficient_evidence",
        "error",
    ]
    response_language: Literal["ar", "en"] = "ar"
    message_ar: str
    resolved_query_ar: str | None = None
    citations: list[BookCitation] = Field(default_factory=list)
    recommended_resources: list[RecommendedVideo] = Field(default_factory=list)
    error_detail_internal: str | None = None
    latency_ms: dict[str, float] = Field(default_factory=dict)
    debug_diagnostics: dict[str, Any] = Field(default_factory=dict)
