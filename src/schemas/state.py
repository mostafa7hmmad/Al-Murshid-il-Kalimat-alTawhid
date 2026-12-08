"""Conversation and topic-scoped video state models."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from src.schemas.models import BookCitation, RecommendedVideo


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PendingClarification(BaseModel):
    """Tracks an active single-round clarification question waiting on user input."""

    original_query_ar: str
    clarification_question_ar: str
    round_count: int = 1
    created_at: str = Field(default_factory=_utc_now_iso)


class VideoSessionState(BaseModel):
    """Topic-scoped deterministic state machine tracking video recommendation eligibility."""

    active_topic: str | None = None
    same_topic_turn_count: int = 0
    topic_video_recommended: bool = False
    shown_video_ids: list[str] = Field(default_factory=list)
    recent_topic_queries: list[str] = Field(default_factory=list)


class ConversationTurn(BaseModel):
    """Single user or assistant turn stored in session history."""

    role: Literal["user", "assistant"]
    content_ar: str
    status: str | None = None
    citations: list[BookCitation] = Field(default_factory=list)
    recommended_resources: list[RecommendedVideo] = Field(default_factory=list)
    timestamp: str = Field(default_factory=_utc_now_iso)


class ConversationState(BaseModel):
    """Complete per-session state managed by the backend orchestrator."""

    session_id: str
    turns: list[ConversationTurn] = Field(default_factory=list)
    pending_clarification: PendingClarification | None = None
    video_state: VideoSessionState = Field(default_factory=VideoSessionState)
    persona_introduced: bool = False
    shown_identity_kinds: list[str] = Field(default_factory=list)
