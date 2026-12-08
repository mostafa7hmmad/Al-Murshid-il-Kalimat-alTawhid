"""Topic-scoped deterministic state machine for recommending the 6 predefined YouTube videos."""

from __future__ import annotations

import re

from src.config.settings import VideoCatalogEntry
from src.retrieval.arabic_normalizer import tokenize_for_bm25
from src.schemas.models import RecommendedVideo
from src.schemas.state import VideoSessionState


_EXPLICIT_VIDEO_PATTERNS = (
    "فيديو",
    "مقطع",
    "درس",
    "محاضرة",
    "محاضره",
    "شرح مرئي",
    "مرئي",
    "يوتيوب",
    "youtube",
    "شاهد",
    "مشاهدة",
    "اسمع",
)

_CONFUSION_MARKERS = (
    "مش فاهم",
    "غير فاهم",
    "لا افهم",
    "لم افهم",
    "بس برضو",
    "برضو",
    "ازاي يعني",
    "إزاي يعني",
    "كيف يعني",
    "مش مقتنع",
    "غير مقتنع",
    "مش واضح",
    "غير واضح",
    "لسه مش",
    "ما زلت",
    "اعيد",
    "تاني",
)

_TRANSITION_MESSAGES: dict[str, str] = {
    "llm_selected": "",
    "explicit_request": "",
    "debate_loop_10_turns": "",
    "knowledge_limitation": "",
}

_PILLAR_KEYWORDS = ("ركن", "ركني", "اركان", "النفي والاثبات", "النفي", "الاثبات")
_MEANING_KEYWORDS = ("معنى", "مدلول", "تفسير", "لا معبود", "توحيد الالوهية", "المعبود")
_CONDITION_KEYWORDS = (
    "شرط", "شروط", "العلم", "اليقين", "الاخلاص", "الصدق", "المحبة", "القبول", "الانقياد",
)
_NULLIFIER_KEYWORDS = (
    "ناقض", "نواقض", "شرك", "وسائط", "تكفير", "السحر", "سحر", "الاستهزاء", "مظاهرة", "الاعراض", "ردة",
)
_VIRTUE_KEYWORDS = ("فضل", "فضائل", "الكلمة الطيبة", "القول الثابت", "العهد", "العروة الوثقى", "دعوة الحق", "احسن الحسنات")
_BROAD_OVERVIEW_KEYWORDS = ("لخص الكتاب", "ملخص الكتاب", "نظرة شاملة", "شامل", "منهج الكتاب", "أقسام الكتاب", "اقسام الكتاب")


def _normalize_lite(text: str) -> str:
    return " ".join(tokenize_for_bm25(text))


def _contains_any(norm_text: str, terms: tuple[str, ...]) -> bool:
    return any(_normalize_lite(t) in norm_text for t in terms)


def _max_token_overlap(current_query: str, prior_queries: list[str]) -> float:
    curr_tokens = set(tokenize_for_bm25(current_query))
    if not curr_tokens or not prior_queries:
        return 0.0
    best = 0.0
    for pq in prior_queries:
        ptoks = set(tokenize_for_bm25(pq))
        if not ptoks:
            continue
        jaccard = len(curr_tokens & ptoks) / len(curr_tokens | ptoks)
        if jaccard > best:
            best = jaccard
    return best


class VideoRecommendationStateMachine:
    """Evaluates topic-scoped single-shot recommendations under strict guardrails."""

    def __init__(
        self,
        catalog: list[VideoCatalogEntry],
        debate_turn_threshold: int = 10,
        knowledge_limitation_threshold: float = 0.30,
    ) -> None:
        self.by_topic: dict[str, VideoCatalogEntry] = {
            entry.topic_key: entry for entry in catalog
        }
        self.debate_turn_threshold = debate_turn_threshold
        self.knowledge_limitation_threshold = knowledge_limitation_threshold

    def resolve_topic(
        self,
        query: str,
        dominant_section_id: str | None,
        retrieved_section_ids: list[str] | None = None,
    ) -> str | None:
        """Map the current turn strictly to one of the 6 topics or None if outside scope."""
        norm_q = _normalize_lite(query)

        # Check broad multi-pillar overview -> TOPIC_COMPREHENSIVE
        axis_hits = sum([
            _contains_any(norm_q, _MEANING_KEYWORDS),
            _contains_any(norm_q, _PILLAR_KEYWORDS),
            _contains_any(norm_q, _CONDITION_KEYWORDS),
            _contains_any(norm_q, _NULLIFIER_KEYWORDS),
        ])
        if _contains_any(norm_q, _BROAD_OVERVIEW_KEYWORDS) or axis_hits >= 2:
            return "TOPIC_COMPREHENSIVE"

        # If retrieved Parents strongly span >=2 distinct core sections (excluding SEC_01/02)
        if retrieved_section_ids:
            core_secs = {s for s in retrieved_section_ids if s in {"SEC_03", "SEC_04", "SEC_05"}}
            if len(core_secs) >= 2 and not _contains_any(norm_q, _VIRTUE_KEYWORDS):
                return "TOPIC_COMPREHENSIVE"

        # Dominant section priority (unless SEC_01 intro)
        if dominant_section_id == "SEC_02":
            return "TOPIC_VIRTUES"
        if dominant_section_id == "SEC_03":
            return "TOPIC_CONDITIONS"
        if dominant_section_id == "SEC_05":
            return "TOPIC_NULLIFIERS"
        if dominant_section_id == "SEC_04":
            if _contains_any(norm_q, _PILLAR_KEYWORDS):
                return "TOPIC_PILLARS"
            return "TOPIC_MEANING"
        if dominant_section_id == "SEC_01":
            # Only map SEC_01 if query explicitly asks about one of the 6 topics
            if _contains_any(norm_q, _VIRTUE_KEYWORDS):
                return "TOPIC_VIRTUES"
            if _contains_any(norm_q, _CONDITION_KEYWORDS):
                return "TOPIC_CONDITIONS"
            if _contains_any(norm_q, _PILLAR_KEYWORDS):
                return "TOPIC_PILLARS"
            if _contains_any(norm_q, _MEANING_KEYWORDS):
                return "TOPIC_MEANING"
            if _contains_any(norm_q, _NULLIFIER_KEYWORDS):
                return "TOPIC_NULLIFIERS"
            return None

        # Fallback when retrieval returned weak/empty evidence (e.g., insufficient_evidence)
        if _contains_any(norm_q, _VIRTUE_KEYWORDS):
            return "TOPIC_VIRTUES"
        if _contains_any(norm_q, _CONDITION_KEYWORDS):
            return "TOPIC_CONDITIONS"
        if _contains_any(norm_q, _PILLAR_KEYWORDS):
            return "TOPIC_PILLARS"
        if _contains_any(norm_q, _NULLIFIER_KEYWORDS):
            return "TOPIC_NULLIFIERS"
        if _contains_any(norm_q, _MEANING_KEYWORDS):
            return "TOPIC_MEANING"
        return None

    def evaluate(
        self,
        *,
        query: str,
        status: str,
        video_state: VideoSessionState,
        dominant_section_id: str | None = None,
        retrieved_section_ids: list[str] | None = None,
        top_reranker_score: float = 1.0,
        user_confused_flag: bool = False,
        llm_limitation_flag: bool = False,
    ) -> list[RecommendedVideo]:
        """Evaluate state machine rules and return 0 or 1 RecommendedVideo."""
        # Hard Guardrail 1: Exclude clarification, unsupported language, and errors
        if status in {"clarification_needed", "unsupported_language", "error"}:
            return []

        current_topic = self.resolve_topic(
            query=query,
            dominant_section_id=dominant_section_id,
            retrieved_section_ids=retrieved_section_ids,
        )
        if current_topic is None or current_topic not in self.by_topic:
            return []

        # Topic-Scoped State & Full Loop Reset Rule
        if current_topic != video_state.active_topic:
            video_state.active_topic = current_topic
            video_state.same_topic_turn_count = 1
            video_state.topic_video_recommended = False
            video_state.recent_topic_queries = [query]
        else:
            video_state.same_topic_turn_count += 1
            video_state.recent_topic_queries.append(query)

        mapped_video = self.by_topic[current_topic]

        # Hard Guardrail 3: Single-shot per topic & session-wide deduplication
        if video_state.topic_video_recommended:
            return []
        if mapped_video.video_id in video_state.shown_video_ids:
            return []

        norm_q = _normalize_lite(query)

        # Exclusive Trigger Evaluation (priority order: explicit -> knowledge_limitation -> debate_loop)
        trigger_reason: str | None = None

        # Option 1: Explicit user request
        if _contains_any(norm_q, _EXPLICIT_VIDEO_PATTERNS) or re.search(r"فيديو|يوتيوب|محاضرة|درس\s+مرئي", query):
            trigger_reason = "explicit_request"

        # Option 3: Knowledge limitation
        elif (
            status == "insufficient_evidence"
            or llm_limitation_flag
            or top_reranker_score < self.knowledge_limitation_threshold
        ):
            trigger_reason = "knowledge_limitation"

        # Option 2: 10-turn comprehension / debate threshold
        elif video_state.same_topic_turn_count >= self.debate_turn_threshold:
            has_confusion_marker = _contains_any(norm_q, _CONFUSION_MARKERS)
            overlap = _max_token_overlap(query, video_state.recent_topic_queries[:-1])
            if user_confused_flag or has_confusion_marker or overlap >= 0.45:
                trigger_reason = "debate_loop_10_turns"

        if trigger_reason is None:
            return []

        # Commit single-shot recommendation
        video_state.topic_video_recommended = True
        video_state.shown_video_ids.append(mapped_video.video_id)

        return [
            RecommendedVideo(
                video_id=mapped_video.video_id,
                topic_key=mapped_video.topic_key,
                title=mapped_video.title,
                speaker=mapped_video.speaker,
                duration=mapped_video.duration,
                url=mapped_video.url,
                description=mapped_video.description,
                scope_note_ar=mapped_video.scope_note_ar,
                trigger_reason=trigger_reason,  # type: ignore[arg-type]
                transition_message_ar=_TRANSITION_MESSAGES[trigger_reason],
            )
        ]
