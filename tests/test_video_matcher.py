"""Unit tests for the Topic-Scoped Deterministic Video State Machine."""

from __future__ import annotations

from src.config.settings import load_video_catalog
from src.recommendations.video_matcher import VideoRecommendationStateMachine
from src.schemas.state import VideoSessionState


def _make_matcher() -> VideoRecommendationStateMachine:
    return VideoRecommendationStateMachine(
        catalog=load_video_catalog(),
        debate_turn_threshold=10,
        knowledge_limitation_threshold=0.30,
    )


def test_guardrails_block_clarification_unsupported_and_sec01() -> None:
    matcher = _make_matcher()
    vs = VideoSessionState()

    assert matcher.evaluate(query="محتاج فيديو", status="clarification_needed", video_state=vs) == []
    assert matcher.evaluate(query="video please", status="unsupported_language", video_state=vs) == []
    assert matcher.evaluate(query="من مؤلف الكتاب؟", status="answered", video_state=vs, dominant_section_id="SEC_01") == []


def test_explicit_request_triggers_and_blocks_repeat_in_same_topic_and_session() -> None:
    matcher = _make_matcher()
    vs = VideoSessionState()

    res1 = matcher.evaluate(
        query="محتاج فيديو يوضح لي شروط لا إله إلا الله",
        status="answered",
        video_state=vs,
        dominant_section_id="SEC_03",
    )
    assert len(res1) == 1
    assert res1[0].video_id == "VIDEO_CONDITIONS_01"
    assert res1[0].trigger_reason == "explicit_request"
    assert vs.topic_video_recommended is True
    assert "VIDEO_CONDITIONS_01" in vs.shown_video_ids

    # Second explicit request on same topic must return []
    res2 = matcher.evaluate(
        query="ابعتلي فيديو تاني عن الشروط",
        status="answered",
        video_state=vs,
        dominant_section_id="SEC_03",
    )
    assert res2 == []

    # Topic shift resets loop, then shifting back to SEC_03 still respects session-wide shown_video_ids
    matcher.evaluate(query="ما هي فضائل لا إله إلا الله؟", status="answered", video_state=vs, dominant_section_id="SEC_02")
    assert vs.active_topic == "TOPIC_VIRTUES"
    assert vs.same_topic_turn_count == 1
    assert vs.topic_video_recommended is False

    res_back = matcher.evaluate(
        query="فيديو عن شروط التوحيد",
        status="answered",
        video_state=vs,
        dominant_section_id="SEC_03",
    )
    assert res_back == []


def test_10_turn_debate_loop_and_topic_shift_reset() -> None:
    matcher = _make_matcher()
    vs = VideoSessionState()

    # Turns 1..9 in TOPIC_MEANING without explicit request or limitation -> no video
    for i in range(1, 10):
        res = matcher.evaluate(
            query=f"ما معنى لا إله إلا الله سؤال {i}",
            status="answered",
            video_state=vs,
            dominant_section_id="SEC_04",
        )
        assert res == []
        assert vs.same_topic_turn_count == i

    # Turn 10 with confusion marker fires debate_loop_10_turns
    res10 = matcher.evaluate(
        query="برضو مش فاهم يعني إيه لا إله إلا الله",
        status="answered",
        video_state=vs,
        dominant_section_id="SEC_04",
    )
    assert len(res10) == 1
    assert res10[0].video_id == "VIDEO_MEANING_01"
    assert res10[0].trigger_reason == "debate_loop_10_turns"

    # Shifting to TOPIC_NULLIFIERS completely resets same_topic_turn_count & topic_video_recommended
    res_shift = matcher.evaluate(
        query="ما هي نواقض لا إله إلا الله؟",
        status="answered",
        video_state=vs,
        dominant_section_id="SEC_05",
    )
    assert res_shift == []
    assert vs.active_topic == "TOPIC_NULLIFIERS"
    assert vs.same_topic_turn_count == 1
    assert vs.topic_video_recommended is False


def test_knowledge_limitation_triggers_with_scope_note() -> None:
    matcher = _make_matcher()
    vs = VideoSessionState()

    res = matcher.evaluate(
        query="اشرح كل تفاصيل نواقض الإسلام بالتفصيل الكامل",
        status="insufficient_evidence",
        video_state=vs,
        dominant_section_id="SEC_05",
        top_reranker_score=0.22,
    )
    assert len(res) == 1
    assert res[0].video_id == "VIDEO_NULLIFIERS_01"
    assert res[0].trigger_reason == "knowledge_limitation"
    assert res[0].scope_note_ar is not None
