"""Unit tests for ChatOrchestrator domain routing, identity handling, clarification, and video flow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

from src.app.orchestrator import ChatOrchestrator
from src.config.settings import Settings, load_video_catalog
from src.recommendations.video_matcher import VideoRecommendationStateMachine
from src.retrieval.hybrid_retriever import FusedChildCandidate
from src.retrieval.hydrator import HydratedParent, RetrievalBundle
from src.schemas.models import ClarificationDecision, GeneratedAnswerPayload


class _FakeClarifier:
    def run(self, user_input: str, turns: Any, pending: Any) -> ClarificationDecision:
        if user_input.strip() == "ما هو الرابع؟" and pending is None:
            return ClarificationDecision(
                intent="aqeedah",
                user_language="ar",
                decision="ambiguous",
                needs_clarification=True,
                clarification_question="هل تقصد الشرط الرابع أم الناقض الرابع؟",
            )
        if pending is not None:
            return ClarificationDecision(
                intent="aqeedah",
                user_language="ar",
                decision="resolved",
                needs_clarification=False,
                search_query_ar="ما هو الناقض الرابع من نواقض الإسلام؟",
            )
        if "Tawheed" in user_input:
            return ClarificationDecision(
                intent="aqeedah",
                user_language="en",
                decision="clear",
                needs_clarification=False,
                search_query_ar="ما هو التوحيد؟",
            )
        return ClarificationDecision(
            intent="aqeedah",
            user_language="ar",
            decision="clear",
            needs_clarification=False,
            search_query_ar=user_input,
        )


class _FakeGenerator:
    def run(
        self,
        active_query: str,
        retrieved_context: str,
        turns: Any,
        user_language: str = "ar",
    ) -> GeneratedAnswerPayload:
        if user_language == "en":
            return GeneratedAnswerPayload(
                is_in_domain=True,
                has_sufficient_evidence=True,
                answer="Tawheed means singling out Allah alone in worship and negating worship of anything else.",
                cited_parent_ids=["PARENT_SEC_05_TOPIC_04"],
                recommended_video_id=None,
            )
        rec_id = "VIDEO_NULLIFIERS_01" if "فيديو" in active_query else None
        return GeneratedAnswerPayload(
            is_in_domain=True,
            has_sufficient_evidence=True,
            answer="الناقض الرابع هو اعتقاد أن غير هدي النبي صلى الله عليه وسلم أكمل من هديه.",
            cited_parent_ids=["PARENT_SEC_05_TOPIC_04"],
            recommended_video_id=rec_id,
        )


class _FakeHybrid:
    def retrieve(self, query: str, top_n: int = 12) -> list[FusedChildCandidate]:
        doc = Document(
            page_content="الرابع: اعتقاد أن غير هدي النبي أكمل",
            metadata={"child_id": "PARENT_SEC_05_TOPIC_04_CH_01", "parent_id": "PARENT_SEC_05_TOPIC_04"},
        )
        return [
            FusedChildCandidate(
                document=doc,
                child_id="PARENT_SEC_05_TOPIC_04_CH_01",
                parent_id="PARENT_SEC_05_TOPIC_04",
                rrf_score=0.03,
            )
        ]


class _FakeReranker:
    def rerank(self, query: str, candidates: list[FusedChildCandidate], top_k: int = 6) -> list[FusedChildCandidate]:
        for c in candidates:
            c.rerank_score = 0.91
        return candidates[:top_k]


class _FakeHydrator:
    def hydrate(self, reranked: list[FusedChildCandidate]) -> RetrievalBundle:
        doc = Document(
            page_content="[شرح المؤلف] الناقض الرابع...",
            metadata={
                "parent_id": "PARENT_SEC_05_TOPIC_04",
                "section_id": "SEC_05",
                "section_title": "نواقض شهادة أن لا إله إلا الله",
                "subsection_id": None,
                "topic_id": "SEC_05_TOPIC_04",
                "retrieval_title": "تفضيل هدي أو حكم غير النبي",
                "source_page_start": 49,
                "source_page_end": 50,
                "block_types": ["explanation"],
                "block_ids": ["SEC_05_TOPIC_04_BLOCK_001"],
                "references": [],
            },
        )
        hp = HydratedParent(parent_id="PARENT_SEC_05_TOPIC_04", document=doc, score=0.91, matching_child_count=1)
        return RetrievalBundle(
            parents=[hp],
            context_text=doc.page_content,
            dominant_section_id="SEC_05",
            top_reranker_score=0.91,
            reranked_children=reranked,
        )


@dataclass
class _FakeContainer:
    settings: Settings
    hybrid_retriever: Any
    reranker: Any
    hydrator: Any
    clarifier: Any
    generator: Any
    video_matcher: VideoRecommendationStateMachine
    llm_init_error: str | None = None


def test_orchestrator_domain_identity_clarification_and_bilingual_flow() -> None:
    container = _FakeContainer(
        settings=Settings(),
        hybrid_retriever=_FakeHybrid(),
        reranker=_FakeReranker(),
        hydrator=_FakeHydrator(),
        clarifier=_FakeClarifier(),
        generator=_FakeGenerator(),
        video_matcher=VideoRecommendationStateMachine(load_video_catalog()),
    )
    orch = ChatOrchestrator(container)  # type: ignore[arg-type]

    # 1. Identity greeting -> instant Arabic specialization answer
    r_id = orch.handle_turn("sess-1", "من أنت؟")
    assert r_id.status == "answered"
    assert "العقيدة الإسلامية" in r_id.message_ar

    # 2. Out-of-domain English query -> polite English specialization decline
    r_ood = orch.handle_turn("sess-1", "What is Python?")
    assert r_ood.status == "out_of_domain"
    assert r_ood.response_language == "en"
    assert "Islamic Aqeedah" in r_ood.message_ar

    # 3. English Aqeedah query -> answers in English using Arabic RAG backend
    r_en_aq = orch.handle_turn("sess-1", "What is Tawheed?")
    assert r_en_aq.status == "answered"
    assert r_en_aq.response_language == "en"
    assert "Tawheed" in r_en_aq.message_ar

    # 4. Ambiguous Arabic -> single clarification
    r_amb = orch.handle_turn("sess-1", "ما هو الرابع؟")
    assert r_amb.status == "clarification_needed"
    assert orch.sessions["sess-1"].pending_clarification is not None

    # 5. Clarification response -> resolved query
    r_res = orch.handle_turn("sess-1", "أقصد من النواقض")
    assert r_res.status == "answered"
    assert orch.sessions["sess-1"].pending_clarification is None
    assert r_res.recommended_resources == []

    # 6. Explicit video request on same topic -> recommends VIDEO_NULLIFIERS_01
    r_vid = orch.handle_turn("sess-1", "محتاج فيديو يشرح الناقض الرابع من نواقض الإسلام")
    assert len(r_vid.recommended_resources) == 1
    assert r_vid.recommended_resources[0].video_id == "VIDEO_NULLIFIERS_01"

    # 7. Compound greeting + Arabic creed question strips greeting from search_query_ar while greeting LLM sees it
    captured_queries: list[str] = []
    orig_retrieve = container.hybrid_retriever.retrieve
    orig_gen = container.generator.run

    def _spy_retrieve(q: str, top_n: int = 12) -> Any:
        captured_queries.append(f"ret:{q}")
        return orig_retrieve(q, top_n=top_n)

    def _spy_gen(active_query: str, retrieved_context: str, turns: Any, user_language: str = "ar") -> GeneratedAnswerPayload:
        captured_queries.append(f"gen:{active_query}")
        return orig_gen(active_query, retrieved_context, turns, user_language=user_language)

    container.hybrid_retriever.retrieve = _spy_retrieve
    container.generator.run = _spy_gen
    r_comp = orch.handle_turn("sess-2", "السلام عليكم، ما هي شروط لا إله إلا الله؟")
    assert r_comp.status == "answered"
    assert r_comp.resolved_query_ar == "ما هي شروط لا إله إلا الله؟"
    assert "ret:ما هي شروط لا إله إلا الله؟" in captured_queries
    assert "gen:السلام عليكم، ما هي شروط لا إله إلا الله؟" in captured_queries


def test_identity_replies_are_question_and_session_aware() -> None:
    container = _FakeContainer(
        settings=Settings(),
        hybrid_retriever=_FakeHybrid(),
        reranker=_FakeReranker(),
        hydrator=_FakeHydrator(),
        clarifier=_FakeClarifier(),
        generator=_FakeGenerator(),
        video_matcher=VideoRecommendationStateMachine(load_video_catalog()),
    )
    orch = ChatOrchestrator(container)  # type: ignore[arg-type]

    r1 = orch.handle_turn("sess-id", "السلام عليكم")
    r2 = orch.handle_turn("sess-id", "تقدر تساعدني ازاي؟")
    r3 = orch.handle_turn("sess-id", "عرفني اكتر عن الي تقدر تقدمه")
    r4 = orch.handle_turn("sess-id", "السلام عليكم")

    msgs = [r1.message_ar, r2.message_ar, r3.message_ar, r4.message_ar]
    assert all(r.status == "answered" for r in (r1, r2, r3, r4))
    assert len(set(msgs)) == 4, "Identity replies must never repeat verbatim"

    # 1. First greeting -> greeting reply + full persona intro
    assert r1.message_ar.startswith("وعليكم السلام ورحمة الله وبركاته،")
    assert "المرشد إلى كلمة التوحيد" in r1.message_ar

    # 2. Capabilities -> concrete topic list, no repeated long intro
    assert "شروطها السبعة" in r2.message_ar and "1. **" in r2.message_ar
    assert "كيف يمكنني مساعدتك اليوم" not in r2.message_ar

    # 3. More details -> how-it-works details, without repeating the capability list
    assert "مصدر الإجابات" in r3.message_ar
    assert "1. **معنى كلمة التوحيد" not in r3.message_ar

    # 4. Repeated greeting -> short greeting reply, no full re-introduction
    assert r4.message_ar.startswith("وعليكم السلام ورحمة الله وبركاته،")
    assert "كيف يمكنني مساعدتك اليوم" not in r4.message_ar


def test_typo_greeting_capabilities_and_study_plan_not_rejected_as_ood() -> None:
    container = _FakeContainer(
        settings=Settings(),
        hybrid_retriever=_FakeHybrid(),
        reranker=_FakeReranker(),
        hydrator=_FakeHydrator(),
        clarifier=_FakeClarifier(),
        generator=_FakeGenerator(),
        video_matcher=VideoRecommendationStateMachine(load_video_catalog()),
    )
    orch = ChatOrchestrator(container)  # type: ignore[arg-type]

    r1 = orch.handle_turn("sess-plan", "السلام علسكم")
    r2 = orch.handle_turn("sess-plan", "تقدر تقدملي ايه؟؟؟")
    r3 = orch.handle_turn("sess-plan", "اعملي بلان")
    r4 = orch.handle_turn("sess-plan", "اعملي بلان عن الي تقدر تعمله")

    assert all(r.status == "answered" for r in (r1, r2, r3, r4))
    assert r1.message_ar.startswith("وعليكم السلام ورحمة الله وبركاته،")
    assert "1. **" in r2.message_ar and "معنى كلمة التوحيد" in r2.message_ar
    assert "1. **الخطوة الأولى" in r3.message_ar and "لا إله إلا الله" in r3.message_ar
    assert "1. **الخطوة الأولى" in r4.message_ar
    assert "أنا متخصص في العقيدة الإسلامية" not in r2.message_ar
    assert "أنا متخصص في العقيدة الإسلامية" not in r3.message_ar


def test_persistent_user_id_and_session_history_store(tmp_path: Any) -> None:
    from src.storage.chat_history_store import ChatHistoryStore

    db_file = tmp_path / "chat_history.sqlite"
    store = ChatHistoryStore(db_file)
    container = _FakeContainer(
        settings=Settings(),
        hybrid_retriever=_FakeHybrid(),
        reranker=_FakeReranker(),
        hydrator=_FakeHydrator(),
        clarifier=_FakeClarifier(),
        generator=_FakeGenerator(),
        video_matcher=VideoRecommendationStateMachine(load_video_catalog()),
    )
    container.chat_history_store = store  # type: ignore[attr-defined]
    orch = ChatOrchestrator(container)  # type: ignore[arg-type]

    r1 = orch.handle_turn("sess-u1-a", "السلام عليكم", user_id="user-abc")
    r2 = orch.handle_turn("sess-u1-a", "ما أركان التوحيد؟", user_id="user-abc")
    assert r1.status == "answered" and r2.status == "answered"

    # Simulate server restart / new orchestrator memory cache
    orch2 = ChatOrchestrator(container)  # type: ignore[arg-type]
    sessions_u1 = orch2.list_user_sessions("user-abc")
    assert len(sessions_u1) == 1
    assert sessions_u1[0]["session_id"] == "sess-u1-a"
    assert sessions_u1[0]["message_count"] == 4

    # Another user must not see user-abc's sessions
    assert orch2.list_user_sessions("user-other") == []

    # Reload full state & UI messages from SQLite
    ui_msgs = orch2.load_user_session("user-abc", "sess-u1-a")
    assert len(ui_msgs) == 4
    reloaded_state = orch2.get_or_create_session("sess-u1-a", user_id="user-abc")
    assert reloaded_state.persona_introduced is True
    assert len(reloaded_state.turns) == 4

    # Delete session cleanly
    orch2.delete_user_session("user-abc", "sess-u1-a")
    assert orch2.list_user_sessions("user-abc") == []


def test_turns_to_langchain_messages_preserves_recommended_video_context() -> None:
    from src.chains.clarifier import turns_to_langchain_messages
    from src.schemas.models import RecommendedVideo
    from src.schemas.state import ConversationTurn

    vid = RecommendedVideo(
        video_id="VIDEO_COMPREHENSIVE_01",
        topic_key="TOPIC_COMPREHENSIVE",
        title="شرح رائع: معنى لا إله إلا الله وأركانها وشروطها ونواقضها",
        speaker="الشيخ وليد السعيدان",
        duration="52:38",
        url="https://www.youtube.com/watch?v=w-BfRAYFn_c",
        description="درس شامل يشرح معنى الكلمة وأركانها وشروطها ونواقضها.",
        scope_note_ar="يذكر هذا الدرس الشامل ثمانية شروط (منها الكفر بالطاغوت) ولا يتضمن قسمًا مستقلاً للفضائل، بينما يقرر الكتاب سبعة شروط ويخصص بابًا للفضائل.",
    )
    turns = [
        ConversationTurn(role="user", content_ar="أريد شرحًا شاملًا"),
        ConversationTurn(role="assistant", content_ar="إليك هذا الدرس.", recommended_resources=[vid]),
    ]
    msgs = turns_to_langchain_messages(turns)
    assert len(msgs) == 2
    assert "الشيخ وليد السعيدان" in msgs[1].content
    assert "52:38" in msgs[1].content
    assert "معنى لا إله إلا الله وأركانها وشروطها ونواقضها" in msgs[1].content


def test_mid_conversation_study_plan_uses_generator_without_reintro() -> None:
    container = _FakeContainer(
        settings=Settings(),
        hybrid_retriever=_FakeHybrid(),
        reranker=_FakeReranker(),
        hydrator=_FakeHydrator(),
        clarifier=_FakeClarifier(),
        generator=_FakeGenerator(),
        video_matcher=VideoRecommendationStateMachine(load_video_catalog()),
    )
    orch = ChatOrchestrator(container)  # type: ignore[arg-type]

    r1 = orch.handle_turn("sess-mid-plan", "ما معنى لا إله إلا الله؟")
    assert r1.status == "answered"

    r2 = orch.handle_turn(
        "sess-mid-plan",
        "طيب بص أنا عايزك تعملي بلان نمشي فيها خطوة في خطوة. وياريت لو تعملي جدول كده يبسطلي الكلام ده عشان أبقى عارف هنعمل إيه.",
    )
    assert r2.status == "answered"
    assert "أنا **المرشد إلى كلمة التوحيد**" not in r2.message_ar
    assert "هذه خطة عملية مبسّطة" not in r2.message_ar
    assert "الناقض الرابع هو اعتقاد" in r2.message_ar

    r3 = orch.handle_turn("sess-mid-plan", "تقدر تساعدني في إيه؟")
    assert r3.status == "answered"
    assert "أنا **المرشد إلى كلمة التوحيد**" not in r3.message_ar
