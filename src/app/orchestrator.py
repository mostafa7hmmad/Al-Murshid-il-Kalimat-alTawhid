"""End-to-end backend chat orchestrator with fast domain pre-routing, resilient LLMs, and clean output."""

from __future__ import annotations

import time
import uuid

from typing import Any

from src.app.container import AppContainer
from src.config.settings import load_video_catalog
from src.language.domain_guard import (
    ENGLISH_NOT_SUPPORTED_RESPONSE,
    IDENTITY_RESPONSE_AR,
    IDENTITY_RESPONSE_EN,
    OUT_OF_DOMAIN_RESPONSE_AR,
    OUT_OF_DOMAIN_RESPONSE_EN,
    build_contextual_identity_response,
    build_identity_response,
    classify_identity_kind,
    detect_greeting_type,
    fast_preclassify_query,
    strip_leading_greetings,
)
from src.language.validator import (
    build_verified_citations,
    sanitize_final_answer,
    validate_response_language,
)
from src.schemas.models import ChatResponse, RecommendedVideo
from src.schemas.state import ConversationState, ConversationTurn, PendingClarification
from src.utils.logging_config import configure_logging


logger = configure_logging()


class ChatOrchestrator:
    """Orchestrates fast domain guard, query understanding, RAG, and clean response output."""

    def __init__(self, container: AppContainer) -> None:
        self.container = container
        self.sessions: dict[str, ConversationState] = {}

    def get_or_create_session(self, session_id: str | None = None, user_id: str = "default") -> ConversationState:
        sid = session_id or str(uuid.uuid4())
        if sid in self.sessions:
            return self.sessions[sid]

        store = getattr(self.container, "chat_history_store", None)
        if store is not None:
            loaded = store.load_session_state(sid, user_id=user_id)
            if loaded is not None:
                self.sessions[sid] = loaded
                return loaded
            store.create_session(user_id=user_id, session_id=sid)

        state = ConversationState(session_id=sid)
        self.sessions[sid] = state
        return state

    def reset_session(self, session_id: str, user_id: str = "default") -> ConversationState:
        new_sid = str(uuid.uuid4())
        state = ConversationState(session_id=new_sid)
        self.sessions[new_sid] = state
        store = getattr(self.container, "chat_history_store", None)
        if store is not None:
            store.create_session(user_id=user_id, session_id=new_sid)
        return state

    def list_user_sessions(self, user_id: str, limit: int = 30) -> list[dict[str, Any]]:
        store = getattr(self.container, "chat_history_store", None)
        if store is None:
            return []
        return store.list_sessions(user_id=user_id, limit=limit)

    def load_user_session(self, user_id: str, session_id: str) -> list[dict[str, Any]]:
        store = getattr(self.container, "chat_history_store", None)
        if store is None:
            return []
        loaded = store.load_session_state(session_id, user_id=user_id)
        if loaded is not None:
            self.sessions[session_id] = loaded
        return store.load_ui_messages(session_id=session_id, user_id=user_id)

    def delete_user_session(self, user_id: str, session_id: str) -> None:
        self.sessions.pop(session_id, None)
        store = getattr(self.container, "chat_history_store", None)
        if store is not None:
            store.delete_session(user_id=user_id, session_id=session_id)

    def _record_exchange(
        self,
        user_id: str,
        state: ConversationState,
        user_turn: ConversationTurn,
        assistant_turn: ConversationTurn,
        response_language: str = "ar",
    ) -> None:
        state.turns.append(user_turn)
        state.turns.append(assistant_turn)
        store = getattr(self.container, "chat_history_store", None)
        if store is not None:
            store.save_exchange(
                user_id=user_id,
                state=state,
                user_turn=user_turn,
                assistant_turn=assistant_turn,
                response_language=response_language,
            )

    @staticmethod
    def _has_learning_history(state: ConversationState) -> bool:
        return bool(
            state.video_state.recent_topic_queries
            or any(t.citations for t in state.turns)
            or (bool(state.turns) and not state.persona_introduced)
        )

    @staticmethod
    def _identity_reply(state: ConversationState, user_input: str, user_language: str, greeting_type: str) -> str:
        """Question-aware, session-aware identity reply (never repeats the same intro paragraph)."""
        kind = classify_identity_kind(user_input)
        msg = build_contextual_identity_response(
            user_language=user_language,  # type: ignore[arg-type]
            greeting_type=greeting_type,  # type: ignore[arg-type]
            identity_kind=kind,
            persona_introduced=(state.persona_introduced or bool(state.turns)),
            shown_kinds=state.shown_identity_kinds,
        )
        state.persona_introduced = True
        effective_kind = kind
        if kind == "more_details":
            state.shown_identity_kinds.extend(k for k in ("capabilities", "more_details") if k not in state.shown_identity_kinds)
        elif kind == "capabilities" and "capabilities" in state.shown_identity_kinds:
            effective_kind = "more_details"
        if effective_kind not in state.shown_identity_kinds:
            state.shown_identity_kinds.append(effective_kind)
        return msg

    def handle_turn(self, session_id: str, user_input: str, user_id: str = "default") -> ChatResponse:
        """Process one user message cleanly without exposing internal reasoning or citations."""
        t0 = time.perf_counter()
        latency: dict[str, float] = {}
        state = self.get_or_create_session(session_id, user_id=user_id)

        # 1. Fast Deterministic Pre-Router (<1 ms)
        t_pre = time.perf_counter()
        pre = fast_preclassify_query(
            user_input=user_input,
            has_pending_clarification=(state.pending_clarification is not None),
        )
        latency["preclassify_ms"] = round((time.perf_counter() - t_pre) * 1000, 2)

        if pre.route == "empty":
            msg = pre.direct_message or "يُرجى كتابة سؤالك."
            latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return ChatResponse(
                session_id=state.session_id,
                status="error",
                response_language=pre.user_language,
                message_ar=msg,
                latency_ms=latency,
            )

        is_mid_convo_plan = (
            classify_identity_kind(user_input) == "study_plan"
            and self._has_learning_history(state)
        )

        if pre.route == "fast_identity" and not is_mid_convo_plan:
            msg = self._identity_reply(state, user_input, pre.user_language, pre.greeting_type)
            latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            self._record_exchange(
                user_id,
                state,
                ConversationTurn(role="user", content_ar=user_input),
                ConversationTurn(role="assistant", content_ar=msg, status="answered"),
                response_language=pre.user_language,
            )
            return ChatResponse(
                session_id=state.session_id,
                status="answered",
                response_language=pre.user_language,
                message_ar=msg,
                latency_ms=latency,
            )

        if pre.route == "fast_out_of_domain":
            msg = pre.direct_message or OUT_OF_DOMAIN_RESPONSE_AR
            latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            self._record_exchange(
                user_id,
                state,
                ConversationTurn(role="user", content_ar=user_input),
                ConversationTurn(role="assistant", content_ar=msg, status="out_of_domain"),
                response_language=pre.user_language,
            )
            return ChatResponse(
                session_id=state.session_id,
                status="out_of_domain",
                response_language=pre.user_language,
                message_ar=msg,
                latency_ms=latency,
            )

        # Ensure LLMs are configured
        if self.container.clarifier is None or self.container.generator is None:
            err_msg = (
                "تعذّر تهيئة نماذج الذكاء الاصطناعي: يُرجى التحقق من مفاتيح API في ملف .env."
                if pre.user_language == "ar"
                else "Unable to initialize LLM models: please check your API keys in .env."
            )
            latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return ChatResponse(
                session_id=state.session_id,
                status="error",
                response_language=pre.user_language,
                message_ar=err_msg,
                error_detail_internal=self.container.llm_init_error,
                latency_ms=latency,
            )

        try:
            user_language = pre.user_language
            was_pending_clarification = state.pending_clarification is not None
            search_query_ar: str

            # 2. Query Understanding (bypassed on fast_clear_arabic_aqeedah to cut latency in half)
            if pre.route == "fast_clear_arabic_aqeedah" and pre.search_query_ar:
                search_query_ar = pre.search_query_ar
                latency["clarify_ms"] = 0.0
            else:
                t_clar = time.perf_counter()
                decision = self.container.clarifier.run(
                    user_input=user_input,
                    turns=state.turns,
                    pending=state.pending_clarification,
                )
                latency["clarify_ms"] = round((time.perf_counter() - t_clar) * 1000, 2)
                user_language = decision.user_language

                if user_language == "en":
                    state.pending_clarification = None
                    latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    self._record_exchange(
                        user_id,
                        state,
                        ConversationTurn(role="user", content_ar=user_input),
                        ConversationTurn(role="assistant", content_ar=ENGLISH_NOT_SUPPORTED_RESPONSE, status="unsupported_language"),
                        response_language="en",
                    )
                    return ChatResponse(
                        session_id=state.session_id,
                        status="unsupported_language",
                        response_language="en",
                        message_ar=ENGLISH_NOT_SUPPORTED_RESPONSE,
                        latency_ms=latency,
                    )

                if decision.intent == "identity" and not is_mid_convo_plan:
                    g_type = "islamic" if decision.has_islamic_greeting else detect_greeting_type(user_input)
                    msg = self._identity_reply(state, user_input, user_language, g_type)
                    state.pending_clarification = None
                    latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    self._record_exchange(
                        user_id,
                        state,
                        ConversationTurn(role="user", content_ar=user_input),
                        ConversationTurn(role="assistant", content_ar=msg, status="answered"),
                        response_language=user_language,
                    )
                    return ChatResponse(
                        session_id=state.session_id,
                        status="answered",
                        response_language=user_language,
                        message_ar=msg,
                        latency_ms=latency,
                    )

                if decision.intent == "out_of_domain":
                    msg = OUT_OF_DOMAIN_RESPONSE_AR if user_language == "ar" else OUT_OF_DOMAIN_RESPONSE_EN
                    state.pending_clarification = None
                    latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    self._record_exchange(
                        user_id,
                        state,
                        ConversationTurn(role="user", content_ar=user_input),
                        ConversationTurn(role="assistant", content_ar=msg, status="out_of_domain"),
                        response_language=user_language,
                    )
                    return ChatResponse(
                        session_id=state.session_id,
                        status="out_of_domain",
                        response_language=user_language,
                        message_ar=msg,
                        latency_ms=latency,
                    )

                if decision.needs_clarification and decision.clarification_question:
                    clar_msg = sanitize_final_answer(decision.clarification_question)
                    state.pending_clarification = PendingClarification(
                        original_query_ar=user_input,
                        clarification_question_ar=clar_msg,
                        round_count=(state.pending_clarification.round_count + 1) if state.pending_clarification else 1,
                    )
                    latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    self._record_exchange(
                        user_id,
                        state,
                        ConversationTurn(role="user", content_ar=user_input),
                        ConversationTurn(role="assistant", content_ar=clar_msg, status="clarification_needed"),
                        response_language=user_language,
                    )
                    return ChatResponse(
                        session_id=state.session_id,
                        status="clarification_needed",
                        response_language=user_language,
                        message_ar=clar_msg,
                        latency_ms=latency,
                    )

                state.pending_clarification = None
                raw_search_query = decision.search_query_ar or decision.resolved_query_ar or (
                    "معنى كلمة التوحيد لا إله إلا الله أركانها وشروطها وفضائلها ونواقضها"
                    if is_mid_convo_plan
                    else user_input
                )
                search_query_ar = strip_leading_greetings(raw_search_query) or raw_search_query

            # 3. Hybrid Child Retrieval (Dense BGE-M3 + BM25 + RRF)
            t_ret = time.perf_counter()
            fused_candidates = self.container.hybrid_retriever.retrieve(
                search_query_ar,
                top_n=self.container.settings.rerank_candidates,
            )
            latency["hybrid_ms"] = round((time.perf_counter() - t_ret) * 1000, 2)

            # 4. Local Cross-Encoder Reranking (BGE-Reranker-v2-M3)
            t_rr = time.perf_counter()
            reranked = self.container.reranker.rerank(
                search_query_ar,
                fused_candidates,
                top_k=self.container.settings.rerank_top_children,
            )
            latency["rerank_ms"] = round((time.perf_counter() - t_rr) * 1000, 2)

            # 5. Parent Document Hydration
            t_hyd = time.perf_counter()
            bundle = self.container.hydrator.hydrate(reranked)
            latency["hydrate_ms"] = round((time.perf_counter() - t_hyd) * 1000, 2)

            # 6. Answer Generation (External `.txt` System Prompt)
            t_gen = time.perf_counter()
            active_for_generation = user_input if not was_pending_clarification else search_query_ar
            gen_payload = self.container.generator.run(
                active_query=active_for_generation,
                retrieved_context=bundle.context_text,
                turns=state.turns,
                user_language=user_language,
            )
            latency["generate_ms"] = round((time.perf_counter() - t_gen) * 1000, 2)

            clean_answer = sanitize_final_answer(gen_payload.answer or gen_payload.answer_ar)

            if not gen_payload.is_in_domain and pre.route != "fast_clear_arabic_aqeedah":
                decline_msg = OUT_OF_DOMAIN_RESPONSE_AR if user_language == "ar" else OUT_OF_DOMAIN_RESPONSE_EN
                latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                self._record_exchange(
                    user_id,
                    state,
                    ConversationTurn(role="user", content_ar=user_input),
                    ConversationTurn(role="assistant", content_ar=decline_msg, status="out_of_domain"),
                    response_language=user_language,
                )
                return ChatResponse(
                    session_id=state.session_id,
                    status="out_of_domain",
                    response_language=user_language,
                    message_ar=decline_msg,
                    latency_ms=latency,
                )

            if not validate_response_language(clean_answer, user_language):
                logger.warning("Generated answer failed language check for '%s'; keeping sanitized response.", user_language)

            status = "answered" if gen_payload.has_sufficient_evidence else "insufficient_evidence"
            # Keep citations internally for logging/tests only (never exposed in UI)
            citations = build_verified_citations(gen_payload, bundle.parents)

            # 7. LLM-Reasoned Supplementary Video Selection (only if LLM explicitly judged useful)
            t_vid = time.perf_counter()
            recommended_videos: list[RecommendedVideo] = []
            chosen_id = (gen_payload.recommended_video_id or "").strip()
            if chosen_id and chosen_id not in state.video_state.shown_video_ids:
                catalog_map = {v.video_id: v for v in load_video_catalog()}
                entry = catalog_map.get(chosen_id)
                if entry is not None:
                    state.video_state.shown_video_ids.append(entry.video_id)
                    recommended_videos = [
                        RecommendedVideo(
                            video_id=entry.video_id,
                            topic_key=entry.topic_key,
                            title=entry.title,
                            speaker=entry.speaker,
                            duration=entry.duration,
                            url=entry.url,
                            description=entry.description,
                            scope_note_ar=entry.scope_note_ar,
                            trigger_reason="llm_selected",
                            transition_message_ar="",
                        )
                    ]
            latency["video_ms"] = round((time.perf_counter() - t_vid) * 1000, 2)

            final_message = clean_answer

            latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            self._record_exchange(
                user_id,
                state,
                ConversationTurn(role="user", content_ar=user_input),
                ConversationTurn(
                    role="assistant",
                    content_ar=final_message,
                    status=status,
                    citations=citations,
                    recommended_resources=recommended_videos,
                ),
                response_language=user_language,
            )

            logger.info(
                "Turn completed | session=%s status=%s lang=%s parents=%s total_ms=%.1f",
                state.session_id,
                status,
                user_language,
                [c.parent_id for c in citations],
                latency["total_ms"],
            )

            return ChatResponse(
                session_id=state.session_id,
                status=status,
                response_language=user_language,
                message_ar=final_message,
                resolved_query_ar=search_query_ar,
                citations=citations,
                recommended_resources=recommended_videos,
                latency_ms=latency,
                debug_diagnostics={
                    "pre_route": pre.route,
                    "top_reranker_score": bundle.top_reranker_score,
                    "dominant_section_id": bundle.dominant_section_id,
                },
            )

        except Exception as exc:
            logger.exception("Pipeline error during handle_turn: %s", exc)
            latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            err_msg = (
                "حدث عطل تقني مؤقت أثناء معالجة سؤالك. يُرجى المحاولة مرة أخرى بعد قليل."
                if pre.user_language == "ar"
                else "A temporary technical error occurred while processing your question. Please try again shortly."
            )
            return ChatResponse(
                session_id=state.session_id,
                status="error",
                response_language=pre.user_language,
                message_ar=err_msg,
                error_detail_internal=str(exc),
                latency_ms=latency,
            )
