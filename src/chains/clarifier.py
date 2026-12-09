"""Query understanding & bounded clarification chain loaded from external `.txt` prompt."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from src.prompts.clarification import BOOK_SCOPE_SUMMARY_AR, build_clarification_prompt
from src.schemas.models import ClarificationDecision
from src.schemas.state import ConversationTurn, PendingClarification


def turns_to_langchain_messages(turns: list[ConversationTurn], window: int = 6) -> list[BaseMessage]:
    """Convert bounded recent conversation turns into LangChain message objects."""
    msgs: list[BaseMessage] = []
    for turn in turns[-window:]:
        if turn.role == "user":
            msgs.append(HumanMessage(content=turn.content_ar))
        else:
            content = turn.content_ar
            if turn.recommended_resources:
                vid_notes = []
                for vid in turn.recommended_resources:
                    scope = f" | ملاحظة النطاق: {vid.scope_note_ar}" if vid.scope_note_ar else ""
                    vid_notes.append(
                        f"- العنوان: {vid.title} | المقدم: {vid.speaker} | المدة: {vid.duration} "
                        f"| الوصف: {vid.description}{scope}"
                    )
                content = (
                    f"{content}\n\n"
                    "[ملاحظة سياق داخلية — بطاقة الفيديو التعليمية التي تم ترشيحها وعرضها للمستخدم في هذا الرد:\n"
                    + "\n".join(vid_notes)
                    + "]"
                )
            msgs.append(AIMessage(content=content))
    return msgs


class ClarificationChain:
    """Evaluates domain intent, language, clarity, and Arabic search query translation."""

    def __init__(self, llm: Any, max_rounds: int = 1, history_window: int = 6) -> None:
        self.prompt = build_clarification_prompt()
        self.structured_llm = llm.with_structured_output(ClarificationDecision, method="json_schema")
        self.chain = self.prompt | self.structured_llm
        self.max_rounds = max_rounds
        self.history_window = history_window

    def run(
        self,
        user_input: str,
        turns: list[ConversationTurn],
        pending: PendingClarification | None,
    ) -> ClarificationDecision:
        """Return bounded ClarificationDecision with domain intent and Arabic search query."""
        if pending is not None:
            pending_ctx = (
                f"السؤال الأصلي='{pending.original_query_ar}'؛ "
                f"سؤال التوضيح='{pending.clarification_question_ar}'"
            )
            clar_round = pending.round_count
        else:
            pending_ctx = "لا يوجد"
            clar_round = 0

        # Refresh prompt dynamically if external `.txt` changed
        self.prompt = build_clarification_prompt()
        self.chain = self.prompt | self.structured_llm

        decision: ClarificationDecision = self.chain.invoke({
            "book_scope_summary": BOOK_SCOPE_SUMMARY_AR,
            "chat_history": turns_to_langchain_messages(turns, window=self.history_window),
            "user_input": user_input,
            "pending_context": pending_ctx,
            "clarification_round": clar_round,
        })

        # Hard safeguard: enforce bounded rounds & preserve original clear query
        if clar_round >= self.max_rounds and decision.needs_clarification:
            fallback_query = (
                f"{pending.original_query_ar} ({user_input})" if pending is not None else user_input
            )
            return ClarificationDecision(
                intent="aqeedah",
                user_language=decision.user_language,
                decision="resolved",
                needs_clarification=False,
                is_topic_switch=False,
                clarification_question=None,
                clarification_question_ar=None,
                search_query_ar=fallback_query,
                resolved_query_ar=fallback_query,
                ambiguity_reason_internal="Bounded clarification round limit reached; forced resolution.",
            )

        if decision.intent == "aqeedah" and not decision.needs_clarification:
            if decision.user_language == "ar" and decision.decision == "clear":
                decision.search_query_ar = user_input
                decision.resolved_query_ar = user_input
            elif not decision.search_query_ar:
                decision.search_query_ar = decision.resolved_query_ar or user_input
                decision.resolved_query_ar = decision.search_query_ar

        return decision
