"""Main Answer Generation chain loaded dynamically from `prompts/answer_generation_system_prompt.txt`."""

from __future__ import annotations

from typing import Any, Literal

from src.chains.clarifier import turns_to_langchain_messages
from src.prompts.generation import build_generation_prompt, format_video_catalog_summary
from src.schemas.models import GeneratedAnswerPayload
from src.schemas.state import ConversationTurn


class AnswerGenerationChain:
    """Synthesizes grounded Arabic or English Aqeedah answers from hydrated Parent Documents."""

    def __init__(self, llm: Any, history_window: int = 6) -> None:
        self.prompt = build_generation_prompt()
        self.structured_llm = llm.with_structured_output(GeneratedAnswerPayload, method="json_schema")
        self.chain = self.prompt | self.structured_llm
        self.history_window = history_window

    def run(
        self,
        active_query: str,
        retrieved_context: str,
        turns: list[ConversationTurn],
        user_language: Literal["ar", "en"] = "ar",
        book_title: str = "كلمة التوحيد: لا إله إلا الله — فضائلها ومدلولها وشروطها ونواقضها",
        book_author: str = "عبد الرزاق بن عبد المحسن البدر",
    ) -> GeneratedAnswerPayload:
        """Generate structured, evidence-grounded response payload in the user's language."""
        if not retrieved_context.strip():
            msg = (
                "لم يتم العثور على مقتطفات كافية من الكتاب للإجابة عن هذا السؤال بدقة."
                if user_language == "ar"
                else "Insufficient evidence was found in the book to answer this question accurately."
            )
            return GeneratedAnswerPayload(
                is_in_domain=True,
                has_sufficient_evidence=False,
                answer=msg,
                answer_ar=msg,
                cited_parent_ids=[],
                knowledge_limitation_flag=True,
            )

        # Dynamically reflect external `.txt` edits without code changes
        self.prompt = build_generation_prompt()
        self.chain = self.prompt | self.structured_llm

        return self.chain.invoke({
            "book_title": book_title,
            "book_author": book_author,
            "video_catalog_summary": format_video_catalog_summary(),
            "chat_history": turns_to_langchain_messages(turns, window=self.history_window),
            "retrieved_context": retrieved_context,
            "user_language": user_language,
            "active_query": active_query,
        })
