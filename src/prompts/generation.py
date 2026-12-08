"""LangChain ChatPromptTemplate loader for external answer generation prompt."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.config.settings import load_video_catalog
from src.prompts.loader import load_prompt_text


ANSWER_GENERATION_PROMPT_FILE = "answer_generation_system_prompt.txt"


def format_video_catalog_summary() -> str:
    """Format the 6 predefined educational videos concisely for LLM reasoning."""
    lines = []
    for v in load_video_catalog():
        note = f" | ملاحظة النطاق: {v.scope_note_ar}" if v.scope_note_ar else ""
        lines.append(f"- {v.video_id}: {v.title} ({v.speaker}، {v.duration}) — {v.description}{note}")
    return "\n".join(lines)


def get_answer_generation_system_prompt() -> str:
    """Load the base answer generation system prompt dynamically from `.txt`."""
    return load_prompt_text(ANSWER_GENERATION_PROMPT_FILE)


def build_generation_prompt() -> ChatPromptTemplate:
    """Build ChatPromptTemplate using external `.txt` system prompt, history, and context."""
    system_prompt = get_answer_generation_system_prompt()
    return ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        (
            "human",
            "المقتطفات المسترجعة من الكتاب:\n{retrieved_context}\n\n"
            "---\n"
            "لغة الإجابة المطلوبة: {user_language}\n"
            "سؤال المستخدم:\n{active_query}",
        ),
    ])
