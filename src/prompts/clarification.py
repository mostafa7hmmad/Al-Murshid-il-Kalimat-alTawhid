"""LangChain ChatPromptTemplate loader for external query understanding prompt."""

from __future__ import annotations

from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    MessagesPlaceholder,
)

from src.prompts.loader import load_prompt_text


QUERY_UNDERSTANDING_PROMPT_FILE = "query_understanding_prompt.txt"

BOOK_SCOPE_SUMMARY_AR = (
    "الكتاب: كلمة التوحيد: لا إله إلا الله — فضائلها ومدلولها وشروطها ونواقضها (للشيخ عبد الرزاق البدر).\n"
    "الأقسام الرئيسة:\n"
    "1) المقدمة\n"
    "2) فضائل كلمة التوحيد من القرآن الكريم ومن السنة\n"
    "3) شروط لا إله إلا الله السبعة: العلم، اليقين، الإخلاص، الصدق، المحبة، القبول، الانقياد\n"
    "4) مدلول ومعنى كلمة التوحيد: النفي والإثبات — لا معبود بحق إلا الله\n"
    "5) نواقض شهادة أن لا إله إلا الله العشرة"
)

_EXAMPLE_PROMPT = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

_FEW_SHOT_EXAMPLES = [
    {
        "input": "السؤال الحالي: What is Tawheed? | توضيح معلق: لا يوجد | جولة التوضيح: 0",
        "output": '{"intent":"aqeedah","user_language":"en","decision":"clear","needs_clarification":false,"is_topic_switch":false,"clarification_question":null,"clarification_question_ar":null,"search_query_ar":"ما هو التوحيد وما معنى لا إله إلا الله؟","resolved_query_ar":"ما هو التوحيد وما معنى لا إله إلا الله؟","ambiguity_reason_internal":null}',
    },
    {
        "input": "السؤال الحالي: Explain Machine Learning | توضيح معلق: لا يوجد | جولة التوضيح: 0",
        "output": '{"intent":"out_of_domain","user_language":"en","decision":"out_of_domain","needs_clarification":false,"is_topic_switch":false,"clarification_question":null,"clarification_question_ar":null,"search_query_ar":null,"resolved_query_ar":null,"ambiguity_reason_internal":"Non-Aqeedah general ML question."}',
    },
    {
        "input": "السؤال الحالي: ما هو الرابع؟ | توضيح معلق: لا يوجد | جولة التوضيح: 0",
        "output": '{"intent":"aqeedah","user_language":"ar","decision":"ambiguous","needs_clarification":true,"is_topic_switch":false,"clarification_question":"هل تقصد الشرط الرابع من شروط لا إله إلا الله أم الناقض الرابع من نواقضها؟","clarification_question_ar":"هل تقصد الشرط الرابع من شروط لا إله إلا الله أم الناقض الرابع من نواقضها؟","search_query_ar":null,"resolved_query_ar":null,"ambiguity_reason_internal":"الترتيب الرابع مشترك بين الشروط والنواقض."}',
    },
]


def get_query_understanding_system_prompt() -> str:
    """Load the query understanding system prompt dynamically from `.txt`."""
    return load_prompt_text(QUERY_UNDERSTANDING_PROMPT_FILE)


def build_clarification_prompt() -> ChatPromptTemplate:
    """Build ChatPromptTemplate dynamically from `prompts/query_understanding_prompt.txt`."""
    system_prompt = get_query_understanding_system_prompt()
    few_shot = FewShotChatMessagePromptTemplate(
        example_prompt=_EXAMPLE_PROMPT,
        examples=_FEW_SHOT_EXAMPLES,
    )
    return ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        few_shot,
        MessagesPlaceholder("chat_history"),
        (
            "human",
            "السؤال الحالي: {user_input} | توضيح معلق: {pending_context} | جولة التوضيح: {clarification_round}",
        ),
    ])
