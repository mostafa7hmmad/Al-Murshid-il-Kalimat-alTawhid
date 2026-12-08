"""Layer 1 language detection helpers (backward-compatible + bilingual Aqeedah support)."""

from __future__ import annotations

import re

from src.language.domain_guard import detect_query_language
from src.schemas.models import LanguageCheckResult


_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A]{2,}")

UNSUPPORTED_LANGUAGE_MESSAGE_AR = (
    "هذا النظام مصمم لدعم اللغة العربية فقط. يُرجى إعادة صياغة سؤالك باللغة العربية حتى أتمكن من مساعدتك."
)
EMPTY_QUERY_MESSAGE_AR = (
    "يُرجى كتابة سؤالك بوضوح حتى أتمكن من البحث ومساعدتك."
)


class ArabicLanguageGuard:
    """Script and ratio inspector for Arabic, mixed technical Arabic, and English queries."""

    @staticmethod
    def validate(user_input: str, has_pending_clarification: bool = False) -> LanguageCheckResult:
        text_no_urls = _URL_RE.sub(" ", user_input or "").strip()
        arabic_count = len(_ARABIC_CHAR_RE.findall(text_no_urls))
        latin_count = len(_LATIN_CHAR_RE.findall(text_no_urls))
        total_alpha = arabic_count + latin_count

        if total_alpha == 0:
            return LanguageCheckResult(
                is_valid_arabic=False,
                user_language="ar",
                reason="empty_or_non_alpha",
                arabic_char_count=0,
                latin_char_count=0,
                arabic_ratio=0.0,
                rejection_message_ar=EMPTY_QUERY_MESSAGE_AR,
            )

        ratio = arabic_count / total_alpha
        arabic_words = _ARABIC_WORD_RE.findall(text_no_urls)
        detected_lang = detect_query_language(user_input)

        if has_pending_clarification and arabic_count >= 2 and ratio >= 0.20:
            return LanguageCheckResult(
                is_valid_arabic=True,
                user_language="ar",
                reason="mixed_technical_arabic" if latin_count > 0 else "arabic_valid",
                arabic_char_count=arabic_count,
                latin_char_count=latin_count,
                arabic_ratio=round(ratio, 4),
            )

        if arabic_count >= 3 and (ratio >= 0.25 or len(arabic_words) >= 2):
            return LanguageCheckResult(
                is_valid_arabic=True,
                user_language="ar",
                reason="mixed_technical_arabic" if latin_count > 0 else "arabic_valid",
                arabic_char_count=arabic_count,
                latin_char_count=latin_count,
                arabic_ratio=round(ratio, 4),
            )

        return LanguageCheckResult(
            is_valid_arabic=False,
            user_language=detected_lang,
            reason="english_only",
            arabic_char_count=arabic_count,
            latin_char_count=latin_count,
            arabic_ratio=round(ratio, 4),
            rejection_message_ar=UNSUPPORTED_LANGUAGE_MESSAGE_AR,
        )
