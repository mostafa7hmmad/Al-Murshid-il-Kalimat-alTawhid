"""Tests for external PromptLoader, domain guard, answer sanitizer, and RTL HTML rendering."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.language.domain_guard import (
    ENGLISH_NOT_SUPPORTED_RESPONSE,
    OUT_OF_DOMAIN_RESPONSE_AR,
    fast_preclassify_query,
)
from src.language.validator import sanitize_final_answer
from src.prompts.loader import PromptLoadError, PromptLoader, load_prompt_text
from ui.components import render_bidi_markdown_html


def test_external_prompts_load_regardless_of_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    ans_prompt = load_prompt_text("answer_generation_system_prompt.txt")
    qu_prompt = load_prompt_text("query_understanding_prompt.txt")
    assert "العقيدة الإسلامية" in ans_prompt
    assert "{user_language}" in ans_prompt
    assert "قاعدة التحية والتعريف بالنفس" in ans_prompt
    assert "المرشد إلى كلمة التوحيد" in ans_prompt
    assert "out_of_domain" in qu_prompt
    assert "has_islamic_greeting" in qu_prompt


def test_prompt_loader_raises_on_missing_or_empty(tmp_path: Path) -> None:
    loader = PromptLoader(prompts_dir=tmp_path)
    with pytest.raises(PromptLoadError):
        loader.load("does_not_exist.txt")

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n ", encoding="utf-8")
    with pytest.raises(PromptLoadError):
        loader.load("empty.txt")


def test_fast_preclassify_domain_and_identity() -> None:
    r_id = fast_preclassify_query("من أنت؟")
    assert r_id.route == "fast_identity"
    assert r_id.user_language == "ar"

    r_py = fast_preclassify_query("What is Python?")
    assert r_py.route == "fast_out_of_domain"
    assert r_py.user_language == "en"
    assert r_py.direct_message == ENGLISH_NOT_SUPPORTED_RESPONSE

    r_ml = fast_preclassify_query("Explain Machine Learning")
    assert r_ml.route == "fast_out_of_domain"
    assert r_ml.user_language == "en"
    assert r_ml.direct_message == ENGLISH_NOT_SUPPORTED_RESPONSE

    r_email = fast_preclassify_query("Write an email for me")
    assert r_email.route == "fast_out_of_domain"
    assert r_email.user_language == "en"

    r_ar_ood = fast_preclassify_query("ما هي لغة بايثون في البرمجة؟")
    assert r_ar_ood.route == "fast_out_of_domain"
    assert r_ar_ood.direct_message == OUT_OF_DOMAIN_RESPONSE_AR

    r_clear = fast_preclassify_query("ما معنى لا إله إلا الله؟")
    assert r_clear.route == "fast_clear_arabic_aqeedah"
    assert r_clear.search_query_ar == "ما معنى لا إله إلا الله؟"

    r_en_aq = fast_preclassify_query("what is the meaning of Aqeedah")
    assert r_en_aq.route == "fast_out_of_domain"
    assert r_en_aq.user_language == "en"
    assert r_en_aq.direct_message == ENGLISH_NOT_SUPPORTED_RESPONSE


def test_multi_dialect_greetings_persona_and_clean_search_query() -> None:
    from src.schemas.models import ClarificationDecision

    # 1. Standalone Islamic greetings across Arabic dialects & Latin transliterations
    for g in ("السلام عليكم", "سلام عليكم", "سلامن عليكم", "سلام الله عليكم", "السلام عليكم ورحمة الله"):
        res = fast_preclassify_query(g)
        assert res.route == "fast_identity", f"Expected fast_identity for {g}"
        assert res.user_language == "ar"
        assert res.greeting_type == "islamic"
        assert res.direct_message is not None
        assert res.direct_message.startswith("وعليكم السلام ورحمة الله وبركاته،")
        assert "المرشد إلى كلمة التوحيد" in res.direct_message

    for g_en in ("Assalamu Alaikum", "As-salamu alaykum", "Salam", "Hello"):
        res = fast_preclassify_query(g_en)
        assert res.route == "fast_out_of_domain", f"Expected English rejection for {g_en}"
        assert res.user_language == "en"
        assert res.direct_message == ENGLISH_NOT_SUPPORTED_RESPONSE

    # 2. Standalone general greetings
    for g_gen in ("أهلاً", "حياك الله", "صباح الخير"):
        res = fast_preclassify_query(g_gen)
        assert res.route == "fast_identity"
        assert res.greeting_type == "general"
        assert res.direct_message is not None
        assert "المرشد إلى كلمة التوحيد" in res.direct_message

    res_hi = fast_preclassify_query("Hello")
    assert res_hi.route == "fast_identity"
    assert res_hi.greeting_type == "general"
    assert res_hi.direct_message is not None and res_hi.direct_message.startswith("Welcome!")

    # 3. Compound greeting + creed question -> aqeedah fast-path with clean stripped search_query_ar
    compound = fast_preclassify_query("السلام عليكم ورحمة الله، لو سمحت ما هي شروط لا إله إلا الله؟")
    assert compound.route == "fast_clear_arabic_aqeedah"
    assert compound.greeting_type == "islamic"
    assert compound.search_query_ar == "ما هي شروط لا إله إلا الله؟"

    # Non-greeting topic starting with "السلام" must NOT be stripped
    non_greeting = fast_preclassify_query("السلام في العقيدة الإسلامية والتوحيد")
    assert non_greeting.greeting_type == "none"
    assert non_greeting.search_query_ar == "السلام في العقيدة الإسلامية والتوحيد"

    # 4. Schema includes has_islamic_greeting
    dec = ClarificationDecision(intent="aqeedah", has_islamic_greeting=True, search_query_ar="شروط لا إله إلا الله")
    assert dec.has_islamic_greeting is True

    # 5. Typo greetings & meta plan/capability queries stay out of OOD and preserve Aqeedah queries
    r_typo = fast_preclassify_query("السلام علسكم")
    assert r_typo.route == "fast_identity" and r_typo.greeting_type == "islamic"

    r_plan = fast_preclassify_query("اعمل لي خطة لتعلم التوحيد")
    assert r_plan.route == "fast_identity"

    r_real_q = fast_preclassify_query("ممكن تشرحلي شروط لا إله إلا الله؟")
    assert r_real_q.route == "fast_clear_arabic_aqeedah"


def test_sanitize_final_answer_removes_thoughts_and_parent_ids() -> None:
    dirty = (
        "<thought>Let me check PARENT_SEC_04_GRP_02</thought>\n"
        "معنى لا إله إلا الله (PARENT_SEC_04_GRP_02): لا معبود بحق إلا الله."
    )
    clean = sanitize_final_answer(dirty)
    assert "<thought>" not in clean
    assert "PARENT_SEC" not in clean
    assert "معنى لا إله إلا الله" in clean


def test_bidi_markdown_html_rtl_and_mixed_text() -> None:
    sample = (
        "معنى كلمة التوحيد «لا إله إلا الله» مع استخدام BM25:\n\n"
        "1. **النفي:** نفي الألوهية.\n"
        "2. **الإثبات:** إثبات العبادة لله.\n\n"
        "﴿وَمَا أَرْسَلْنَا مِن قَبْلِكَ مِن رَّسُولٍ﴾ [الأنبياء: 25]."
    )
    rendered = render_bidi_markdown_html(sample, lang="ar")
    assert 'class="gem-prose" dir="rtl"' in rendered
    assert '<ol>' in rendered
    assert '<bdi dir="ltr">BM25</bdi>' in rendered
    assert '<span class="gem-quran" dir="rtl">﴿وَمَا أَرْسَلْنَا مِن قَبْلِكَ مِن رَّسُولٍ﴾</span>' in rendered


def test_youtube_video_card_html_preview_and_no_markdown_codeblock_bug() -> None:
    from src.schemas.models import RecommendedVideo
    from ui.components import build_video_card_html, extract_youtube_id

    assert extract_youtube_id("https://www.youtube.com/watch?v=FXhqcQVJTnI") == "FXhqcQVJTnI"
    assert extract_youtube_id("https://youtu.be/w-BfRAYFn_c") == "w-BfRAYFn_c"

    vid = RecommendedVideo(
        video_id="VIDEO_MEANING_01",
        topic_key="TOPIC_MEANING",
        title="معنى لا إله إلا الله",
        speaker="الشيخ عبد الرزاق البدر",
        duration="16:53",
        url="https://www.youtube.com/watch?v=FXhqcQVJTnI",
        description="شرح معنى لا إله إلا الله",
        scope_note_ar=None,
    )
    card_html = build_video_card_html(vid)
    assert "\n" not in card_html
    assert 'href="https://www.youtube.com/watch?v=FXhqcQVJTnI"' in card_html
    assert 'target="_blank"' in card_html
    assert 'src="https://img.youtube.com/vi/FXhqcQVJTnI/hqdefault.jpg"' in card_html
    assert "الشيخ عبد الرزاق البدر" in card_html
    assert "16:53" in card_html
