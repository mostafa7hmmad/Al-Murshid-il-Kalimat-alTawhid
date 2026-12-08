"""Language detection, multi-dialect greeting handling, and fast deterministic pre-classifier."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal


_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A]{2,}")

DEFAULT_BOOK_TITLE = "كلمة التوحيد: لا إله إلا الله — فضائلها ومدلولها وشروطها ونواقضها"

IDENTITY_RESPONSE_AR = (
    "أهلاً بك، أنا **المرشد إلى كلمة التوحيد**، مساعدك المعرفي المتخصص حصريًا في العقيدة الإسلامية وموضوعات التوحيد. "
    "يسعدني مساعدتك في فهم معنى كلمة التوحيد «لا إله إلا الله»، وأركانها، وشروطها السبعة، وفضائلها، ونواقضها، "
    f"والمسائل العقدية المتعلقة بها استنادًا إلى كتاب «{DEFAULT_BOOK_TITLE}». كيف يمكنني مساعدتك اليوم؟"
)
IDENTITY_RESPONSE_EN = (
    "I am **Al-Murshid ila Kalimat al-Tawheed (The Guide to the Word of Tawheed)**, "
    "your specialized knowledge assistant dedicated exclusively to Islamic Aqeedah and Tawheed. "
    "I would be glad to help you understand the meaning of «La ilaha illa Allah», its pillars, "
    f"seven conditions, virtues, nullifiers, and related creed matters based on «{DEFAULT_BOOK_TITLE}». "
    "How may I assist you today?"
)

OUT_OF_DOMAIN_RESPONSE_AR = (
    "أنا متخصص في العقيدة الإسلامية وموضوعات التوحيد وما يتعلق بها، "
    "ويمكنني مساعدتك في فهم معاني التوحيد، وأركان وشروط لا إله إلا الله، "
    "وفضائلها ونواقضها، والمسائل المتعلقة بالعقيدة الإسلامية."
)
OUT_OF_DOMAIN_RESPONSE_EN = (
    "I specialize exclusively in Islamic Aqeedah and Tawheed topics. "
    "I can help you understand the meaning of Tawheed, the pillars, conditions, virtues, "
    "and nullifiers of La ilaha illa Allah, and related matters of Islamic creed."
)

EMPTY_QUERY_RESPONSE_AR = "يُرجى كتابة سؤالك المتعلق بالعقيدة الإسلامية والتوحيد حتى أتمكن من مساعدتك."
EMPTY_QUERY_RESPONSE_EN = "Please enter a question related to Islamic Aqeedah and Tawheed so I can help you."
ENGLISH_NOT_SUPPORTED_RESPONSE = (
    "I specialize in Arabic content only, not English, and we can continue the conversation in Arabic.\n\n"
    "أنا متخصص في المحتوى العربي فقط، ويمكننا إكمال المحادثة باللغة العربية."
)


def build_english_rejection_response(user_input: str) -> str:
    """Return a natural, context-aware English-to-Arabic redirect message."""
    low = (user_input or "").lower().strip()
    if any(k in low for k in ("why", "reason", "how come")):
        return (
            "I'm focused exclusively on Arabic content because my answers are grounded directly in an Arabic "
            "Islamic Aqeedah reference («كلمة التوحيد: لا إله إلا الله»), where preserving the exact Quranic, "
            "hadith, and scholarly wording in Arabic is essential. Feel free to ask in Arabic and I'll be glad to help!\n\n"
            "أعتمد في إجاباتي على كتاب عربي متخصص في العقيدة والتوحيد، وللحفاظ على دقة النصوص الشرعية والمصطلحات "
            "أقدّم المساعدة باللغة العربية فقط. يسعدني متابعة الحديث معك بالعربية!"
        )
    if any(k in low for k in ("hello", "hi", "hey", "salam", "assalam", "good morning", "good evening")):
        return (
            "Welcome! I specialize in Arabic content only, so I'm unable to continue in English—but I'd be "
            "happy to help you if we continue in Arabic.\n\n"
            "أهلاً بك! أنا متخصص في المحتوى العربي فقط، ويسعدني أن نكمل محادثتنا باللغة العربية."
        )
    return ENGLISH_NOT_SUPPORTED_RESPONSE

GreetingType = Literal["islamic", "general", "none"]

# Normalized greeting patterns anchored at the beginning of normalized text
_ISLAMIC_GREETING_RE = re.compile(
    r"^(?:"
    r"(?:ال)?سلام(?:\s+الله)?\s+عل(?:يكم|سكم|كيم|يمك|يكو)(?:\s+ورحمه\s+الله(?:\s+وبركاته)?)?"
    r"|سلامن\s+عل(?:يكم|سكم|كيم|يمك|يكو)(?:\s+ورحمه\s+الله(?:\s+وبركاته)?)?"
    r"|سلاما\s+عل(?:يكم|سكم|كيم|يمك|يكو)(?:\s+ورحمه\s+الله(?:\s+وبركاته)?)?"
    r"|عل(?:يكم|سكم|كيم)\s+السلام(?:\s+ورحمه\s+الله(?:\s+وبركاته)?)?"
    r"|السلام(?=$|[،,!.:-]+|\s+(?:يا|لو\s+سمحت|من\s+فضلك|اهلا|مرحبا|حياك|ما\s|هل\s|كيف\s|لماذا\s|اشرح|وضح|بين))"
    r"|(?:as[\s-]*)?salam(?:u|un)?\s+al(?:a[iy]|ei)k[uo]m(?:\s+wa\s*rahmat[au]llah[ia]?(?:\s+wa\s*barakatuh[ua]?)?)?"
    r"|salam(?=$|[,!.:\-]+|\s+(?:brother|please|what|how|why|can|could|explain))"
    r")(?=$|[\s،,!.:\-]+)",
    re.IGNORECASE,
)

_GENERAL_GREETING_RE = re.compile(
    r"^(?:"
    r"اهلا(?:\s+وسهلا)?(?:\s+بك(?:م)?)?"
    r"|اهلين"
    r"|يا\s+هلا"
    r"|هلا(?:\s+والله)?"
    r"|مرحبا(?:\s+بك(?:م)?)?"
    r"|مراحب"
    r"|حياك(?:\s+الله)?"
    r"|حياكم(?:\s+الله)?"
    r"|صباح\s+(?:الخير|النور)"
    r"|مساء\s+(?:الخير|النور)"
    r"|hello|hi+|hey|greetings|good\s+(?:morning|afternoon|evening)|welcome"
    r")(?=$|[\s،,!.:\-]+)",
    re.IGNORECASE,
)

_PLEASANTRY_RE = re.compile(
    r"^(?:"
    r"لو\s+سمحت(?:م)?"
    r"|من\s+فضلك(?:م)?"
    r"|بعد\s+اذنك(?:م)?"
    r"|يعطيك\s+العافيه"
    r"|جزاك\s+الله\s+خيرا?"
    r"|بارك\s+الله\s+فيك(?:م)?"
    r"|عندي\s+سؤال"
    r"|please|excuse\s+me|brother"
    r")(?=$|[\s،,!.:\-]+)",
    re.IGNORECASE,
)

_IDENTITY_PHRASES = {
    "من انت", "من أنت", "من حضرتك", "ما اسمك", "عرفني بنفسك", "عرف بنفسك",
    "ماذا تفعل", "كيف تساعدني", "ما تخصصك", "ما دورك",
    # Egyptian / Gulf / Levantine dialect variants
    "انت مين", "مين انت", "مين حضرتك", "اسمك ايه", "شو اسمك", "منو انت",
    "تقدر تساعدني ازاي", "تقدر تساعدني في ايه", "ممكن تساعدني في ايه", "بتعمل ايه",
    "تقدر تعمل ايه", "تقدر تقدملي ايه", "تقدر تقدم لي ايه", "هتقدر تفيدني بايه",
    "ايه اللي تقدر تقدمه", "ايه الي تقدر تقدمه", "ايه الي تقدر تعمله",
    "عرفني اكتر عنك", "عرفني اكتر عن اللي تقدر تقدمه", "عرفني اكتر عن الي تقدر تقدمه",
    "اعملي بلان", "اعملي بلان عن الي تقدر تعمله", "اعمل لي بلان",
    "ماذا تستطيع ان تقدم", "ما الذي تقدمه", "كيف يمكنك مساعدتي",
    "وش تقدر تسوي", "شو بتقدر تعمل",
    "who are you", "what are you", "what can you do", "introduce yourself", "what is your name",
    "how can you help", "how can you help me", "what can you help with", "tell me more about you",
    "tell me more about what you can do", "make me a plan", "study plan",
}

IdentityKind = Literal["greeting", "who", "capabilities", "study_plan", "more_details"]

_PLAN_MARKERS = (
    "بلان", "خطه", "جدول", "مسار", "نبدا منين", "ابدا منين", "ابدا ازاي", "نبدا ازاي", "خطوه بخطوه",
    "roadmap", "study plan", "where to start", "how to start", "learning plan", "plan",
)
_NON_AQEEDAH_PLAN_EXCLUSIONS = (
    "تسويق", "سفر", "دايت", "رجيم", "مشروع", "شركه", "بيزنس", "مذاكره ثانويه", "برمجه",
    "marketing", "business", "diet", "workout", "travel", "software", "coding", "project",
)
_META_CAPABILITY_RE = re.compile(
    r"(?:"
    r"تقدر\s+(?:تساعد|تقدم|تعمل|تفيد|تسوي)"
    r"|تقدملي|تقدم\s+لي|تفيدني|تساعدني\s+(?:ازاي|في\s+ايه|بإيه|بايه|بماذا)"
    r"|بتعمل\s+ايه|بتقدم\s+ايه|الي\s+تقدر\s+(?:تعمله|تقدمه)|اللي\s+تقدر\s+(?:تعمله|تقدمه)"
    r"|ماذا\s+تستطيع|ما\s+الذي\s+تقدمه|كيف\s+يمكنك\s+مساعدتي"
    r"|what\s+can\s+you\s+(?:do|offer|help)|how\s+can\s+you\s+help"
    r")",
    re.IGNORECASE,
)
_MORE_DETAILS_MARKERS = (
    "اكتر", "اكثر", "تفاصيل", "بالتفصيل", "مزيد", "زياده", "خدماتك", "مميزاتك",
    "more", "details", "detail", "elaborate", "else",
)
_CAPABILITY_MARKERS = (
    "تساعد", "ساعدني", "مساعدتي", "تقدر", "تستطيع", "تقدم", "تفيدني", "تعمل", "بتعمل", "تسوي", "تفعل",
    "وظيفتك", "دورك", "تخصصك", "مجالك",
    "help", "can you do", "capabilit", "what do you do", "offer",
)

_CAPABILITIES_BODY_AR = (
    "أقدر أفيدك وأساعدك في فهم العقيدة والتوحيد من كتاب «{book}» من خلال:\n\n"
    "1. **فهم معنى كلمة التوحيد «لا إله إلا الله»:** بيان حقيقتها وركنيها (النفي والإثبات).\n"
    "2. **شروطها السبعة:** شرح العلم واليقين والإخلاص والصدق والمحبة والانقياد والقبول مع أدلتها.\n"
    "3. **فضائلها:** استعراض فضائلها العظيمة في القرآن الكريم والسنة النبوية.\n"
    "4. **نواقضها والأدلة الشرعية:** توضيح ما ينقض هذه الكلمة مع التمييز الدقيق بين الآيات والأحاديث والآثار.\n\n"
    "ولو حابب نبدأ مع بعض، نقدر نبدأ بفهم **معنى كلمة التوحيد** ثم ننتقل إلى **أركانها وشروطها السبعة** فالفضائل والنواقض — تحب نبدأ بأول خطوة؟"
)
_CAPABILITIES_BODY_EN = (
    "I can help you understand Islamic Aqeedah and Tawheed from «{book}» across four main areas:\n\n"
    "1. **Meaning of «La ilaha illa Allah»:** explaining its reality and its two pillars (negation and affirmation).\n"
    "2. **Its seven conditions:** knowledge, certainty, sincerity, truthfulness, love, submission, and acceptance, with their evidence.\n"
    "3. **Its virtues:** what the Quran and Sunnah mention about the greatness of this word.\n"
    "4. **Its nullifiers & verified evidence:** clarifying what contradicts Tawheed while carefully distinguishing verses, hadiths, and scholarly statements.\n\n"
    "If you'd like to begin step by step, we can start with the **meaning of Tawheed**, then move to its pillars, conditions, virtues, and nullifiers — shall we start there?"
)
_PLAN_BODY_AR = (
    "بكل سرور! هذه خطة عملية مبسّطة نتدرّج بها معًا في تعلم كلمة التوحيد من كتاب «{book}»:\n\n"
    "1. **الخطوة الأولى — معنى الكلمة وأركانها:** نبدأ بفهم معنى «لا إله إلا الله» وحقيقة النفي والإثبات.\n"
    "2. **الخطوة الثانية — الشروط السبعة:** ننتقل بعد ذلك إلى شروط قبولها السبعة وأمثلتها وأدلتها.\n"
    "3. **الخطوة الثالثة — فضائلها وثمراتها:** نتعرف على فضلها العظيم في الدنيا والآخرة من القرآن والسنة.\n"
    "4. **الخطوة الرابعة — نواقضها وما يضادها:** نختم بمعرفة الأمور التي تنقض التوحيد ليحذرها المسلم.\n\n"
    "لو جاهز، نقدر نبدأ الآن بالخطوة الأولى؛ هل تحب أن أشرح لك **معنى لا إله إلا الله وأركانها** أولًا؟"
)
_PLAN_BODY_EN = (
    "Gladly! Here is a clear 4-step plan to learn «La ilaha illa Allah» smoothly from «{book}»:\n\n"
    "1. **Step 1 — Meaning & Pillars:** start with what «La ilaha illa Allah» means and its two pillars (negation and affirmation).\n"
    "2. **Step 2 — The Seven Conditions:** move on to the seven conditions required for its acceptance and their proofs.\n"
    "3. **Step 3 — Its Virtues:** explore its virtues in the Quran and Sunnah.\n"
    "4. **Step 4 — Its Nullifiers:** finish by learning the matters that nullify Tawheed so a believer avoids them.\n\n"
    "Whenever you are ready, we can start right away with Step 1 — would you like me to explain **the meaning and pillars of La ilaha illa Allah** first?"
)
_MORE_DETAILS_BODY_AR = (
    "وإليك مزيدًا من التفاصيل عن طريقة عملي:\n\n"
    "- **مصدر الإجابات:** أعتمد على نصوص كتاب «{book}» للشيخ عبد الرزاق بن عبد المحسن البدر؛ أبحث فيه عن المقاطع الأقرب لسؤالك ثم أصوغ الإجابة منها دون اختلاق نصوص أو أحاديث.\n"
    "- **التوضيح عند الحاجة:** إذا كان سؤالك يحتمل أكثر من معنى، أسألك سؤالًا توضيحيًا قصيرًا قبل الإجابة.\n"
    "- **الدروس المرئية:** عندما يحتاج الموضوع إلى شرح أوسع، قد أرشّح لك درسًا مرئيًا تكميليًا مناسبًا لسؤالك.\n"
    "- **اللغة:** أجيبك بلغة سؤالك، العربية أو الإنجليزية.\n"
    "- **حدود التخصص:** لا أجيب عن الموضوعات الخارجة عن العقيدة الإسلامية والتوحيد، مثل البرمجة أو الطقس أو المسائل العامة.\n\n"
    "ما الموضوع الذي تودّ أن نبدأ به؟"
)
_MORE_DETAILS_BODY_EN = (
    "Here are more details about how I work:\n\n"
    "- **Source of answers:** I rely on the text of «{book}» by Sheikh Abdul-Razzaq al-Badr; I search it for the passages closest to your question and build the answer from them, without inventing texts or hadiths.\n"
    "- **Clarification when needed:** if your question can mean more than one thing, I ask one short clarifying question first.\n"
    "- **Video lessons:** when a topic needs a broader explanation, I may recommend a relevant supplementary video lesson.\n"
    "- **Language:** I reply in the language of your question, Arabic or English.\n"
    "- **Scope:** I do not answer topics outside Islamic Aqeedah and Tawheed, such as programming, weather, or general matters.\n\n"
    "Which topic would you like to start with?"
)

_AQEEDAH_ANCHORS = (
    "لا اله الا الله", "لا إله إلا الله", "التوحيد", "توحيد", "كلمة التوحيد",
    "العقيدة", "عقيدة", "الشرك", "شرك", "الطاغوت", "الالوهية", "الألوهية",
    "الربوبية", "الاسماء والصفات", "الأسماء والصفات", "الشهادة", "النفي والاثبات",
    "شروط", "نواقض", "فضائل", "اركان", "أركان", "الايمان", "الإيمان", "الكفر",
    "الردة", "الوسائط", "الاستغاثة", "السحر", "النفاق", "الله", "العبادة", "قران", "قرآن", "حديث",
    "tawheed", "tawhid", "aqeedah", "aqidah", "la ilaha illa allah", "shahadah",
    "shirk", "rububiyyah", "uluhiyyah", "asma", "sifat", "nullifiers", "pillars", "virtues", "conditions",
)

_CLEAR_OUT_OF_DOMAIN_MARKERS = (
    "python", "بايثون", "machine learning", "deep learning", "تعلم الالة", "تعلم الآلة",
    "write an email", "business email", "اكتب ايميل", "اكتب إيميل", "بريد الكتروني", "بريد إلكتروني",
    "javascript", "typescript", "java ", "c++", "html", "css", "sql", "react", "docker",
    "weather", "الطقس", "درجة الحرارة", "solve ", "equation", "معادلة", "رياضيات", "كيمياء", "فيزياء",
    "programming", "برمجة", "code ", "كود", "algorithm", "خوارزمية", "recipe", "وصفة طبخ",
)

_AMBIGUOUS_BARE_TERMS = (
    "الأول", "الاول", "الثاني", "الثالث", "الرابع", "الخامس", "السادس", "السابع",
    "الثامن", "التاسع", "العاشر", "الأولى", "الاولى", "ما الدليل", "اشرحه", "فصله", "وضح أكثر",
)


@dataclass
class FastRouteResult:
    """Result of sub-millisecond deterministic pre-classification."""

    route: Literal["empty", "fast_identity", "fast_out_of_domain", "fast_clear_arabic_aqeedah", "needs_llm"]
    user_language: Literal["ar", "en"]
    greeting_type: GreetingType = "none"
    direct_message: str | None = None
    search_query_ar: str | None = None


def detect_query_language(text: str) -> Literal["ar", "en"]:
    """Determine primary user language ('ar' or 'en') robustly on mixed queries."""
    cleaned = _URL_RE.sub(" ", text or "").strip()
    ar_cnt = len(_ARABIC_CHAR_RE.findall(cleaned))
    la_cnt = len(_LATIN_CHAR_RE.findall(cleaned))
    total = ar_cnt + la_cnt
    if total == 0:
        return "ar"
    ratio = ar_cnt / total
    if ar_cnt >= 2 and (ratio >= 0.20 or len(_ARABIC_WORD_RE.findall(cleaned)) >= 1):
        return "ar"
    return "en"


def _norm_basic(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", t)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ة", "ه").replace("ى", "ي")
    t = re.sub(r"[؟?!.,،؛:\"'`()]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _normalize_with_index_map(raw: str) -> tuple[str, list[int]]:
    """Normalize text for greeting regexes while preserving character index mapping to raw text."""
    norm_chars: list[str] = []
    idx_map: list[int] = []
    char_fold = {"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي"}
    for idx, ch in enumerate(raw):
        if "\u064b" <= ch <= "\u065f" or ch in ("\u0670", "\u0640"):
            continue
        mapped = char_fold.get(ch, ch.lower())
        norm_chars.append(mapped)
        idx_map.append(idx)
    return "".join(norm_chars), idx_map


def _consume_leading_prefix(raw: str, pattern: re.Pattern[str]) -> tuple[bool, str]:
    """Strip a single leading greeting/pleasantry match from raw text cleanly."""
    stripped_raw = raw.lstrip(" \t\r\n،,!-–—:؛.")
    norm, idx_map = _normalize_with_index_map(stripped_raw)
    match = pattern.match(norm)
    if not match:
        return False, raw.strip()
    end_norm_idx = match.end()
    if end_norm_idx >= len(idx_map):
        return True, ""
    raw_cut = idx_map[end_norm_idx]
    remainder = stripped_raw[raw_cut:].lstrip(" \t\r\n،,!-–—:؛.")
    return True, remainder


def analyze_greeting_and_strip(text: str) -> tuple[GreetingType, str]:
    """Detect leading Islamic/general greeting across dialects and return (greeting_type, clean_query)."""
    raw = (text or "").strip()
    if not raw:
        return "none", ""

    greeting_type: GreetingType = "none"
    current = raw

    # Iteratively strip chained greetings/pleasantries (e.g., "السلام عليكم، أهلاً، لو سمحت ...")
    for _ in range(4):
        matched_islamic, rem = _consume_leading_prefix(current, _ISLAMIC_GREETING_RE)
        if matched_islamic:
            greeting_type = "islamic"
            current = rem
            continue

        matched_general, rem = _consume_leading_prefix(current, _GENERAL_GREETING_RE)
        if matched_general:
            if greeting_type == "none":
                greeting_type = "general"
            current = rem
            continue

        matched_pleasantry, rem = _consume_leading_prefix(current, _PLEASANTRY_RE)
        if matched_pleasantry and rem:
            current = rem
            continue

        break

    return greeting_type, current.strip()


def detect_greeting_type(text: str) -> GreetingType:
    """Detect whether text opens with an Islamic greeting, general greeting, or none."""
    greeting_type, _ = analyze_greeting_and_strip(text)
    return greeting_type


def strip_leading_greetings(text: str) -> str:
    """Strip opening greetings and pleasantries so BM25/dense retrieval receives clean topic text."""
    _, remainder = analyze_greeting_and_strip(text)
    return remainder


def _is_meta_capability_or_plan_query(norm_text: str, has_aqeedah: bool) -> bool:
    """Detect flexible dialect capability or learning-plan requests directed at the assistant."""
    if not norm_text or len(norm_text.split()) > 14:
        return False
    if any(ex in norm_text for ex in _NON_AQEEDAH_PLAN_EXCLUSIONS):
        return False
    has_plan = any(m in norm_text for m in _PLAN_MARKERS)
    if has_plan:
        # Bare "plan" in English requires study/learn/assistant/aqeedah context unless multi-word Aqeedah plan
        if "plan" in norm_text.split() and not (
            has_aqeedah
            or any(k in norm_text for k in ("study", "learn", "start", "help", "can you", "me a plan", "tawheed", "aqeedah"))
        ):
            return False
        return True
    if not has_aqeedah and _META_CAPABILITY_RE.search(norm_text):
        return True
    return False


def classify_identity_kind(text: str) -> IdentityKind:
    """Classify what the user is asking: greeting, who, capabilities, study_plan, or more_details."""
    _, stripped = analyze_greeting_and_strip(text)
    norm = _norm_basic(stripped)
    if not norm:
        return "greeting"
    if any(m in norm for m in _PLAN_MARKERS):
        return "study_plan"
    if any(m in norm for m in _MORE_DETAILS_MARKERS):
        return "more_details"
    if any(m in norm for m in _CAPABILITY_MARKERS):
        return "capabilities"
    return "who"


def _greeting_prefix(user_language: Literal["ar", "en"], greeting_type: GreetingType) -> str:
    if greeting_type == "islamic":
        return "وعليكم السلام ورحمة الله وبركاته،\n\n" if user_language == "ar" else "Wa alaikum assalam wa rahmatullahi wa barakatuh,\n\n"
    if greeting_type == "general":
        return "أهلاً بك ومرحبًا،\n\n" if user_language == "ar" else "Welcome!\n\n"
    return ""


def build_contextual_identity_response(
    user_language: Literal["ar", "en"],
    greeting_type: GreetingType = "none",
    identity_kind: IdentityKind = "who",
    persona_introduced: bool = False,
    shown_kinds: list[str] | tuple[str, ...] = (),
    book_title: str = DEFAULT_BOOK_TITLE,
) -> str:
    """Build a question-aware, session-aware identity reply that never repeats the same paragraph."""
    ar = user_language == "ar"
    prefix = _greeting_prefix(user_language, greeting_type)
    caps = (_CAPABILITIES_BODY_AR if ar else _CAPABILITIES_BODY_EN).format(book=book_title)
    plan = (_PLAN_BODY_AR if ar else _PLAN_BODY_EN).format(book=book_title)
    more = (_MORE_DETAILS_BODY_AR if ar else _MORE_DETAILS_BODY_EN).format(book=book_title)
    short_intro = (
        "أنا **المرشد إلى كلمة التوحيد**، مساعدك المتخصص في العقيدة الإسلامية وموضوعات التوحيد.\n\n"
        if ar
        else "I am **Al-Murshid ila Kalimat al-Tawheed (The Guide to the Word of Tawheed)**, your assistant specialized in Islamic Aqeedah and Tawheed.\n\n"
    )

    if identity_kind == "study_plan":
        intro = "" if persona_introduced else short_intro
        return f"{prefix}{intro}{plan}"

    if identity_kind == "more_details":
        intro = "" if persona_introduced else short_intro
        body = more if "capabilities" in shown_kinds else f"{caps}\n\n{more}"
        return f"{prefix}{intro}{body}"

    if identity_kind == "capabilities":
        intro = "" if persona_introduced else short_intro
        if "capabilities" in shown_kinds:
            return f"{prefix}{intro}{more}"
        return f"{prefix}{intro}{caps}"

    # greeting / who
    if not persona_introduced:
        return build_identity_response(user_language, greeting_type)
    if identity_kind == "greeting":
        follow = (
            "يسعدني تواصلك معي مجددًا. تفضّل بسؤالك عن كلمة التوحيد ومعناها أو شروطها أو فضائلها أو نواقضها."
            if ar
            else "Glad to hear from you again. Feel free to ask about the meaning, conditions, virtues, or nullifiers of La ilaha illa Allah."
        )
        return f"{prefix}{follow}"
    follow = (
        "كما ذكرتُ، أنا **المرشد إلى كلمة التوحيد**. إن أحببت، اسألني «تقدر تساعدني في إيه؟» لأعرض لك الموضوعات التي أغطيها، أو ابدأ مباشرةً بسؤالك العقدي."
        if ar
        else "As mentioned, I am **Al-Murshid ila Kalimat al-Tawheed**. Ask me \"What can you help with?\" to see the topics I cover, or go straight to your creed question."
    )
    return f"{prefix}{follow}"


def build_identity_response(
    user_language: Literal["ar", "en"],
    greeting_type: GreetingType = "none",
) -> str:
    """Format the persona self-introduction with appropriate multi-dialect greeting reply."""
    if user_language == "ar":
        if greeting_type == "islamic":
            return f"وعليكم السلام ورحمة الله وبركاته،\n\n{IDENTITY_RESPONSE_AR}"
        if greeting_type == "general":
            body = IDENTITY_RESPONSE_AR.removeprefix("أهلاً بك، ")
            return f"أهلاً بك ومرحبًا، {body}"
        return IDENTITY_RESPONSE_AR

    if greeting_type == "islamic":
        return f"Wa alaikum assalam wa rahmatullahi wa barakatuh,\n\n{IDENTITY_RESPONSE_EN}"
    if greeting_type == "general":
        return f"Welcome!\n\n{IDENTITY_RESPONSE_EN}"
    return IDENTITY_RESPONSE_EN


def fast_preclassify_query(user_input: str, has_pending_clarification: bool = False) -> FastRouteResult:
    """Fast (<1 ms) pre-router stripping greetings and bypassing unnecessary LLM calls on obvious cases."""
    raw = (user_input or "").strip()
    cleaned_alpha = _URL_RE.sub(" ", raw).strip()
    ar_cnt = len(_ARABIC_CHAR_RE.findall(cleaned_alpha))
    la_cnt = len(_LATIN_CHAR_RE.findall(cleaned_alpha))
    lang = detect_query_language(raw)

    if ar_cnt + la_cnt == 0:
        return FastRouteResult(
            route="empty",
            user_language="ar",
            direct_message=EMPTY_QUERY_RESPONSE_AR,
        )

    # Arabic-only policy: reject all English-only inputs immediately (<1 ms)
    if lang == "en":
        return FastRouteResult(
            route="fast_out_of_domain",
            user_language="en",
            direct_message=build_english_rejection_response(raw),
        )

    greeting_type, stripped_query = analyze_greeting_and_strip(raw)
    norm_full = _norm_basic(raw)
    norm_stripped = _norm_basic(stripped_query)
    identity_norm_set = {_norm_basic(p) for p in _IDENTITY_PHRASES}
    effective_norm = norm_stripped or norm_full
    has_aqeedah = any(_norm_basic(a) in effective_norm for a in _AQEEDAH_ANCHORS)
    has_ood = any(_norm_basic(m) in effective_norm for m in _CLEAR_OUT_OF_DOMAIN_MARKERS)

    # 1. Standalone greeting, capability/plan query, or identity question -> instant persona reply
    is_standalone_greeting = greeting_type != "none" and not norm_stripped
    is_identity_question = (
        (norm_full in identity_norm_set)
        or (bool(norm_stripped) and norm_stripped in identity_norm_set)
        or (not has_ood and _is_meta_capability_or_plan_query(effective_norm, has_aqeedah))
    )
    if not has_pending_clarification and (is_standalone_greeting or is_identity_question):
        return FastRouteResult(
            route="fast_identity",
            user_language=lang,
            greeting_type=greeting_type,
            direct_message=build_identity_response(lang, greeting_type),
        )

    # 2. Clear out-of-domain queries -> immediate specialization decline
    if not has_pending_clarification and has_ood and not has_aqeedah:
        return FastRouteResult(
            route="fast_out_of_domain",
            user_language=lang,
            greeting_type=greeting_type,
            direct_message=OUT_OF_DOMAIN_RESPONSE_AR if lang == "ar" else OUT_OF_DOMAIN_RESPONSE_EN,
        )

    # 3. Fast-path clear self-contained Arabic Aqeedah questions (with greetings stripped from search_query_ar)
    if not has_pending_clarification and lang == "ar" and has_aqeedah:
        words = effective_norm.split()
        is_bare_ordinal = len(words) <= 4 and any(_norm_basic(b) in effective_norm for b in _AMBIGUOUS_BARE_TERMS) and not any(
            k in effective_norm for k in ("شروط", "شرط", "نواقض", "ناقض", "ركن", "ركني", "اركان")
        )
        if len(words) >= 2 and not is_bare_ordinal:
            return FastRouteResult(
                route="fast_clear_arabic_aqeedah",
                user_language="ar",
                greeting_type=greeting_type,
                search_query_ar=stripped_query or raw,
            )

    return FastRouteResult(route="needs_llm", user_language=lang, greeting_type=greeting_type)
