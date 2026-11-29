"""Language profile registry for multilingual ASR normalization and QC defaults."""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

COMMON_BOH_SUBSTRINGS: Tuple[str, ...] = (
    "Amara.org",
    "Subtitles by",
)

_UNIVERSAL_NON_SPEECH_TAGS: Tuple[str, ...] = (
    "laughter",
    "laugh",
    "laughing",
    "sigh",
    "sighs",
    "music",
    "applause",
    "cough",
    "coughing",
    "crying",
    "inaudible",
    "silence",
    "bgm",
    "sfx",
)

_JA_BOH_SUBSTRINGS: Tuple[str, ...] = (
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "チャンネル登録",
    "高評価",
    "字幕:",
    "字幕：",
    "翻訳:",
    "翻訳：",
    "サブタイトル",
    "MBCニュース",
    "Amara.org",
    "Thank you for watching",
    "Subtitles by",
    "提供:",
)

_EN_BOH_SUBSTRINGS: Tuple[str, ...] = (
    "Thank you for watching",
    "Thanks for watching",
    "Subscribe to",
    "Like and subscribe",
    "Please subscribe",
    "Captions by",
    "MBC news",
) + COMMON_BOH_SUBSTRINGS

_VI_BOH_SUBSTRINGS: Tuple[str, ...] = (
    "Hãy subscribe",
    "Đăng ký kênh",
    "Cảm ơn các bạn đã xem",
    "Cảm ơn đã theo dõi",
    "Phụ đề bởi",
    "Người dịch:",
) + COMMON_BOH_SUBSTRINGS

_ZH_BOH_SUBSTRINGS: Tuple[str, ...] = (
    "感谢观看",
    "谢谢观看",
    "请订阅",
    "字幕提供",
    "字幕:",
) + COMMON_BOH_SUBSTRINGS

_KO_BOH_SUBSTRINGS: Tuple[str, ...] = (
    "시청해 주셔서 감사합니다",
    "구독과 좋아요",
    "MBC 뉴스",
    "자막:",
) + COMMON_BOH_SUBSTRINGS

ISO_LANGUAGE_LABELS: Dict[str, str] = {
    "ja": "Japanese",
    "jp": "Japanese",
    "en": "English",
    "vi": "Vietnamese",
    "zh": "Chinese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "th": "Thai",
    "id": "Indonesian",
}

_LANGUAGE_CODE_ALIASES: Dict[str, str] = {
    "jp": "ja",
    "jpn": "ja",
    "eng": "en",
    "vie": "vi",
    "zho": "zh",
    "chi": "zh",
    "cmn": "zh",
    "kor": "ko",
    "fra": "fr",
    "fre": "fr",
    "deu": "de",
    "ger": "de",
    "spa": "es",
    "ita": "it",
    "por": "pt",
    "rus": "ru",
    "tha": "th",
    "ind": "id",
}


@dataclass(frozen=True)
class LanguageProfile:
    """Language-specific normalization, phonetic-unit, and QC rate profile."""

    code: str
    display_name: str
    unit_type: str
    punctuation_style: str
    non_speech_tags: Tuple[str, ...]
    boh_substrings: Tuple[str, ...]
    asr_rate_defaults: Dict[str, float]
    gold_rate_defaults: Dict[str, float]
    silver_rate_defaults: Dict[str, float]


LANGUAGE_PROFILES: Dict[str, LanguageProfile] = {
    "ja": LanguageProfile(
        code="ja",
        display_name="Japanese",
        unit_type="mora",
        punctuation_style="cjk",
        non_speech_tags=(
            "笑",
            "ため息",
            "咳払い",
            "泣",
            "拍手",
            "音楽",
            "息",
        )
        + _UNIVERSAL_NON_SPEECH_TAGS,
        boh_substrings=_JA_BOH_SUBSTRINGS,
        asr_rate_defaults={
            "min_effective_cps": 1.2,
            "max_effective_cps": 18.0,
            "max_effective_unit_rate": 25.0,
        },
        gold_rate_defaults={
            "min_effective_cps": 2.0,
            "max_effective_cps": 15.0,
        },
        silver_rate_defaults={
            "min_effective_cps": 1.2,
            "max_effective_cps": 18.0,
        },
    ),
    "zh": LanguageProfile(
        code="zh",
        display_name="Chinese",
        unit_type="hanzi_syllable",
        punctuation_style="cjk",
        non_speech_tags=(
            "笑",
            "笑声",
            "叹气",
            "咳嗽",
            "哭",
            "掌声",
            "音乐",
            "静音",
        )
        + _UNIVERSAL_NON_SPEECH_TAGS,
        boh_substrings=_ZH_BOH_SUBSTRINGS,
        asr_rate_defaults={
            "min_effective_cps": 1.0,
            "max_effective_cps": 12.0,
            "max_effective_unit_rate": 14.0,
        },
        gold_rate_defaults={
            "min_effective_cps": 1.5,
            "max_effective_cps": 10.0,
        },
        silver_rate_defaults={
            "min_effective_cps": 1.0,
            "max_effective_cps": 12.0,
        },
    ),
    "ko": LanguageProfile(
        code="ko",
        display_name="Korean",
        unit_type="hangul_syllable",
        punctuation_style="ascii",
        non_speech_tags=(
            "웃음",
            "한숨",
            "기침",
            "울음",
            "박수",
            "음악",
            "침묵",
        )
        + _UNIVERSAL_NON_SPEECH_TAGS,
        boh_substrings=_KO_BOH_SUBSTRINGS,
        asr_rate_defaults={
            "min_effective_cps": 1.2,
            "max_effective_cps": 14.0,
            "max_effective_unit_rate": 16.0,
        },
        gold_rate_defaults={
            "min_effective_cps": 1.8,
            "max_effective_cps": 12.0,
        },
        silver_rate_defaults={
            "min_effective_cps": 1.2,
            "max_effective_cps": 14.0,
        },
    ),
    "vi": LanguageProfile(
        code="vi",
        display_name="Vietnamese",
        unit_type="syllable",
        punctuation_style="ascii",
        non_speech_tags=(
            "cười",
            "thở dài",
            "nhạc",
            "vỗ tay",
            "ho",
            "khóc",
            "im lặng",
        )
        + _UNIVERSAL_NON_SPEECH_TAGS,
        boh_substrings=_VI_BOH_SUBSTRINGS,
        asr_rate_defaults={
            "min_effective_cps": 2.5,
            "max_effective_cps": 30.0,
            "max_effective_unit_rate": 12.0,
        },
        gold_rate_defaults={
            "min_effective_cps": 4.0,
            "max_effective_cps": 26.0,
        },
        silver_rate_defaults={
            "min_effective_cps": 2.5,
            "max_effective_cps": 30.0,
        },
    ),
    "en": LanguageProfile(
        code="en",
        display_name="English",
        unit_type="syllable_est",
        punctuation_style="ascii",
        non_speech_tags=_UNIVERSAL_NON_SPEECH_TAGS,
        boh_substrings=_EN_BOH_SUBSTRINGS,
        asr_rate_defaults={
            "min_effective_cps": 3.0,
            "max_effective_cps": 32.0,
            "max_effective_unit_rate": 14.0,
        },
        gold_rate_defaults={
            "min_effective_cps": 5.0,
            "max_effective_cps": 28.0,
        },
        silver_rate_defaults={
            "min_effective_cps": 3.0,
            "max_effective_cps": 32.0,
        },
    ),
    "generic": LanguageProfile(
        code="generic",
        display_name="Generic",
        unit_type="syllable_est",
        punctuation_style="ascii",
        non_speech_tags=_UNIVERSAL_NON_SPEECH_TAGS,
        boh_substrings=COMMON_BOH_SUBSTRINGS,
        asr_rate_defaults={
            "min_effective_cps": 3.0,
            "max_effective_cps": 32.0,
            "max_effective_unit_rate": 14.0,
        },
        gold_rate_defaults={
            "min_effective_cps": 5.0,
            "max_effective_cps": 28.0,
        },
        silver_rate_defaults={
            "min_effective_cps": 3.0,
            "max_effective_cps": 32.0,
        },
    ),
}


def normalize_language_code(language: Optional[str]) -> str:
    """Normalize a BCP-47/ISO language tag to a canonical lowercase base code."""
    if not language or not isinstance(language, str):
        return "generic"
    cleaned = language.strip().lower().replace("_", "-")
    if not cleaned or cleaned in ("auto", "unknown", "und", "generic"):
        return "generic"
    base = cleaned.split("-", 1)[0]
    if not base or base in ("auto", "unknown", "und", "generic"):
        return "generic"
    return _LANGUAGE_CODE_ALIASES.get(base, base)


def get_language_profile(language: Optional[str]) -> LanguageProfile:
    """Return the registered LanguageProfile for a language code, or 'generic'."""
    code = normalize_language_code(language)
    return LANGUAGE_PROFILES.get(code, LANGUAGE_PROFILES["generic"])


def get_language_label(language: Optional[str]) -> str:
    """Return a human-readable English label for a language tag."""
    code = normalize_language_code(language)
    if code in ISO_LANGUAGE_LABELS:
        return ISO_LANGUAGE_LABELS[code]
    if code == "generic":
        return LANGUAGE_PROFILES["generic"].display_name
    return code.upper()


def get_boh_substrings(
    language: Optional[str] = "ja",
    extra: Optional[Sequence[str]] = None,
) -> Tuple[str, ...]:
    """Return deduplicated BOH hallucination substrings for the given language."""
    profile = get_language_profile(language)
    combined = list(profile.boh_substrings)
    if extra:
        combined.extend(item for item in extra if item)
    return tuple(dict.fromkeys(combined))
