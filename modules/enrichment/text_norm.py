"""Multilingual text canonicalization, phonetic unit estimation, and ASR hallucination detectors."""

import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .lang_profiles import (
    get_boh_substrings,
    get_language_profile,
    normalize_language_code,
)

DEFAULT_BOH_SUBSTRINGS: Tuple[str, ...] = get_boh_substrings("ja")

_BRACKETED_TAG_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"【.*?】"),
    re.compile(r"\[.*?\]"),
    re.compile(r"♪.*?♪"),
)

_PAREN_TAG_PATTERN_CACHE: Dict[str, re.Pattern[str]] = {}

_ELLIPSIS_PATTERN = re.compile(r"(?:。{2,}|\.{2,}|…{2,})")
_EXCLAMATION_PATTERN = re.compile(r"[!！]+")
_QUESTION_PATTERN = re.compile(r"[?？]+")
_JA_WAVEDASH_PATTERN = re.compile(r"(?<!\d)[〜～~]+(?!\d)")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_VOWEL_CLUSTER_PATTERN = re.compile(r"[aeiouyаеёиоуыэюя]+")

_SMALL_KANA_NO_MORA = frozenset("ゃゅょぁぃぅぇぉャュョァィゥェォゎヮ")


def _strip_control_chars(text: str) -> str:
    return "".join(
        ch
        for ch in text
        if ch in ("\t", "\n", "\r")
        or unicodedata.category(ch) not in ("Cc", "Cf")
    )


def _extract_phonetic_chars(text: str) -> str:
    """Return only spoken/phonetic characters (exclude P*, S*, Z*, C* and whitespace)."""
    if not text:
        return ""
    return "".join(
        ch
        for ch in text
        if not ch.isspace()
        and unicodedata.category(ch)[0] not in ("P", "S", "Z", "C")
    )


def _get_paren_tag_pattern(language_code: str, tags: Tuple[str, ...]) -> Optional[re.Pattern[str]]:
    if not tags:
        return None
    cached = _PAREN_TAG_PATTERN_CACHE.get(language_code)
    if cached is not None:
        return cached
    escaped = "|".join(re.escape(tag) for tag in sorted(tags, key=len, reverse=True))
    pattern = re.compile(rf"\(\s*(?:{escaped})\s*\)", re.IGNORECASE)
    _PAREN_TAG_PATTERN_CACHE[language_code] = pattern
    return pattern


def canonicalize_text(text: str, language: str = "ja") -> str:
    """Normalize transcript text according to the target language profile."""
    if not text:
        return ""

    profile = get_language_profile(language)
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _strip_control_chars(normalized)

    for pattern in _BRACKETED_TAG_PATTERNS:
        normalized = pattern.sub("", normalized)

    paren_pattern = _get_paren_tag_pattern(profile.code, profile.non_speech_tags)
    if paren_pattern is not None:
        normalized = paren_pattern.sub("", normalized)

    if profile.punctuation_style == "cjk":
        normalized = _ELLIPSIS_PATTERN.sub("…", normalized)
        normalized = _EXCLAMATION_PATTERN.sub("！", normalized)
        normalized = _QUESTION_PATTERN.sub("？", normalized)
        if profile.code == "ja":
            # NFKC turns full-width '～' into ASCII '~'; unify Japanese prolonged wave-dashes to 'ー'
            # while leaving numeric ranges like '10~20' untouched.
            normalized = _JA_WAVEDASH_PATTERN.sub("ー", normalized)
    else:
        normalized = _ELLIPSIS_PATTERN.sub("...", normalized)
        normalized = _EXCLAMATION_PATTERN.sub("!", normalized)
        normalized = _QUESTION_PATTERN.sub("?", normalized)

    normalized = _WHITESPACE_PATTERN.sub(" ", normalized).strip()
    return normalized


def canonicalize_japanese_text(text: str) -> str:
    """Backward-compatible wrapper for Japanese transcript canonicalization."""
    return canonicalize_text(text, language="ja")


def _is_cjk_ideograph(code: int) -> bool:
    return (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF)


def _is_kana(ch: str, code: int) -> bool:
    return (0x3040 <= code <= 0x309F) or (0x30A0 <= code <= 0x30FF) or ch == "ー"


def _is_hangul(code: int) -> bool:
    return (
        (0xAC00 <= code <= 0xD7A3)
        or (0x1100 <= code <= 0x11FF)
        or (0x3130 <= code <= 0x318F)
    )


def _is_phonetic_char(ch: str) -> bool:
    return not ch.isspace() and unicodedata.category(ch)[0] not in ("P", "S", "Z", "C")


def _count_ja_morae(clean_text: str) -> float:
    mora_count = 0.0
    for ch in clean_text:
        if ch in _SMALL_KANA_NO_MORA:
            continue
        code = ord(ch)
        if _is_kana(ch, code):
            mora_count += 1.0
        elif _is_cjk_ideograph(code):
            mora_count += 1.8
        else:
            mora_count += 1.0
    return round(mora_count, 4)


def _estimate_word_syllables(word: str) -> float:
    lower = word.lower()
    stripped = "".join(
        ch for ch in unicodedata.normalize("NFD", lower) if unicodedata.category(ch) != "Mn"
    )
    clusters = _VOWEL_CLUSTER_PATTERN.findall(stripped)
    syllables = len(clusters)
    if (
        len(lower) > 2
        and lower.isascii()
        and lower.endswith("e")
        and lower[-2] not in "aeiouy"
        and syllables > 1
    ):
        syllables -= 1
    return float(max(1, syllables))


def _count_syllable_units(canonical_text: str) -> float:
    total = 0.0
    word_chars: List[str] = []

    def _flush_word() -> None:
        nonlocal total
        if word_chars:
            total += _estimate_word_syllables("".join(word_chars))
            word_chars.clear()

    for ch in canonical_text:
        code = ord(ch)
        if _is_cjk_ideograph(code) or _is_hangul(code):
            _flush_word()
            total += 1.0
        elif _is_kana(ch, code):
            _flush_word()
            if ch not in _SMALL_KANA_NO_MORA:
                total += 1.0
        elif "0" <= ch <= "9":
            _flush_word()
            total += 1.0
        elif _is_phonetic_char(ch):
            word_chars.append(ch)
        elif ch in ("'", "’") and word_chars:
            continue
        else:
            _flush_word()

    _flush_word()
    return round(total, 4)


def count_phonetic_units(
    canonical_text: str,
    language: str = "ja",
) -> Tuple[int, float, str]:
    """Count clean phonetic chars and estimate language-aware phonetic units."""
    profile = get_language_profile(language)
    unit_type = profile.unit_type
    clean_text = _extract_phonetic_chars(canonical_text)
    clean_char_count = len(clean_text)
    if clean_char_count == 0:
        return 0, 0.0, unit_type

    if profile.code == "ja":
        return clean_char_count, _count_ja_morae(clean_text), unit_type

    if profile.code == "vi":
        tokens = [tok for tok in canonical_text.split() if _extract_phonetic_chars(tok)]
        return clean_char_count, round(float(len(tokens)), 4), unit_type

    return clean_char_count, _count_syllable_units(canonical_text), unit_type


def count_japanese_phonetic_units(canonical_text: str) -> Tuple[int, float]:
    """Backward-compatible wrapper returning (clean_char_count, estimated_mora_count)."""
    clean_char_count, estimated_mora_count, _ = count_phonetic_units(
        canonical_text,
        language="ja",
    )
    return clean_char_count, estimated_mora_count


def compute_speaking_rates(
    canonical_text: str,
    speech_duration_sec: float,
    language: str = "ja",
) -> Dict[str, Any]:
    """Compute language-aware speaking rates with a 0.2s duration floor."""
    lang = normalize_language_code(language)
    clean_char_count, estimated_unit_count, speech_unit_type = count_phonetic_units(
        canonical_text,
        language=lang,
    )
    if not math.isfinite(speech_duration_sec) or speech_duration_sec < 0.2:
        clamped_duration = 0.2
    else:
        clamped_duration = float(speech_duration_sec)

    effective_cps = clean_char_count / clamped_duration
    effective_unit_rate = estimated_unit_count / clamped_duration

    return {
        "language": lang,
        "speech_unit_type": speech_unit_type,
        "clean_char_count": clean_char_count,
        "estimated_unit_count": estimated_unit_count,
        "estimated_mora_count": estimated_unit_count,
        "speech_duration_sec": clamped_duration,
        "effective_cps": effective_cps,
        "effective_unit_rate": effective_unit_rate,
        "effective_mora_rate": effective_unit_rate,
    }


def detect_boh_hallucination(
    raw_text: str,
    blacklist: Optional[Sequence[str]] = None,
    language: str = "ja",
    extra_blacklist: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Return the matched blacklist substring if raw_text contains a BOH hallucination."""
    if not raw_text:
        return None

    if blacklist is None:
        effective_blacklist: Sequence[str] = get_boh_substrings(
            language,
            extra=extra_blacklist,
        )
    elif extra_blacklist:
        effective_blacklist = tuple(blacklist) + tuple(extra_blacklist)
    else:
        effective_blacklist = blacklist

    raw_lower = raw_text.lower()
    nfkc_lower = unicodedata.normalize("NFKC", raw_text).lower()
    for entry in effective_blacklist:
        if not entry:
            continue
        entry_lower = entry.lower()
        entry_nfkc_lower = unicodedata.normalize("NFKC", entry).lower()
        if entry_lower in raw_lower or entry_nfkc_lower in nfkc_lower:
            return entry
    return None


def _has_word_ngram_repetition(words: List[str], max_consecutive_repeats: int) -> bool:
    min_occurrences = max_consecutive_repeats + 1
    num_words = len(words)
    for n in (1, 2, 3, 4):
        span = n * min_occurrences
        if num_words < span:
            continue
        for start in range(num_words - span + 1):
            ngram = words[start : start + n]
            if all(
                words[start + k * n : start + (k + 1) * n] == ngram
                for k in range(1, min_occurrences)
            ):
                return True
    return False


def detect_repetition_anomaly(
    canonical_text: str,
    max_consecutive_repeats: int = 4,
    language: str = "ja",
) -> bool:
    """Return True if a 1-4 char unit or 1-4 word n-gram repeats > max_consecutive_repeats times."""
    if max_consecutive_repeats < 1:
        raise ValueError("max_consecutive_repeats must be >= 1")
    clean_text = _extract_phonetic_chars(canonical_text)
    if not clean_text:
        return False

    char_pattern = re.compile(rf"(.{{1,4}})\1{{{max_consecutive_repeats},}}")
    if char_pattern.search(clean_text) is not None:
        return True

    words = [
        phonetic.lower()
        for tok in canonical_text.split()
        if (phonetic := _extract_phonetic_chars(tok))
    ]
    return _has_word_ngram_repetition(words, max_consecutive_repeats)
