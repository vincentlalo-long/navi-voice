"""4-Gate ASR hallucination checks, corpus rate outlier filter, and 3-Tier (GOLD/SILVER/REJECT) QC engine."""

import math
from typing import Any, Dict, List, Optional, Tuple

from .lang_profiles import get_language_profile, normalize_language_code
from .schema import resolve_effective_emotion
from .text_norm import (
    count_phonetic_units,
    detect_boh_hallucination,
    detect_repetition_anomaly,
)


def _safe_float(value: Any, default: float) -> float:
    """Convert value to a finite float, returning default on None/invalid/non-finite."""
    if value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


DEFAULT_ASR_GATE_CFG: Dict[str, Any] = {
    "max_compression_ratio": 2.4,
    "min_avg_logprob": -1.0,
    "max_no_speech_prob": 0.6,
    "no_speech_min_avg_logprob": -0.8,
    "min_mean_word_prob": 0.45,
    "under_rate_min_duration_sec": 3.0,
    "min_effective_cps": 1.2,
    "max_effective_cps": 18.0,
    "max_effective_unit_rate": 25.0,
    "max_effective_mora_rate": 25.0,
    "max_consecutive_repeats": 4,
    "min_language_probability": None,
    "enforce_expected_language": False,
    "extra_boh_substrings": [],
    "enable_iqr_rate_filter": False,
    "iqr_multiplier": 1.5,
    "iqr_min_samples": 20,
}

DEFAULT_GOLD_QC_CFG: Dict[str, Any] = {
    "allowed_statuses": ["CLEAN", "SAFE"],
    "max_clipping_rate": 0.0,
    "min_duration_sec": 2.0,
    "max_duration_sec": 10.0,
    "min_avg_logprob": -0.60,
    "max_no_speech_prob": 0.40,
    "max_compression_ratio": 2.0,
    "min_effective_cps": 2.0,
    "max_effective_cps": 15.0,
    "reference_status": "CLEAN",
    "reference_min_duration_sec": 3.5,
    "reference_max_duration_sec": 8.0,
}

DEFAULT_SILVER_QC_CFG: Dict[str, Any] = {
    "disallowed_statuses": ["TOO_SHORT"],
    "max_clipping_rate_exclusive": 0.001,
    "min_duration_sec": 1.2,
    "max_duration_sec": 12.0,
    "min_avg_logprob": -1.00,
    "max_no_speech_prob": 0.60,
    "max_compression_ratio": 2.4,
    "min_effective_cps": 1.2,
    "max_effective_cps": 18.0,
}

_AUTO_LANGUAGE_TOKENS = frozenset({"auto", "unknown", "und"})


def _resolve_qc_language(
    language: Optional[str],
    asr_diag: Optional[Dict[str, Any]],
    cfg: Optional[Dict[str, Any]],
) -> str:
    """Resolve effective QC language: explicit arg -> asr_diag -> cfg['asr']['language'] -> 'ja'."""
    diag = asr_diag if isinstance(asr_diag, dict) else {}
    cfg_dict = cfg if isinstance(cfg, dict) else {}
    asr_cfg = cfg_dict.get("asr") if isinstance(cfg_dict.get("asr"), dict) else {}

    for candidate in (
        language,
        diag.get("language"),
        diag.get("detected_language"),
        asr_cfg.get("language"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            cleaned = candidate.strip().lower()
            if cleaned in _AUTO_LANGUAGE_TOKENS:
                continue
            return normalize_language_code(candidate)

    for candidate in (language, asr_cfg.get("language")):
        if isinstance(candidate, str) and candidate.strip().lower() in _AUTO_LANGUAGE_TOKENS:
            return "generic"

    return "ja"


def _resolve_expected_language(
    language: Optional[str],
    asr_diag: Dict[str, Any],
    cfg: Optional[Dict[str, Any]],
) -> Optional[str]:
    """Resolve concrete expected language for mismatch checking, or None if auto/unset."""
    cfg_dict = cfg if isinstance(cfg, dict) else {}
    asr_cfg = cfg_dict.get("asr") if isinstance(cfg_dict.get("asr"), dict) else {}

    if isinstance(language, str) and language.strip():
        norm = normalize_language_code(language)
        return None if norm == "generic" else norm

    cfg_lang = asr_cfg.get("language")
    if isinstance(cfg_lang, str) and cfg_lang.strip():
        norm = normalize_language_code(cfg_lang)
        return None if norm == "generic" else norm

    diag_lang = asr_diag.get("language")
    if isinstance(diag_lang, str) and diag_lang.strip():
        norm = normalize_language_code(diag_lang)
        return None if norm == "generic" else norm

    return None


def _extract_section_cfg(
    cfg: Optional[Dict[str, Any]],
    section: str,
    defaults: Dict[str, Any],
    language_defaults: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Merge base defaults, language profile rate defaults, and non-None config overrides."""
    resolved = dict(defaults)
    if language_defaults:
        resolved.update(language_defaults)
        if "max_effective_unit_rate" in language_defaults and "max_effective_mora_rate" in resolved:
            resolved["max_effective_mora_rate"] = language_defaults["max_effective_unit_rate"]

    if not isinstance(cfg, dict):
        return resolved

    candidate: Any = cfg
    has_wrapper = False
    if isinstance(candidate.get("enrichment"), dict):
        candidate = candidate["enrichment"]
        has_wrapper = True
    if isinstance(candidate.get("qc_gates"), dict):
        candidate = candidate["qc_gates"]
        has_wrapper = True

    if not has_wrapper:
        # Allow flat QC keys alongside a top-level Whisper "asr" config block.
        for key, value in cfg.items():
            if key in defaults and value is not None and not isinstance(value, dict):
                resolved[key] = value

    if isinstance(candidate.get(section), dict):
        candidate = candidate[section]
    elif any(k in candidate for k in ("asr", "gold", "silver")):
        # Caller passed a container without this specific section key.
        return resolved

    if isinstance(candidate, dict):
        for key, value in candidate.items():
            if value is not None:
                resolved[key] = value
        if (
            section == "asr"
            and candidate.get("max_effective_unit_rate") is None
            and candidate.get("max_effective_mora_rate") is not None
        ):
            # Honor legacy max_effective_mora_rate override when max_effective_unit_rate is unset.
            resolved["max_effective_unit_rate"] = candidate["max_effective_mora_rate"]
    return resolved


def evaluate_asr_gates(
    asr_diag: Dict[str, Any],
    duration_sec: float,
    cfg: Optional[Dict[str, Any]] = None,
    language: Optional[str] = None,
) -> List[str]:
    """Evaluate anti-hallucination ASR gates and return triggered flag codes."""
    diag = asr_diag if isinstance(asr_diag, dict) else {}
    resolved_lang = _resolve_qc_language(language, diag, cfg)
    profile = get_language_profile(resolved_lang)
    gate_cfg = _extract_section_cfg(
        cfg,
        "asr",
        DEFAULT_ASR_GATE_CFG,
        language_defaults=profile.asr_rate_defaults,
    )

    raw_text = str(diag.get("raw_text") or "")
    canonical_text = str(diag.get("canonical_text") or "")
    if not raw_text and canonical_text:
        raw_text = canonical_text

    clean_char_count = diag.get("clean_char_count")
    if clean_char_count is None:
        clean_char_count = count_phonetic_units(canonical_text, language=resolved_lang)[0]
    else:
        clean_char_count = int(clean_char_count)

    avg_logprob = _safe_float(diag.get("avg_logprob"), -99.0)
    no_speech_prob = _safe_float(diag.get("no_speech_prob"), 1.0)
    compression_ratio = _safe_float(diag.get("compression_ratio"), 0.0)
    mean_word_prob = _safe_float(diag.get("mean_word_prob"), 0.0)
    effective_cps = _safe_float(diag.get("effective_cps"), 0.0)
    if diag.get("effective_unit_rate") is not None:
        effective_unit_rate = _safe_float(diag.get("effective_unit_rate"), 0.0)
    else:
        effective_unit_rate = _safe_float(diag.get("effective_mora_rate"), 0.0)
    dur_val = _safe_float(duration_sec, 0.0)

    flags: List[str] = []

    # Gate 1: Confidence, Compression & Optional Language-ID
    if clean_char_count == 0:
        flags.append("ASR_EMPTY_TEXT")
    if compression_ratio > float(gate_cfg["max_compression_ratio"]):
        flags.append("ASR_HIGH_COMPRESSION")
    if avg_logprob < float(gate_cfg["min_avg_logprob"]):
        flags.append("ASR_LOW_LOGPROB")
    if (
        no_speech_prob > float(gate_cfg["max_no_speech_prob"])
        and avg_logprob < float(gate_cfg["no_speech_min_avg_logprob"])
    ):
        flags.append("ASR_HIGH_NOSPEECH")
    if mean_word_prob < float(gate_cfg["min_mean_word_prob"]):
        flags.append("ASR_LOW_WORD_PROB")

    min_lang_prob_cfg = gate_cfg.get("min_language_probability")
    if min_lang_prob_cfg is not None and diag.get("language_probability") is not None:
        min_lang_prob = _safe_float(min_lang_prob_cfg, -1.0)
        lang_prob = _safe_float(diag.get("language_probability"), -1.0)
        if min_lang_prob >= 0.0 and lang_prob < min_lang_prob:
            flags.append("ASR_LOW_LANG_PROB")

    if bool(gate_cfg.get("enforce_expected_language", False)):
        expected_lang = _resolve_expected_language(language, diag, cfg)
        raw_detected = diag.get("detected_language")
        detected_lang = (
            normalize_language_code(raw_detected)
            if isinstance(raw_detected, str) and raw_detected.strip()
            else None
        )
        if (
            expected_lang
            and detected_lang
            and detected_lang != "generic"
            and detected_lang != expected_lang
        ):
            flags.append("ASR_LANG_MISMATCH")

    # Gate 2: Bag-of-Hallucinations
    explicit_blacklist = gate_cfg.get("boh_blacklist")
    extra_boh = gate_cfg.get("extra_boh_substrings")
    if (
        detect_boh_hallucination(
            raw_text,
            blacklist=explicit_blacklist,
            language=resolved_lang,
            extra_blacklist=extra_boh,
        )
        is not None
    ):
        flags.append("ASR_BOH_BLACKLIST")

    # Gate 3: Repetition Entropy
    max_repeats = int(gate_cfg.get("max_consecutive_repeats", 4))
    if detect_repetition_anomaly(
        canonical_text,
        max_consecutive_repeats=max_repeats,
        language=resolved_lang,
    ):
        flags.append("ASR_NGRAM_REPETITION")

    # Gate 4: Speaking Rate
    if (
        dur_val > float(gate_cfg["under_rate_min_duration_sec"])
        and effective_cps < float(gate_cfg["min_effective_cps"])
    ):
        flags.append("ASR_UNDER_RATE")
    if (
        effective_cps > float(gate_cfg["max_effective_cps"])
        or effective_unit_rate > float(gate_cfg["max_effective_unit_rate"])
    ):
        flags.append("ASR_OVER_RATE")

    return flags


def _linear_quantile(sorted_vals: List[float], q: float) -> float:
    """Compute a linear-interpolated quantile on a non-empty sorted float list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def evaluate_corpus_rate_outliers(
    records: List[Dict[str, Any]],
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, float]]:
    """Optionally flag per-speaker speaking-rate IQR outliers with ASR_IQR_RATE_OUTLIER."""
    gate_cfg = _extract_section_cfg(cfg, "asr", DEFAULT_ASR_GATE_CFG)
    if not bool(gate_cfg.get("enable_iqr_rate_filter", False)):
        return {}

    iqr_multiplier = max(0.0, _safe_float(gate_cfg.get("iqr_multiplier"), 1.5))
    iqr_min_samples = max(1, int(_safe_float(gate_cfg.get("iqr_min_samples"), 20)))

    by_speaker: Dict[str, List[Tuple[Dict[str, Any], float]]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        asr_diag = rec.get("asr_diagnostics")
        if not isinstance(asr_diag, dict):
            continue

        clean_count = asr_diag.get("clean_char_count")
        if clean_count is not None and _safe_float(clean_count, 0.0) <= 0.0:
            continue
        if "canonical_text" in asr_diag and not str(asr_diag.get("canonical_text") or "").strip():
            continue

        raw_rate = asr_diag.get("effective_unit_rate")
        if raw_rate is None:
            raw_rate = asr_diag.get("effective_mora_rate")
        rate = _safe_float(raw_rate, -1.0)
        if rate <= 0.0:
            continue

        speaker = str(rec.get("speaker") or "default")
        by_speaker.setdefault(speaker, []).append((asr_diag, rate))

    bounds: Dict[str, Dict[str, float]] = {}
    for speaker, entries in by_speaker.items():
        if len(entries) < iqr_min_samples:
            continue

        sorted_rates = sorted(rate for _, rate in entries)
        q1 = _linear_quantile(sorted_rates, 0.25)
        q3 = _linear_quantile(sorted_rates, 0.75)
        iqr = max(q3 - q1, 1e-6)
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr

        bounds[speaker] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower": round(lower, 4),
            "upper": round(upper, 4),
            "count": float(len(entries)),
        }

        for asr_diag, rate in entries:
            if rate < lower or rate > upper:
                flags = asr_diag.get("hallucination_flags")
                if not isinstance(flags, list):
                    flags = [] if flags is None else list(flags)
                    asr_diag["hallucination_flags"] = flags
                if "ASR_IQR_RATE_OUTLIER" not in flags:
                    flags.append("ASR_IQR_RATE_OUTLIER")

    return bounds


def evaluate_slice_qc(
    record: Dict[str, Any],
    cfg: Optional[Dict[str, Any]] = None,
    language: Optional[str] = None,
    default_label: str = "Neutral/Dialogue",
) -> Dict[str, Any]:
    """Classify a slice into GOLD, SILVER, or REJECT with training/reference flags."""
    asr_diag = record.get("asr_diagnostics")
    diag = asr_diag if isinstance(asr_diag, dict) else {}
    resolved_lang = _resolve_qc_language(language, diag, cfg)
    profile = get_language_profile(resolved_lang)

    asr_gate_cfg = _extract_section_cfg(
        cfg,
        "asr",
        DEFAULT_ASR_GATE_CFG,
        language_defaults=profile.asr_rate_defaults,
    )
    gold_cfg = _extract_section_cfg(
        cfg,
        "gold",
        DEFAULT_GOLD_QC_CFG,
        language_defaults=profile.gold_rate_defaults,
    )
    silver_cfg = _extract_section_cfg(
        cfg,
        "silver",
        DEFAULT_SILVER_QC_CFG,
        language_defaults=profile.silver_rate_defaults,
    )

    status = str(record.get("status") or "")
    duration_sec = _safe_float(record.get("duration_sec"), 0.0)
    clipping_rate = _safe_float(record.get("clipping_rate"), 0.0)

    canonical_text = str(diag.get("canonical_text") or "")
    hallucination_flags = list(diag.get("hallucination_flags") or [])
    avg_logprob = _safe_float(diag.get("avg_logprob"), -99.0)
    no_speech_prob = _safe_float(diag.get("no_speech_prob"), 1.0)
    compression_ratio = _safe_float(diag.get("compression_ratio"), 0.0)
    effective_cps = _safe_float(diag.get("effective_cps"), 0.0)

    reject_reasons: List[str] = []
    for flag in hallucination_flags:
        if flag not in reject_reasons:
            reject_reasons.append(str(flag))

    if canonical_text == "":
        reject_reasons.append("empty_canonical_text")
    if status in set(silver_cfg["disallowed_statuses"]):
        reject_reasons.append(f"status_disallowed:{status}")
    if clipping_rate >= float(silver_cfg["max_clipping_rate_exclusive"]):
        reject_reasons.append("clipping_rate_exceeded")
    if not (float(silver_cfg["min_duration_sec"]) <= duration_sec <= float(silver_cfg["max_duration_sec"])):
        reject_reasons.append("duration_outside_silver_range")
    if avg_logprob < float(silver_cfg["min_avg_logprob"]):
        reject_reasons.append("avg_logprob_below_silver")
    if (
        no_speech_prob > float(silver_cfg["max_no_speech_prob"])
        and avg_logprob < float(asr_gate_cfg["no_speech_min_avg_logprob"])
    ):
        reject_reasons.append("no_speech_prob_above_silver")
    if compression_ratio > float(silver_cfg["max_compression_ratio"]):
        reject_reasons.append("compression_ratio_above_silver")
    if not (float(silver_cfg["min_effective_cps"]) <= effective_cps <= float(silver_cfg["max_effective_cps"])):
        reject_reasons.append("effective_cps_outside_silver_range")

    if reject_reasons:
        deduped_reasons = list(dict.fromkeys(reject_reasons))
        return {
            "tier": "REJECT",
            "reasons": deduped_reasons,
            "usable_for_training": False,
            "usable_for_reference": False,
        }

    silver_reasons: List[str] = []
    if status not in set(gold_cfg["allowed_statuses"]):
        silver_reasons.append(f"status_not_gold:{status}")
    if clipping_rate > float(gold_cfg["max_clipping_rate"]):
        silver_reasons.append("clipping_rate_nonzero")
    if not (float(gold_cfg["min_duration_sec"]) <= duration_sec <= float(gold_cfg["max_duration_sec"])):
        silver_reasons.append("duration_outside_gold_range")
    if avg_logprob < float(gold_cfg["min_avg_logprob"]):
        silver_reasons.append("avg_logprob_below_gold")
    if no_speech_prob > float(gold_cfg["max_no_speech_prob"]):
        silver_reasons.append("no_speech_prob_above_gold")
    if compression_ratio > float(gold_cfg["max_compression_ratio"]):
        silver_reasons.append("compression_ratio_above_gold")
    if not (float(gold_cfg["min_effective_cps"]) <= effective_cps <= float(gold_cfg["max_effective_cps"])):
        silver_reasons.append("effective_cps_outside_gold_range")

    if silver_reasons:
        return {
            "tier": "SILVER",
            "reasons": silver_reasons,
            "usable_for_training": True,
            "usable_for_reference": False,
        }

    effective_category, _, _ = resolve_effective_emotion(record, default_label=default_label)
    usable_for_reference = (
        status == str(gold_cfg["reference_status"])
        and float(gold_cfg["reference_min_duration_sec"])
        <= duration_sec
        <= float(gold_cfg["reference_max_duration_sec"])
        and effective_category != "Uncertain"
    )
    return {
        "tier": "GOLD",
        "reasons": [],
        "usable_for_training": True,
        "usable_for_reference": usable_for_reference,
    }
