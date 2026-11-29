"""
Orthogonal Vocal Expression & Semantic Category Classifier.
Decomposes utterance expression into three orthogonal axes:
1. delivery_mode (acoustic vocal delivery: normal / whisper_breathy / loud_strained)
2. text_cue (lexical keyword & punctuation cues from script)
3. auto_tags (soft multi-class distribution, valence/arousal, confidence & abstention)
"""

import math
import re
from typing import Any, Dict, List, Optional, Tuple

TAGGER_VERSION: str = "2.0.0"

DEFAULT_CLASSIFIER_CFG: Dict[str, Any] = {
    "whisper_rms_db": -32.0,
    "loud_rms_db": -14.0,
    "loud_centroid_hz": 1800.0,
    "lexical_weight": 0.60,
    "prosody_weight": 0.40,
    "secondary_threshold": 0.22,
    "tie_min_raw_score": 0.25,
    "tie_margin": 0.08,
    "arousal_f0_iqr_st_scale": 8.0,
    "arousal_rate_min": 2.0,
    "arousal_rate_span": 10.0,
    "abstain_on_pitch_energy_contradiction": True,
}

_STRICTLY_POSITIVE_CFG_KEYS = frozenset({
    "arousal_f0_iqr_st_scale",
    "arousal_rate_span",
    "loud_centroid_hz",
})
_NON_NEGATIVE_CFG_KEYS = frozenset({
    "lexical_weight",
    "prosody_weight",
    "secondary_threshold",
    "tie_min_raw_score",
    "tie_margin",
    "arousal_rate_min",
})

_PUNCTUATION_CUES: Tuple[str, ...] = ("！", "？", "…", "!", "?")

_BIN_FAMILY_MAP: Dict[str, str] = {
    "very_low": "low",
    "extremely_low": "low",
    "quite_low": "low",
    "slightly_low": "low",
    "low": "low",
    "slow": "slow",
    "normal": "normal",
    "moderate": "normal",
    "slightly_high": "high",
    "quite_high": "high",
    "high": "high",
    "very_high": "high",
    "extremely_high": "high",
    "fast": "fast",
    "unvoiced": "unvoiced",
}
_HIGH_INTENSITY_BINS = frozenset({"high", "very_high", "quite_high", "extremely_high"})
_LOW_INTENSITY_BINS = frozenset({"low", "very_low", "quite_low", "extremely_low"})

_HINT_ALIAS_GROUPS: Tuple[Tuple[Tuple[str, ...], Dict[str, Any]], ...] = (
    (
        ("high_emotion",),
        {
            "pitch": ["high"],
            "speed": ["fast", "normal"],
            "energy": ["high"],
            "valence": -0.35,
            "punctuation": ["！", "!"],
        },
    ),
    (
        ("angry", "agitated", "furious", "rage"),
        {
            "pitch": ["high"],
            "speed": ["fast", "normal"],
            "energy": ["high"],
            "valence": -0.55,
            "punctuation": ["！", "!"],
        },
    ),
    (
        ("defensive", "flustered"),
        {
            "pitch": ["high"],
            "speed": ["fast", "normal"],
            "energy": ["high", "normal"],
            "valence": -0.20,
            "punctuation": ["？", "?"],
        },
    ),
    (
        ("excited",),
        {
            "pitch": ["high"],
            "speed": ["fast", "normal"],
            "energy": ["high", "normal"],
            "valence": 0.60,
            "punctuation": ["！", "!"],
        },
    ),
    (
        ("joy", "happy", "cheerful"),
        {
            "pitch": ["high", "normal"],
            "speed": ["normal", "fast"],
            "energy": ["normal", "high"],
            "valence": 0.65,
            "punctuation": [],
        },
    ),
    (
        ("sad", "melancholy", "sorrow"),
        {
            "pitch": ["low", "normal"],
            "speed": ["slow"],
            "energy": ["low"],
            "valence": -0.55,
            "punctuation": ["…"],
        },
    ),
    (
        ("gentle", "calm", "soft", "warm"),
        {
            "pitch": ["low", "normal", "unvoiced"],
            "speed": ["slow", "normal"],
            "energy": ["low", "normal"],
            "valence": 0.45,
            "punctuation": ["…"],
        },
    ),
    (
        ("fear", "anxious", "nervous"),
        {
            "pitch": ["high", "normal"],
            "speed": ["fast", "normal"],
            "energy": ["normal", "low"],
            "valence": -0.45,
            "punctuation": ["？", "?", "…"],
        },
    ),
    (
        ("intellectual", "analytical", "serious"),
        {
            "pitch": ["normal", "low"],
            "speed": ["normal"],
            "energy": ["normal", "low"],
            "valence": 0.05,
            "punctuation": [],
        },
    ),
    (
        ("playful", "teasing"),
        {
            "pitch": ["high", "normal"],
            "speed": ["normal", "fast"],
            "energy": ["normal"],
            "valence": 0.50,
            "punctuation": ["？", "?"],
        },
    ),
    (
        ("sarcastic",),
        {
            "pitch": ["normal", "low"],
            "speed": ["slow", "normal"],
            "energy": ["normal"],
            "valence": -0.15,
            "punctuation": ["…", "？", "?"],
        },
    ),
)

_DEFAULT_ACOUSTIC_HINTS: Tuple[Tuple[str, Dict[str, Any]], ...] = tuple(
    (stem, hints)
    for stems, hints in _HINT_ALIAS_GROUPS
    for stem in stems
)


def _finite_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _is_pure_punctuation(token: str) -> bool:
    return bool(token) and all(ch in _PUNCTUATION_CUES or ch in ".,、。・〜~" for ch in token)


def _normalize_bin_key(bin_label: Any) -> Optional[str]:
    if not isinstance(bin_label, str):
        return None
    key = bin_label.strip().lower()
    return key or None


def _normalize_bin_family(bin_label: Any) -> Optional[str]:
    """Map 3/5/7-bin prosody labels to their canonical family ('low', 'normal', 'high', etc.)."""
    key = _normalize_bin_key(bin_label)
    if key is None:
        return None
    return _BIN_FAMILY_MAP.get(key, key)


def _resolve_classifier_cfg(classifier_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge classifier overrides onto DEFAULT_CLASSIFIER_CFG with safe numeric guards."""
    resolved = dict(DEFAULT_CLASSIFIER_CFG)
    if not isinstance(classifier_cfg, dict):
        return resolved

    for key, default_val in DEFAULT_CLASSIFIER_CFG.items():
        if key not in classifier_cfg or classifier_cfg[key] is None:
            continue
        if isinstance(default_val, bool):
            resolved[key] = bool(classifier_cfg[key])
            continue
        parsed = _finite_float(classifier_cfg[key])
        if parsed is None:
            continue
        if key in _STRICTLY_POSITIVE_CFG_KEYS and parsed <= 0.0:
            continue
        if key in _NON_NEGATIVE_CFG_KEYS and parsed < 0.0:
            continue
        resolved[key] = parsed
    return resolved


def _copy_hints(hints: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (list(v) if isinstance(v, list) else v) for k, v in hints.items()}


def _resolve_acoustic_hints(cat_key: str, cat_cfg: Dict[str, Any]) -> Dict[str, Any]:
    key_lower = cat_key.lower()
    default_hints: Dict[str, Any] = {}
    for substr, hints in _DEFAULT_ACOUSTIC_HINTS:
        if substr in key_lower:
            default_hints = _copy_hints(hints)
            break
    explicit = cat_cfg.get("acoustic_hints")
    if isinstance(explicit, dict):
        merged = dict(default_hints)
        merged.update(explicit)
        return merged
    return default_hints


class CategoryClassifier:
    """
    Classifies utterances along orthogonal acoustic delivery, lexical cues,
    and soft-scored emotional expression with abstention on ambiguous inputs.
    """

    def __init__(
        self,
        rules: Dict[str, Any],
        classifier_cfg: Optional[Dict[str, Any]] = None,
    ):
        self.rules = rules or {}
        self._cfg = _resolve_classifier_cfg(classifier_cfg)
        self.default_label = str(self.rules.get("default_label", "Neutral"))
        self._categories: List[Tuple[str, str, Dict[str, Any], Dict[str, Any]]] = []
        self._label_to_cfg: Dict[str, Dict[str, Any]] = {}

        for cat_key, cat_cfg in self.rules.items():
            if not isinstance(cat_cfg, dict):
                continue
            label = str(cat_cfg.get("label", cat_key.capitalize()))
            hints = _resolve_acoustic_hints(cat_key, cat_cfg)
            self._categories.append((cat_key, label, cat_cfg, hints))
            self._label_to_cfg[label] = cat_cfg

    def _determine_delivery_mode(
        self,
        raw_rms_db: Optional[float],
        prosody: Optional[Dict[str, Any]],
    ) -> str:
        whisper_rms_db = float(self._cfg["whisper_rms_db"])
        loud_rms_db = float(self._cfg["loud_rms_db"])
        loud_centroid_hz = float(self._cfg["loud_centroid_hz"])

        # Never infer whisper from raw_rms_db alone when prosody is absent.
        if isinstance(prosody, dict):
            vf = _finite_float(prosody.get("voiced_fraction"))
            flatness = _finite_float(prosody.get("spectral_flatness"))
            centroid = _finite_float(prosody.get("spectral_centroid_hz"))
            bins = prosody.get("bins") if isinstance(prosody.get("bins"), dict) else {}
            energy_key = _normalize_bin_key(bins.get("energy"))

            is_quiet_unvoiced = (
                raw_rms_db is not None
                and raw_rms_db < whisper_rms_db
                and (
                    (vf is not None and vf < 0.35)
                    or (flatness is not None and flatness > 0.12)
                )
            )
            is_breathy_unvoiced = (
                vf is not None
                and 0.0 < vf < 0.22
                and flatness is not None
                and flatness > 0.15
            )
            if is_quiet_unvoiced or is_breathy_unvoiced:
                return "whisper_breathy"

            if (raw_rms_db is not None and raw_rms_db > loud_rms_db) or (
                energy_key in _HIGH_INTENSITY_BINS
                and centroid is not None
                and centroid > loud_centroid_hz
            ):
                return "loud_strained"
        elif raw_rms_db is not None and raw_rms_db > loud_rms_db:
            return "loud_strained"

        return "normal"

    @staticmethod
    def _extract_punctuation_cues(text: str) -> List[str]:
        return [cue for cue in _PUNCTUATION_CUES if cue in text]

    @staticmethod
    def _score_prosody(
        hints: Dict[str, Any], bins: Dict[str, Any]
    ) -> float:
        if not bins or not hints:
            return 0.0
        axes_checked = 0
        axis_score = 0.0
        for axis in ("pitch", "speed", "energy"):
            allowed = hints.get(axis)
            observed = bins.get(axis)
            if not isinstance(allowed, list) or not allowed or observed is None:
                continue
            axes_checked += 1
            raw_key = _normalize_bin_key(observed)
            family = _normalize_bin_family(observed)
            allowed_norm = {
                norm for norm in (_normalize_bin_key(item) for item in allowed) if norm is not None
            }
            candidates = {k for k in (raw_key, family) if k is not None}
            if axis == "speed":
                if "low" in candidates or "slow" in candidates:
                    candidates.update(("low", "slow"))
                if "high" in candidates or "fast" in candidates:
                    candidates.update(("high", "fast"))
            if candidates & allowed_norm:
                # Normal bins represent baseline delivery and get half-weight so
                # neutral speech is not pulled into non-neutral categories.
                axis_score += 0.5 if family == "normal" else 1.0
        if axes_checked == 0:
            return 0.0
        return _clip(axis_score / float(axes_checked), 0.0, 1.0)

    def _estimate_arousal(
        self,
        raw_rms_db: Optional[float],
        stats: Dict[str, Any],
        prosody: Optional[Dict[str, Any]],
    ) -> float:
        weighted_sum = 0.0
        weight_total = 0.0

        if raw_rms_db is not None:
            rms_norm = _clip((raw_rms_db - (-40.0)) / 30.0, 0.0, 1.0)
            weighted_sum += 0.45 * rms_norm
            weight_total += 0.45

        if isinstance(prosody, dict):
            f0_iqr_st = _finite_float(prosody.get("f0_iqr_st"))
            if f0_iqr_st is not None:
                st_scale = float(self._cfg["arousal_f0_iqr_st_scale"])
                iqr_norm = _clip(f0_iqr_st / st_scale, 0.0, 1.0)
                weighted_sum += 0.35 * iqr_norm
                weight_total += 0.35
            else:
                f0_iqr = _finite_float(prosody.get("f0_iqr_hz"))
                if f0_iqr is not None:
                    iqr_norm = _clip(f0_iqr / 80.0, 0.0, 1.0)
                    weighted_sum += 0.35 * iqr_norm
                    weight_total += 0.35

        asr_diag = stats.get("asr_diagnostics") if isinstance(stats.get("asr_diagnostics"), dict) else None
        sources = tuple(src for src in (prosody, stats, asr_diag) if isinstance(src, dict))
        speech_rate = None
        for key in (
            "effective_unit_rate",
            "effective_mora_rate",
            "effective_cps",
            "chars_per_sec",
        ):
            for source in sources:
                speech_rate = _finite_float(source.get(key))
                if speech_rate is not None:
                    break
            if speech_rate is not None:
                break

        if speech_rate is not None:
            rate_min = float(self._cfg["arousal_rate_min"])
            rate_span = float(self._cfg["arousal_rate_span"])
            rate_norm = _clip((speech_rate - rate_min) / rate_span, 0.0, 1.0)
            weighted_sum += 0.20 * rate_norm
            weight_total += 0.20

        if weight_total <= 0.0:
            return 0.5
        return round(_clip(weighted_sum / weight_total, 0.0, 1.0), 4)

    def _estimate_valence(
        self,
        scores: Dict[str, float],
        prosody: Optional[Dict[str, Any]],
    ) -> float:
        valence = 0.0
        for _, label, _, hints in self._categories:
            cat_valence = _finite_float(hints.get("valence"))
            if cat_valence is not None:
                valence += scores.get(label, 0.0) * cat_valence

        if isinstance(prosody, dict):
            slope_st = _finite_float(prosody.get("f0_slope_st_per_sec"))
            if slope_st is not None:
                valence += 0.10 * _clip(slope_st / 12.0, -1.0, 1.0)
            else:
                slope_hz = _finite_float(prosody.get("f0_slope_hz_per_sec"))
                if slope_hz is not None:
                    valence += 0.10 * _clip(slope_hz / 60.0, -1.0, 1.0)

        return round(_clip(valence, -1.0, 1.0), 4)

    def classify_rich(
        self,
        text: str,
        stats: Optional[Dict[str, Any]] = None,
        prosody: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Classify an utterance into delivery_mode, text_cue, and auto_tags."""
        safe_stats = stats if isinstance(stats, dict) else {}
        safe_text = text or ""
        raw_rms_db = _finite_float(safe_stats.get("raw_rms_db"))
        if raw_rms_db is None:
            raw_rms_db = _finite_float(safe_stats.get("rms_db"))

        delivery_mode = self._determine_delivery_mode(raw_rms_db, prosody)
        punctuation_cues = self._extract_punctuation_cues(safe_text)
        bins = (
            prosody.get("bins")
            if isinstance(prosody, dict) and isinstance(prosody.get("bins"), dict)
            else {}
        )

        lex_weight = float(self._cfg["lexical_weight"])
        pros_weight = float(self._cfg["prosody_weight"])
        secondary_threshold = float(self._cfg["secondary_threshold"])
        tie_min_raw_score = float(self._cfg["tie_min_raw_score"])
        tie_margin = float(self._cfg["tie_margin"])
        abstain_on_contradiction = bool(self._cfg["abstain_on_pitch_energy_contradiction"])

        # Axis 2: Lexical & punctuation cue matching
        best_lex_label: Optional[str] = None
        best_lex_hits: List[str] = []
        best_lex_rank: Tuple[int, float] = (0, 0.0)

        raw_scores: Dict[str, float] = {}
        lex_scores: Dict[str, float] = {}
        has_any_lexical_match = False

        for _, label, cat_cfg, hints in self._categories:
            keywords = cat_cfg.get("keywords", [])
            matched_kws: List[str] = []
            punct_kw_hit = False

            for kw in keywords:
                if not isinstance(kw, str) or not kw:
                    continue
                if re.search(re.escape(kw), safe_text, re.IGNORECASE):
                    if _is_pure_punctuation(kw):
                        punct_kw_hit = True
                    else:
                        matched_kws.append(kw)

            explicit_punct = cat_cfg.get(
                "punctuation_cues", hints.get("punctuation", [])
            )
            punct_match = 1 if (
                punct_kw_hit
                or any(p in punctuation_cues for p in explicit_punct)
            ) else 0

            if matched_kws or punct_match:
                has_any_lexical_match = True

            s_lex = min(1.0, 0.75 * len(matched_kws) + 0.25 * punct_match)
            if matched_kws and (len(matched_kws), s_lex) > best_lex_rank:
                best_lex_rank = (len(matched_kws), s_lex)
                best_lex_label = label
                best_lex_hits = matched_kws

            s_pros = self._score_prosody(hints, bins)
            lex_scores[label] = s_lex
            raw_scores[label] = lex_weight * s_lex + pros_weight * s_pros

        text_cue = {
            "matched_category": best_lex_label,
            "matched_keywords": best_lex_hits,
            "punctuation_cues": punctuation_cues,
        }

        # Handle empty emotion_rules safely
        if not self._categories:
            return {
                "delivery_mode": delivery_mode,
                "text_cue": text_cue,
                "auto_tags": {
                    "primary": self.default_label,
                    "secondary": [],
                    "scores": {self.default_label: 1.0},
                    "valence_est": self._estimate_valence(
                        {self.default_label: 1.0}, prosody
                    ),
                    "arousal_est": self._estimate_arousal(
                        raw_rms_db, safe_stats, prosody
                    ),
                    "confidence": 1.0,
                    "status": "suggestion_only",
                },
            }

        # Baseline score for default_label (Neutral/Dialogue)
        if not bins:
            is_normal_prosody = True
            normal_ratio = 1.0
        else:
            axis_vals = [bins.get(a) for a in ("pitch", "speed", "energy") if bins.get(a) is not None]
            normal_ratio = (
                sum(1 for v in axis_vals if _normalize_bin_family(v) == "normal")
                / float(len(axis_vals))
                if axis_vals
                else 1.0
            )
            is_normal_prosody = bool(axis_vals) and all(
                _normalize_bin_family(v) == "normal" for v in axis_vals
            )

        if not has_any_lexical_match and is_normal_prosody:
            neutral_raw = 0.35
        else:
            neutral_raw = 0.10 * normal_ratio

        all_raw: Dict[str, float] = dict(raw_scores)
        if self.default_label not in all_raw:
            all_raw[self.default_label] = neutral_raw
        else:
            all_raw[self.default_label] = max(all_raw[self.default_label], neutral_raw)

        total_raw = sum(all_raw.values())
        if total_raw <= 1e-12:
            all_raw[self.default_label] = 1.0
            total_raw = 1.0

        scores = {k: round(v / total_raw, 4) for k, v in all_raw.items()}
        # Keep sum(scores) normalized to 1.0 after rounding
        rounding_diff = round(1.0 - sum(scores.values()), 4)
        if rounding_diff != 0.0:
            max_key = max(scores, key=lambda k: scores[k])
            scores[max_key] = round(max(0.0, scores[max_key] + rounding_diff), 4)

        sorted_all = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        p_1 = sorted_all[0][1]
        p_2 = sorted_all[1][1] if len(sorted_all) > 1 else 0.0
        confidence = round(_clip(p_1 + 0.5 * (p_1 - p_2), 0.0, 1.0), 4)

        # Abstention checks on non-neutral categories
        non_neutral_items = [
            (k, raw_scores[k], scores[k])
            for k in raw_scores
            if k != self.default_label
        ]
        non_neutral_items.sort(key=lambda item: item[1], reverse=True)

        all_non_neutral_lex_zero = all(
            v == 0.0 for k, v in lex_scores.items() if k != self.default_label
        )
        pitch_key = _normalize_bin_key(bins.get("pitch"))
        energy_key = _normalize_bin_key(bins.get("energy"))
        strong_contradiction = (
            pitch_key in _HIGH_INTENSITY_BINS and energy_key in _LOW_INTENSITY_BINS
        )
        # Unlexicalized high-pitch + low-energy prosody is ambiguous across all
        # speed bins (including slow), so abstain instead of guessing from prosody alone.
        abstain_contradiction = (
            abstain_on_contradiction and strong_contradiction and all_non_neutral_lex_zero
        )

        abstain_tie = False
        if len(non_neutral_items) >= 2:
            _, s_top1, p_top1 = non_neutral_items[0]
            _, s_top2, p_top2 = non_neutral_items[1]
            if (
                s_top1 > tie_min_raw_score
                and s_top2 > tie_min_raw_score
                and abs(p_top1 - p_top2) < tie_margin
            ):
                abstain_tie = True

        if abstain_contradiction or abstain_tie:
            status = "abstained_uncertain"
            primary = "Uncertain"
        else:
            status = "suggestion_only"
            primary = sorted_all[0][0]

        secondary = [k for k, prob in sorted_all if k != primary and prob >= secondary_threshold]
        arousal_est = self._estimate_arousal(raw_rms_db, safe_stats, prosody)
        valence_est = self._estimate_valence(scores, prosody)

        return {
            "delivery_mode": delivery_mode,
            "text_cue": text_cue,
            "auto_tags": {
                "primary": primary,
                "secondary": secondary,
                "scores": scores,
                "valence_est": valence_est,
                "arousal_est": arousal_est,
                "confidence": confidence,
                "status": status,
            },
        }

    def classify(self, text: str, stats: Dict[str, float]) -> str:
        """Backward-compatible single-label classifier."""
        if not text:
            return "Unknown"

        safe_stats = stats if isinstance(stats, dict) else {}
        prosody = safe_stats.get("prosody")
        rich = self.classify_rich(
            text,
            safe_stats,
            prosody=prosody if isinstance(prosody, dict) else None,
        )
        primary = rich["auto_tags"]["primary"]
        if primary == "Uncertain":
            return self.default_label

        matched_category = rich["text_cue"]["matched_category"]
        if matched_category is not None and matched_category == primary:
            cat_cfg = self._label_to_cfg.get(matched_category, {})
            whisper_thresh = _finite_float(cat_cfg.get("whisper_threshold_db"))
            rms_db = _finite_float(safe_stats.get("raw_rms_db"))
            if rms_db is None:
                rms_db = _finite_float(safe_stats.get("rms_db"))
            if (
                whisper_thresh is not None
                and rms_db is not None
                and rms_db < whisper_thresh
            ):
                return str(
                    cat_cfg.get("whisper_label", f"{matched_category}/Whisper")
                )

        return primary
