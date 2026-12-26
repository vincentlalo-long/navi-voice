"""Phase 3 enrichment utilities for multilingual ASR normalization, schema v2, and QC."""

from .asr import HardenedWhisperTranscriber
from .lang_profiles import (
    COMMON_BOH_SUBSTRINGS,
    ISO_LANGUAGE_LABELS,
    LANGUAGE_PROFILES,
    LanguageProfile,
    get_boh_substrings,
    get_language_label,
    get_language_profile,
    normalize_language_code,
)
from .packager import (
    apply_human_curation_file,
    build_leakage_safe_splits,
    export_enriched_dataset,
    mirror_custom_export_paths,
    sanitize_list_field,
    select_reference_prompts,
)
from .quality_control import (
    evaluate_asr_gates,
    evaluate_corpus_rate_outliers,
    evaluate_slice_qc,
)
from .schema import (
    SCHEMA_VERSION,
    compute_file_sha256,
    default_human_review,
    finalize_record_v2,
    merge_cached_record,
    resolve_effective_emotion,
)
from .speaker_verify import (
    DEFAULT_SPEAKER_VERIFY_CFG,
    SpeakerPurityVerifier,
    unknown_speaker_result,
)
from .text_norm import (
    DEFAULT_BOH_SUBSTRINGS,
    canonicalize_japanese_text,
    canonicalize_text,
    compute_speaking_rates,
    count_japanese_phonetic_units,
    count_phonetic_units,
    detect_boh_hallucination,
    detect_repetition_anomaly,
)

__all__ = [
    "COMMON_BOH_SUBSTRINGS",
    "DEFAULT_BOH_SUBSTRINGS",
    "DEFAULT_SPEAKER_VERIFY_CFG",
    "ISO_LANGUAGE_LABELS",
    "LANGUAGE_PROFILES",
    "LanguageProfile",
    "SCHEMA_VERSION",
    "HardenedWhisperTranscriber",
    "SpeakerPurityVerifier",
    "apply_human_curation_file",
    "build_leakage_safe_splits",
    "canonicalize_japanese_text",
    "canonicalize_text",
    "compute_file_sha256",
    "compute_speaking_rates",
    "count_japanese_phonetic_units",
    "count_phonetic_units",
    "default_human_review",
    "detect_boh_hallucination",
    "detect_repetition_anomaly",
    "evaluate_asr_gates",
    "evaluate_corpus_rate_outliers",
    "evaluate_slice_qc",
    "export_enriched_dataset",
    "finalize_record_v2",
    "get_boh_substrings",
    "get_language_label",
    "get_language_profile",
    "merge_cached_record",
    "mirror_custom_export_paths",
    "normalize_language_code",
    "resolve_effective_emotion",
    "sanitize_list_field",
    "select_reference_prompts",
    "unknown_speaker_result",
]
