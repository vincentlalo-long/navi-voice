"""Phase 4: 5-Axis TTS Voice Cloning & Synthesis Evaluation Module.

Covers:
  1. Intelligibility (CER_surface, Japanese CER_reading, WER, FailRate >50%)
  2. Speaker Similarity (WavLM-SV / SpeechBrain ECAPA: SIM-ref, SIM-centroid, Human Ceiling)
  3. Naturalness & Audio Aesthetics (optional UTMOSv2 + Meta Audiobox Aesthetics)
  4. Prosody & DSP Fidelity (F0 median/IQR, duration ratio, boundary clicks, clipping)
  5. System Efficiency (RTF, TTFA, Peak VRAM, checkpoint size) + Blind A/B HTML
"""

from .audio_metrics import (
    NaturalnessScorer,
    SpeakerSimilarityScorer,
    center_and_normalize,
    compute_as_norm_score,
    compute_f0_dtw_alignment,
    compute_prosody_alignment,
    cosine_similarity,
    evaluate_audio_dsp,
    l2_normalize,
    load_mono_wav,
)
from .report import (
    generate_blind_ab_html,
    plot_tts_benchmark_png,
    render_markdown_report,
    write_tts_benchmark_report,
)
from .runner import ModelEvalSpec, run_tts_benchmark
from .suite import (
    JAPANESE_STRESS_PROMPTS,
    build_eval_suite_from_processed,
    load_eval_suite,
)
from .text_metrics import (
    CachedEvalTranscriber,
    CachedReazonSpeechK2Transcriber,
    compute_intelligibility_metrics,
    extract_jp_accent_phrases,
    is_pyopenjtalk_available,
    levenshtein_counts,
    normalize_for_eval,
    to_japanese_reading,
)

__all__ = [
    "CachedEvalTranscriber",
    "CachedReazonSpeechK2Transcriber",
    "JAPANESE_STRESS_PROMPTS",
    "ModelEvalSpec",
    "NaturalnessScorer",
    "SpeakerSimilarityScorer",
    "build_eval_suite_from_processed",
    "center_and_normalize",
    "compute_as_norm_score",
    "compute_f0_dtw_alignment",
    "compute_intelligibility_metrics",
    "compute_prosody_alignment",
    "cosine_similarity",
    "evaluate_audio_dsp",
    "extract_jp_accent_phrases",
    "generate_blind_ab_html",
    "is_pyopenjtalk_available",
    "l2_normalize",
    "levenshtein_counts",
    "load_eval_suite",
    "load_mono_wav",
    "normalize_for_eval",
    "plot_tts_benchmark_png",
    "render_markdown_report",
    "run_tts_benchmark",
    "to_japanese_reading",
    "write_tts_benchmark_report",
]
