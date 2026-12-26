"""
Audio processing, normalization, and acoustic DSP modules.
"""

from .quality import estimate_audio_snr
from .utils import (
    apply_group_gain_with_ceiling,
    apply_raised_cosine_fade,
    compute_audio_stats,
    compute_edge_metrics,
    compute_group_ebur128_gain,
    evaluate_boundary_quality,
    measure_group_loudness_ebur128,
    normalize_loudness_ebur128,
    normalize_peak,
)

__all__ = [
    "normalize_peak",
    "normalize_loudness_ebur128",
    "measure_group_loudness_ebur128",
    "compute_group_ebur128_gain",
    "apply_group_gain_with_ceiling",
    "apply_raised_cosine_fade",
    "compute_audio_stats",
    "compute_edge_metrics",
    "evaluate_boundary_quality",
    "estimate_audio_snr",
]
