"""
Pure-DSP Audio Quality & SNR Estimation Utilities.
Provides lightweight NumPy-only frame-level energy distribution metrics for
estimating noise floor, active speech RMS, SNR, and conservative BGM warnings.
"""

from typing import Any, Dict
import numpy as np


def _empty_snr_result() -> Dict[str, Any]:
    return {
        "noise_floor_db": None,
        "speech_rms_db": None,
        "snr_db": None,
        "possible_bgm": False,
    }


def estimate_audio_snr(
    audio: np.ndarray,
    sampling_rate: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> Dict[str, Any]:
    """
    Estimate noise floor, active speech RMS, SNR (dB), and a conservative
    background-music/noise-bed warning using pure NumPy short-time frame RMS.

    Args:
        audio: 1D (or multi-channel, averaged to mono) audio waveform array.
        sampling_rate: Sampling rate in Hz.
        frame_ms: Analysis frame length in milliseconds (default 25.0).
        hop_ms: Frame hop length in milliseconds (default 10.0).

    Returns:
        Dictionary with keys:
          - noise_floor_db: Optional[float] (rounded to 2 decimals)
          - speech_rms_db: Optional[float] (rounded to 2 decimals)
          - snr_db: Optional[float] (rounded to 2 decimals)
          - possible_bgm: bool (conservative warning, never a hard reject)
    """
    if audio is None or sampling_rate <= 0 or frame_ms <= 0.0 or hop_ms <= 0.0:
        return _empty_snr_result()

    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 0 or arr.size == 0:
        return _empty_snr_result()

    if arr.ndim == 2:
        arr = np.mean(arr, axis=1) if arr.shape[1] <= arr.shape[0] else np.mean(arr, axis=0)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)

    if not np.all(np.isfinite(arr)):
        return _empty_snr_result()

    if len(arr) / float(sampling_rate) < 0.5:
        return _empty_snr_result()

    if float(np.max(np.abs(arr))) <= 1e-6:
        return _empty_snr_result()

    frame_len = max(1, int(round(sampling_rate * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sampling_rate * hop_ms / 1000.0)))
    if len(arr) < frame_len:
        return _empty_snr_result()

    windows = np.lib.stride_tricks.sliding_window_view(arr, frame_len)[::hop_len]
    frame_rms = np.sqrt(np.mean(windows * windows, axis=1))

    floor_linear = 10.0 ** (-99.0 / 20.0)
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, floor_linear))

    noise_floor_val = float(np.percentile(frame_db, 15))
    active_thresh = max(noise_floor_val + 6.0, -45.0)
    active_frames = frame_db[frame_db > active_thresh]

    if active_frames.size < 3:
        p75 = float(np.percentile(frame_db, 75))
        if p75 > -55.0:
            active_frames = frame_db[frame_db >= p75]
        else:
            return _empty_snr_result()

    if active_frames.size < 4:
        speech_rms_val = float(np.median(active_frames))
    else:
        speech_rms_val = float(np.percentile(active_frames, 75))

    noise_floor_db = round(noise_floor_val, 2)
    speech_rms_db = round(speech_rms_val, 2)
    snr_db = round(speech_rms_val - noise_floor_val, 2)
    possible_bgm = bool(noise_floor_db > -35.0 and snr_db < 18.0)

    return {
        "noise_floor_db": noise_floor_db,
        "speech_rms_db": speech_rms_db,
        "snr_db": snr_db,
        "possible_bgm": possible_bgm,
    }
