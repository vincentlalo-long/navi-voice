"""Axes 2, 3, 4: Speaker similarity (WavLM/ECAPA), Naturalness (UTMOSv2/Audiobox), and Pure-DSP Prosody."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy import signal

from modules.audio.utils import compute_audio_stats, compute_edge_metrics
from modules.enrichment.schema import compute_file_sha256
from modules.tagging.prosody import extract_prosody_features


def load_mono_wav(wav_path: Path, target_sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
    """Load audio as float32 mono array and optionally polyphase-resample to target_sr."""
    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1).astype(np.float32)
    if target_sr is not None and sr != target_sr and len(data) > 0:
        gcd = int(math.gcd(int(sr), int(target_sr)))
        up = int(target_sr) // gcd
        down = int(sr) // gcd
        data = signal.resample_poly(data, up, down).astype(np.float32)
        sr = int(target_sr)
    return data, int(sr)


# ==============================================================================
# AXIS 4: PURE-DSP PROSODY & ACOUSTIC FIDELITY (ZERO EXTRA DEPS)
# ==============================================================================
def evaluate_audio_dsp(
    wav_path: Path,
    f0_min_hz: float = 75.0,
    f0_max_hz: float = 550.0,
) -> Dict[str, Any]:
    """Compute acoustic stats, boundary click/clipping metrics, and prosody telemetry."""
    audio, sr = load_mono_wav(wav_path)
    stats = compute_audio_stats(audio, sr)
    edges = compute_edge_metrics(audio, sr)
    prosody = extract_prosody_features(audio, sr, f0_min_hz=f0_min_hz, f0_max_hz=f0_max_hz)
    # Estimate internal quiet pauses using 20 ms RMS frames and a relative floor.
    frame_size = max(1, round(sr * 0.02))
    frames = audio[: len(audio) // frame_size * frame_size].reshape(-1, frame_size)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    pause_fraction = None
    if len(rms) and rms.max() > 1e-5:
        active = rms > max(1e-5, float(rms.max()) * 10 ** (-35 / 20))
        voiced = np.flatnonzero(active)
        if len(voiced):
            interior = ~active[voiced[0]: voiced[-1] + 1]
            bounds = np.flatnonzero(np.diff(np.r_[False, interior, False]))
            lengths = bounds[1::2] - bounds[::2]
            pause_fraction = float(lengths[lengths >= 8].sum() / len(interior))
    clip_thresh = 10.0 ** (-0.05 / 20.0)
    if len(audio) > 0:
        clipped_mask = np.abs(audio) >= clip_thresh
        clip_bounds = np.flatnonzero(np.diff(np.r_[False, clipped_mask, False]))
        clip_run_lengths = clip_bounds[1::2] - clip_bounds[::2]
        clipped_run_count = int(np.sum(clip_run_lengths >= 3))
    else:
        clipped_run_count = 0
    has_clipping = bool(clipped_run_count > 0 or stats["clipping_rate"] >= 0.001)
    return {
        "sample_rate": sr,
        "duration_sec": stats["duration_sec"],
        "rms_db": stats["rms_db"],
        "peak_db": stats["peak_db"],
        "clipping_rate": stats["clipping_rate"],
        "clipped_run_count": clipped_run_count,
        "has_clipping": has_clipping,
        "boundary_status": edges["status"],
        "clean_boundary": bool(edges["clean_boundary"]),
        "step_jump": edges["step_jump"],
        "f0_median_hz": prosody["f0_median_hz"],
        "f0_iqr_st": prosody["f0_iqr_st"],
        "voiced_fraction": prosody["voiced_fraction"],
        "spectral_centroid_hz": prosody["spectral_centroid_hz"],
        "energy_std_db": prosody["energy_std_db"],
        "internal_pause_fraction": pause_fraction,
    }


def compute_prosody_alignment(
    gen_dsp: Dict[str, Any],
    gt_dsp: Optional[Dict[str, Any]],
) -> Dict[str, Optional[float]]:
    """Compare generated prosody against ground-truth utterance prosody."""
    if not gt_dsp:
        return {
            "delta_f0_st": None,
            "f0_iqr_ratio": None,
            "duration_ratio": None,
        }

    gen_f0 = gen_dsp.get("f0_median_hz")
    gt_f0 = gt_dsp.get("f0_median_hz")
    delta_f0_st: Optional[float] = None
    if (
        isinstance(gen_f0, (int, float))
        and isinstance(gt_f0, (int, float))
        and gen_f0 > 0
        and gt_f0 > 0
    ):
        delta_f0_st = round(12.0 * math.log2(float(gen_f0) / float(gt_f0)), 4)

    gen_iqr = gen_dsp.get("f0_iqr_st")
    gt_iqr = gt_dsp.get("f0_iqr_st")
    f0_iqr_ratio: Optional[float] = None
    if (
        isinstance(gen_iqr, (int, float))
        and isinstance(gt_iqr, (int, float))
        and gt_iqr > 1e-4
    ):
        f0_iqr_ratio = round(float(gen_iqr) / float(gt_iqr), 4)

    gen_dur = gen_dsp.get("duration_sec")
    gt_dur = gt_dsp.get("duration_sec")
    duration_ratio: Optional[float] = None
    if (
        isinstance(gen_dur, (int, float))
        and isinstance(gt_dur, (int, float))
        and gt_dur > 1e-4
    ):
        duration_ratio = round(float(gen_dur) / float(gt_dur), 4)

    return {
        "delta_f0_st": delta_f0_st,
        "f0_iqr_ratio": f0_iqr_ratio,
        "duration_ratio": duration_ratio,
    }


# ==============================================================================
# AXIS 2: SPEAKER SIMILARITY (WAVLM-SV / SPEECHBRAIN ECAPA, OPTIONAL LAZY)
# ==============================================================================
def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12 or not math.isfinite(norm):
        return np.zeros_like(arr, dtype=np.float32)
    return arr / norm


def cosine_similarity(vec_a: Optional[np.ndarray], vec_b: Optional[np.ndarray]) -> Optional[float]:
    if vec_a is None or vec_b is None:
        return None
    a = l2_normalize(vec_a)
    b = l2_normalize(vec_b)
    if a.shape != b.shape or a.size == 0:
        return None
    val = float(np.dot(a, b))
    return round(val, 6) if math.isfinite(val) else None


class SpeakerSimilarityScorer:
    """Pluggable neural speaker embedding extractor (WavLM-SV or SpeechBrain ECAPA-TDNN).

    Degrades gracefully (``available=False``) when optional dependencies are not installed
    so callers never receive fabricated similarity scores.
    """

    def __init__(
        self,
        backend: str = "auto",
        model_id: Optional[str] = None,
        device: str = "cuda",
        embedder_fn: Optional[Any] = None,
    ) -> None:
        self.requested_backend = backend
        self.device = self._resolve_device(device)
        self.backend_name = "unavailable"
        self.model_id = model_id
        self.available = False
        self.unavailable_reason: Optional[str] = None
        self._embedder_fn = embedder_fn
        self._model: Optional[Any] = None
        self._feature_extractor: Optional[Any] = None
        self._cache: Dict[str, np.ndarray] = {}

        if embedder_fn is not None:
            self.backend_name = backend if backend != "auto" else "custom"
            self.available = True
            return

        if backend == "none":
            self.backend_name = "disabled"
            self.unavailable_reason = "Disabled by --sim-backend none"
            return

        self._init_backend(backend, model_id)

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "cuda":
            try:
                import torch

                if torch.cuda.is_available():
                    return "cuda"
            except Exception:
                pass
            return "cpu"
        return device

    def _init_backend(self, backend: str, model_id: Optional[str]) -> None:
        candidates = ["wavlm_sv", "speechbrain"] if backend == "auto" else [backend]
        errors: List[str] = []

        for cand in candidates:
            if cand == "wavlm_sv":
                try:
                    import torch
                    from transformers import (  # type: ignore[import-not-found]
                        AutoFeatureExtractor,
                        WavLMForXVector,
                    )

                    repo = model_id or "microsoft/wavlm-base-plus-sv"
                    self._feature_extractor = AutoFeatureExtractor.from_pretrained(repo)
                    self._model = WavLMForXVector.from_pretrained(repo).to(self.device)
                    self._model.eval()
                    self.backend_name = "wavlm_sv"
                    self.model_id = repo
                    self.available = True
                    return
                except Exception as exc:
                    errors.append(f"wavlm_sv: {type(exc).__name__}: {exc}")

            elif cand == "speechbrain":
                try:
                    from speechbrain.inference.speaker import (  # type: ignore[import-not-found]
                        EncoderClassifier,
                    )

                    repo = model_id or "speechbrain/spkrec-ecapa-voxceleb"
                    self._model = EncoderClassifier.from_hparams(
                        source=repo,
                        run_opts={"device": self.device},
                    )
                    self.backend_name = "speechbrain"
                    self.model_id = repo
                    self.available = True
                    return
                except Exception as exc:
                    errors.append(f"speechbrain: {type(exc).__name__}: {exc}")
            else:
                errors.append(f"Unknown sim backend: {cand}")

        self.available = False
        self.backend_name = "unavailable"
        self.unavailable_reason = (
            "Install 'transformers' (for WavLM-SV) or 'speechbrain' (for ECAPA-TDNN). "
            f"Details: {'; '.join(errors)}"
        )

    def extract_embedding(self, wav_path: Path) -> Optional[np.ndarray]:
        if not self.available:
            return None
        sha = compute_file_sha256(wav_path)
        if sha in self._cache:
            return self._cache[sha]

        if self._embedder_fn is not None:
            vec = l2_normalize(np.asarray(self._embedder_fn(wav_path), dtype=np.float32))
            self._cache[sha] = vec
            return vec

        import torch

        audio_16k, _ = load_mono_wav(wav_path, target_sr=16000)
        if len(audio_16k) < 400:
            return None

        with torch.no_grad():
            if self.backend_name == "wavlm_sv":
                inputs = self._feature_extractor(
                    audio_16k,
                    sampling_rate=16000,
                    return_tensors="pt",
                    padding=True,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                emb = self._model(**inputs).embeddings[0].detach().cpu().numpy()
            elif self.backend_name == "speechbrain":
                wav_tensor = torch.from_numpy(audio_16k).unsqueeze(0).to(self.device)
                emb = self._model.encode_batch(wav_tensor).squeeze().detach().cpu().numpy()
            else:
                return None

        vec = l2_normalize(emb)
        self._cache[sha] = vec
        return vec

    def compute_centroid(self, wav_paths: Sequence[Path]) -> Optional[np.ndarray]:
        """Compute L2-normalized centroid embedding across clean reference utterances."""
        if not self.available or not wav_paths:
            return None
        embs: List[np.ndarray] = []
        for path in wav_paths:
            if path.is_file():
                vec = self.extract_embedding(path)
                if vec is not None and vec.size > 0:
                    embs.append(vec)
        if not embs:
            return None
        stacked = np.stack(embs, axis=0)
        return l2_normalize(np.mean(stacked, axis=0))

    def compute_leave_one_out_ceiling(self, wav_paths: Sequence[Path]) -> Optional[float]:
        """Compute leakage-free Ground-Truth Human Ceiling similarity on real clips."""
        if not self.available or len(wav_paths) < 2:
            return None
        embs: List[np.ndarray] = []
        for path in wav_paths:
            if path.is_file():
                vec = self.extract_embedding(path)
                if vec is not None and vec.size > 0:
                    embs.append(vec)
        if len(embs) < 2:
            return None
        mat = np.stack(embs, axis=0)
        total_sum = np.sum(mat, axis=0)
        scores: List[float] = []
        for idx in range(len(embs)):
            other_centroid = l2_normalize((total_sum - mat[idx]) / (len(embs) - 1))
            sim = cosine_similarity(mat[idx], other_centroid)
            if sim is not None:
                scores.append(sim)
        return round(float(np.mean(scores)), 6) if scores else None

    def release(self) -> None:
        self._model = None
        self._feature_extractor = None


# ==============================================================================
# AXIS 3: NATURALNESS & AUDIO AESTHETICS (UTMOSv2 & AUDIOBOX, OPTIONAL LAZY)
# ==============================================================================
class NaturalnessScorer:
    """Optional lazy-loaded UTMOSv2 + Meta Audiobox Aesthetics scorer."""

    def __init__(
        self,
        enable_utmosv2: bool = False,
        enable_audiobox: bool = False,
        device: str = "cuda",
        utmos_fn: Optional[Any] = None,
        audiobox_fn: Optional[Any] = None,
    ) -> None:
        self.device = SpeakerSimilarityScorer._resolve_device(device)
        self.utmos_available = False
        self.utmos_reason: Optional[str] = None
        self.audiobox_available = False
        self.audiobox_reason: Optional[str] = None

        self._utmos_fn = utmos_fn
        self._audiobox_fn = audiobox_fn
        self._utmos_model: Optional[Any] = None
        self._audiobox_predictor: Optional[Any] = None

        if utmos_fn is not None:
            self.utmos_available = True
        elif enable_utmosv2:
            try:
                import utmosv2  # type: ignore[import-not-found]

                self._utmos_model = utmosv2.create_model(pretrained=True, device=self.device)
                self._utmos_model.to(self.device).eval()
                self.utmos_available = True
            except Exception as exc:
                self.utmos_reason = f"Install sarulab-speech/UTMOSv2 ({type(exc).__name__}: {exc})"
        else:
            self.utmos_reason = "Not enabled (pass --enable-utmosv2)"

        if audiobox_fn is not None:
            self.audiobox_available = True
        elif enable_audiobox:
            try:
                from audiobox_aesthetics.infer import (  # type: ignore[import-not-found]
                    initialize_predictor,
                )

                import torch
                self._audiobox_predictor = initialize_predictor()
                self._audiobox_predictor.device = torch.device(self.device)
                self._audiobox_predictor.model.to(self.device)
                self.audiobox_available = True
            except Exception as exc:
                self.audiobox_reason = (
                    f"Install audiobox_aesthetics ({type(exc).__name__}: {exc})"
                )
        else:
            self.audiobox_reason = "Not enabled (pass --enable-audiobox)"

    def score_file(self, wav_path: Path) -> Dict[str, Optional[float]]:
        result: Dict[str, Optional[float]] = {
            "utmosv2": None,
            "audiobox_pq": None,
            "audiobox_pc": None,
            "audiobox_ce": None,
            "audiobox_cu": None,
        }

        if self.utmos_available:
            try:
                if self._utmos_fn is not None:
                    score = float(self._utmos_fn(wav_path))
                else:
                    samples, sr = load_mono_wav(wav_path)
                    raw = self._utmos_model.predict(data=samples, sr=sr)
                    score = float(raw.item() if hasattr(raw, "item") else raw)
                if math.isfinite(score):
                    result["utmosv2"] = round(score, 4)
            except Exception as exc:
                self.utmos_reason = f"Last scoring error: {type(exc).__name__}: {exc}"

        if self.audiobox_available:
            try:
                if self._audiobox_fn is not None:
                    aes = dict(self._audiobox_fn(wav_path))
                else:
                    import torch
                    samples, sr = load_mono_wav(wav_path)
                    preds = self._audiobox_predictor.forward([
                        {"path": torch.from_numpy(samples).unsqueeze(0), "sample_rate": sr}
                    ])
                    aes = dict(preds[0]) if preds else {}
                for src_k, dst_k in (
                    ("PQ", "audiobox_pq"),
                    ("PC", "audiobox_pc"),
                    ("CE", "audiobox_ce"),
                    ("CU", "audiobox_cu"),
                ):
                    val = aes.get(src_k)
                    if isinstance(val, (int, float)) and math.isfinite(float(val)):
                        result[dst_k] = round(float(val), 4)
            except Exception as exc:
                self.audiobox_reason = f"Last scoring error: {type(exc).__name__}: {exc}"

        return result

    def release(self) -> None:
        self._utmos_model = None
        self._audiobox_predictor = None
