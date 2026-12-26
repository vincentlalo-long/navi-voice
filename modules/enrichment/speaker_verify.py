"""Optional neural speaker purity verification for voice dataset mining.

Reuses ``SpeakerSimilarityScorer``, ``l2_normalize``, and ``cosine_similarity`` from
``modules.evaluation.tts.audio_metrics`` via lazy imports so the mining pipeline stays
dependency-safe and never loads neural models when embeddings are cached or when running
in ``retag_only`` mode.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .schema import compute_file_sha256

CACHE_SCHEMA_VERSION: str = "1.0"
SPEAKER_EMBEDDINGS_CACHE_FILENAME: str = "speaker_embeddings_cache.npz"
SPEAKER_EMBEDDINGS_META_FILENAME: str = "speaker_embeddings_cache.meta.json"
SPEAKER_REF_CACHE_FILENAME: str = "speaker_ref_embedding.npz"

DEFAULT_SPEAKER_VERIFY_CFG: Dict[str, Any] = {
    "enabled": False,
    "backend": "auto",  # "auto", "wavlm_sv", "ecapa"
    "model_id": None,  # defaults to SpeakerSimilarityScorer default
    "device": "cuda",
    "reference_audio": [],  # list of explicit reference WAV paths (str)
    "reference_slices": [],  # list of slice filenames in slices_dir
    "negative_reference_audio": [],  # optional other-speaker WAVs for margin
    "min_similarity": 0.65,  # >= min_similarity -> "match"
    "mismatch_similarity": 0.45,  # < mismatch_similarity -> "mismatch"; between -> "borderline"
    "min_margin": None,  # optional margin vs negative_reference_audio
    "skip_asr_on_mismatch": True,
    "cache_embeddings": True,
}

_BACKEND_ALIASES: Dict[str, str] = {
    "ecapa": "speechbrain",
    "ecapa_tdnn": "speechbrain",
    "speechbrain": "speechbrain",
    "wavlm": "wavlm_sv",
    "wavlm_sv": "wavlm_sv",
    "auto": "auto",
    "none": "none",
    "custom": "custom",
}


def unknown_speaker_result() -> Dict[str, Any]:
    """Return default speaker verification fields when verification is unavailable/uncached."""
    return {
        "speaker_similarity": None,
        "speaker_margin": None,
        "speaker_purity": "unknown",
        "speaker_verify_cached": False,
    }


def _normalize_backend_name(backend: Optional[Any]) -> str:
    raw = str(backend).strip().lower() if backend is not None else "auto"
    if not raw:
        return "auto"
    return _BACKEND_ALIASES.get(raw, raw)


def _normalize_model_id(model_id: Optional[Any]) -> Optional[str]:
    if model_id is None:
        return None
    text = str(model_id).strip()
    return text if text else None


def _lazy_audio_metrics_math() -> Tuple[Optional[Callable[..., Any]], Optional[Callable[..., Any]]]:
    """Lazily import l2_normalize and cosine_similarity from audio_metrics."""
    try:
        from modules.evaluation.tts.audio_metrics import cosine_similarity, l2_normalize

        return l2_normalize, cosine_similarity
    except Exception:
        return None, None


def _normalize_embedding(vec: Optional[Any]) -> Optional[np.ndarray]:
    """Return a finite 1D float32 L2-normalized embedding, or None if invalid/zero."""
    if vec is None:
        return None
    try:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    except Exception:
        return None
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return None

    l2_fn, _ = _lazy_audio_metrics_math()
    if l2_fn is not None:
        normed = np.asarray(l2_fn(arr), dtype=np.float32).reshape(-1)
    else:
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-12 or not math.isfinite(norm):
            return None
        normed = (arr / norm).astype(np.float32)

    norm_after = float(np.linalg.norm(normed))
    if norm_after <= 1e-12 or not math.isfinite(norm_after):
        return None
    return normed


def _compute_cosine_similarity(
    vec_a: Optional[np.ndarray],
    vec_b: Optional[np.ndarray],
) -> Optional[float]:
    """Compute cosine similarity reusing audio_metrics.cosine_similarity when available."""
    if vec_a is None or vec_b is None:
        return None
    _, cos_fn = _lazy_audio_metrics_math()
    if cos_fn is not None:
        val = cos_fn(vec_a, vec_b)
        if val is None:
            return None
        val_f = float(val)
        return val_f if math.isfinite(val_f) else None

    a = _normalize_embedding(vec_a)
    b = _normalize_embedding(vec_b)
    if a is None or b is None or a.shape != b.shape:
        return None
    val_f = float(np.dot(a, b))
    return val_f if math.isfinite(val_f) else None


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _atomic_write_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


class SpeakerPurityVerifier:
    """Lazy, SHA-256-cached speaker purity verifier for mined audio slices.

    - Reuses ``SpeakerSimilarityScorer`` via lazy import only when an uncached embedding
      must be computed.
    - Degrades gracefully (``available=False``, returns ``"unknown"``) when optional neural
      dependencies or model weights are unavailable.
    - Supports ``retag_only=True`` strictly from on-disk SHA-256 caches with zero model loading.
    """

    def __init__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        embedder_fn: Optional[Callable[[Path], Optional[np.ndarray]]] = None,
    ) -> None:
        merged = copy.deepcopy(DEFAULT_SPEAKER_VERIFY_CFG)
        if isinstance(cfg, dict):
            merged.update(cfg)
        self.cfg: Dict[str, Any] = merged

        self.backend: str = str(self.cfg.get("backend") or "auto").strip().lower()
        self._normalized_backend: str = _normalize_backend_name(self.backend)
        self.model_id: Optional[str] = _normalize_model_id(self.cfg.get("model_id"))
        self.device: str = str(self.cfg.get("device") or "cuda")
        self.min_similarity: float = float(self.cfg.get("min_similarity", 0.65))
        self.mismatch_similarity: float = float(self.cfg.get("mismatch_similarity", 0.45))

        raw_min_margin = self.cfg.get("min_margin")
        self.min_margin: Optional[float] = (
            None if raw_min_margin is None else float(raw_min_margin)
        )
        self.cache_embeddings: bool = bool(self.cfg.get("cache_embeddings", True))
        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir is not None else None

        self._embedder_fn = embedder_fn
        self._scorer: Optional[Any] = None
        self._scorer_initialized: bool = False

        self.resolved_backend: str = (
            "custom"
            if (embedder_fn is not None and self._normalized_backend == "auto")
            else self._normalized_backend
        )
        self.resolved_model_id: Optional[str] = self.model_id

        if self._normalized_backend == "none":
            self.available: bool = False
            self.unavailable_reason: Optional[str] = (
                "Speaker verification disabled (backend='none')."
            )
            self._scorer_initialized = True
        else:
            self.available = True
            self.unavailable_reason = None

        self._slice_embeddings: Dict[str, np.ndarray] = {}
        self._slice_cache_dirty: bool = False
        self._loaded_cache_identity: Optional[Tuple[Optional[str], Optional[str]]] = None

        self._centroid: Optional[np.ndarray] = None
        self._negative_embeddings: List[np.ndarray] = []
        self._ref_sha256s: List[str] = []
        self._neg_sha256s: List[str] = []
        self._ref_meta: Optional[Dict[str, Any]] = None
        self._ref_cache_dirty: bool = False

        if self.cache_embeddings and self.cache_dir is not None:
            self._load_slice_cache()
            self._load_ref_cache()

    @property
    def has_reference_centroid(self) -> bool:
        return self._centroid is not None

    @property
    def reference_centroid(self) -> Optional[np.ndarray]:
        return None if self._centroid is None else self._centroid.copy()

    @property
    def negative_reference_count(self) -> int:
        return len(self._negative_embeddings)

    @property
    def cached_embedding_count(self) -> int:
        return len(self._slice_embeddings)

    def _cache_identity_metadata(self) -> Dict[str, Any]:
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "requested_backend": self._normalized_backend,
            "requested_model_id": self.model_id,
            "backend": self.resolved_backend,
            "model_id": self.resolved_model_id,
        }

    def _is_meta_compatible(self, meta: Any) -> bool:
        if not isinstance(meta, dict):
            return False

        meta_req_backend = _normalize_backend_name(meta.get("requested_backend"))
        meta_res_backend = _normalize_backend_name(meta.get("backend"))
        meta_req_model = _normalize_model_id(meta.get("requested_model_id"))
        meta_res_model = _normalize_model_id(meta.get("model_id"))

        if self._normalized_backend == "auto":
            backend_ok = meta_req_backend == "auto" or (
                meta.get("requested_backend") is None and bool(meta.get("backend"))
            )
        else:
            backend_ok = meta_res_backend == self._normalized_backend or (
                meta_req_backend == self._normalized_backend
                and meta_res_backend in (self._normalized_backend, "custom")
            )

        if not backend_ok:
            return False

        if self.model_id is None:
            return meta_req_model is None
        return meta_res_model == self.model_id or meta_req_model == self.model_id

    def _load_slice_cache(self) -> None:
        if self.cache_dir is None:
            return
        npz_path = self.cache_dir / SPEAKER_EMBEDDINGS_CACHE_FILENAME
        meta_path = self.cache_dir / SPEAKER_EMBEDDINGS_META_FILENAME
        if not npz_path.is_file() or not meta_path.is_file():
            return

        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
        except Exception:
            return

        if not self._is_meta_compatible(meta):
            return

        try:
            with np.load(str(npz_path), allow_pickle=False) as data:
                if "keys" in data and "embeddings" in data:
                    keys = data["keys"]
                    embeddings = data["embeddings"]
                    if len(keys) == len(embeddings):
                        for key, vec in zip(keys, embeddings):
                            normed = _normalize_embedding(vec)
                            if normed is not None:
                                self._slice_embeddings[str(key)] = normed
                else:
                    for key in data.files:
                        normed = _normalize_embedding(data[key])
                        if normed is not None:
                            self._slice_embeddings[str(key)] = normed
        except Exception:
            self._slice_embeddings.clear()
            return

        loaded_backend = (
            _normalize_backend_name(meta.get("backend")) if meta.get("backend") else None
        )
        loaded_model_id = _normalize_model_id(meta.get("model_id"))
        if loaded_backend is not None:
            self.resolved_backend = loaded_backend
        if loaded_model_id is not None:
            self.resolved_model_id = loaded_model_id
        if loaded_backend is not None or loaded_model_id is not None:
            self._loaded_cache_identity = (loaded_backend, loaded_model_id)

    def _load_ref_cache(self) -> None:
        if self.cache_dir is None:
            return
        ref_path = self.cache_dir / SPEAKER_REF_CACHE_FILENAME
        if not ref_path.is_file():
            return

        try:
            with np.load(str(ref_path), allow_pickle=False) as data:
                if "meta_json" not in data or "centroid" not in data:
                    return
                meta = json.loads(str(data["meta_json"].item()))
                if not self._is_meta_compatible(meta):
                    return
                ref_backend = (
                    _normalize_backend_name(meta.get("backend")) if meta.get("backend") else None
                )
                ref_model_id = _normalize_model_id(meta.get("model_id"))
                ref_identity: Tuple[Optional[str], Optional[str]] = (ref_backend, ref_model_id)
                if (
                    self._loaded_cache_identity is not None
                    and ref_identity != self._loaded_cache_identity
                ):
                    return
                centroid = _normalize_embedding(data["centroid"])
                if centroid is None:
                    return

                neg_list: List[np.ndarray] = []
                if "negative_embeddings" in data:
                    neg_arr = np.asarray(data["negative_embeddings"], dtype=np.float32)
                    if neg_arr.ndim == 2 and neg_arr.shape[0] > 0:
                        for row in neg_arr:
                            normed = _normalize_embedding(row)
                            if normed is not None and normed.shape == centroid.shape:
                                neg_list.append(normed)

                ref_shas = meta.get("reference_sha256s")
                neg_shas = meta.get("negative_sha256s")
                if not isinstance(ref_shas, list):
                    return

                self._centroid = centroid
                self._negative_embeddings = neg_list
                self._ref_sha256s = sorted(str(x) for x in ref_shas)
                self._neg_sha256s = (
                    sorted(str(x) for x in neg_shas) if isinstance(neg_shas, list) else []
                )
                self._ref_meta = meta
                if ref_backend is not None:
                    self.resolved_backend = ref_backend
                if ref_model_id is not None:
                    self.resolved_model_id = ref_model_id
                if self._loaded_cache_identity is None and (
                    ref_backend is not None or ref_model_id is not None
                ):
                    self._loaded_cache_identity = ref_identity
        except Exception:
            self._centroid = None
            self._negative_embeddings = []
            self._ref_sha256s = []
            self._neg_sha256s = []
            self._ref_meta = None

    def _invalidate_loaded_caches_if_identity_changed(self) -> None:
        resolved_identity: Tuple[Optional[str], Optional[str]] = (
            self.resolved_backend,
            self.resolved_model_id,
        )
        if (
            self._loaded_cache_identity is not None
            and resolved_identity != self._loaded_cache_identity
        ):
            self._slice_embeddings.clear()
            self._centroid = None
            self._negative_embeddings = []
            self._ref_sha256s = []
            self._neg_sha256s = []
            self._ref_meta = None
            self._slice_cache_dirty = True
            self._ref_cache_dirty = True
        self._loaded_cache_identity = resolved_identity

    def _ensure_scorer(self) -> Optional[Any]:
        """Lazily initialize SpeakerSimilarityScorer on first uncached embedding request."""
        if self._scorer_initialized:
            return self._scorer if self.available else None

        self._scorer_initialized = True
        if self._normalized_backend == "none":
            self.available = False
            self.unavailable_reason = "Speaker verification disabled (backend='none')."
            return None

        if self._embedder_fn is not None:
            self.available = True
            self.unavailable_reason = None
            self.resolved_backend = (
                self._normalized_backend if self._normalized_backend != "auto" else "custom"
            )
            self.resolved_model_id = self.model_id
            self._invalidate_loaded_caches_if_identity_changed()
            return None

        try:
            from modules.evaluation.tts.audio_metrics import SpeakerSimilarityScorer
        except Exception as exc:
            self.available = False
            self.unavailable_reason = (
                f"Failed to import SpeakerSimilarityScorer: {type(exc).__name__}: {exc}"
            )
            return None

        scorer: Optional[Any] = None
        if (
            self._normalized_backend == "auto"
            and self._loaded_cache_identity is not None
        ):
            cached_backend, cached_model_id = self._loaded_cache_identity
            if cached_backend and cached_backend not in (
                "auto",
                "none",
                "custom",
                "unavailable",
                "disabled",
            ):
                try:
                    candidate = SpeakerSimilarityScorer(
                        backend=cached_backend,
                        model_id=self.model_id or cached_model_id,
                        device=self.device,
                    )
                    if bool(getattr(candidate, "available", False)):
                        scorer = candidate
                except Exception:
                    scorer = None

        if scorer is None:
            try:
                scorer = SpeakerSimilarityScorer(
                    backend=self._normalized_backend,
                    model_id=self.model_id,
                    device=self.device,
                )
            except Exception as exc:
                self.available = False
                self.unavailable_reason = (
                    f"Failed to initialize SpeakerSimilarityScorer: {type(exc).__name__}: {exc}"
                )
                return None

        self._scorer = scorer
        self.available = bool(getattr(scorer, "available", False))
        self.unavailable_reason = getattr(scorer, "unavailable_reason", None)
        if self.available:
            self.resolved_backend = _normalize_backend_name(
                getattr(scorer, "backend_name", self._normalized_backend)
            )
            self.resolved_model_id = _normalize_model_id(
                getattr(scorer, "model_id", self.model_id)
            )
            self._invalidate_loaded_caches_if_identity_changed()
            return self._scorer

        self._scorer = None
        return None

    def _extract_embedding(self, wav_path: Path) -> Optional[np.ndarray]:
        """Compute an L2-normalized embedding for ``wav_path``, returning None on any failure."""
        if not wav_path.is_file():
            return None

        if self._normalized_backend == "none":
            self.available = False
            return None

        if self._embedder_fn is not None:
            self._ensure_scorer()
            try:
                raw = self._embedder_fn(wav_path)
            except Exception:
                return None
            return _normalize_embedding(raw)

        scorer = self._ensure_scorer()
        if scorer is None or not self.available:
            return None

        try:
            raw = scorer.extract_embedding(wav_path)
        except Exception:
            return None
        return _normalize_embedding(raw)

    def resolve_reference_centroid(
        self,
        reference_paths: Sequence[Union[str, Path]],
        negative_paths: Optional[Sequence[Union[str, Path]]] = None,
        *,
        retag_only: bool = False,
    ) -> bool:
        """Compute or load the target speaker centroid and optional negative reference embeddings.

        Returns ``True`` when a valid unit-norm reference centroid is ready.
        """
        valid_refs = [
            Path(p)
            for p in (list(reference_paths) if reference_paths is not None else [])
            if p and Path(p).is_file()
        ]
        valid_negs = [
            Path(p)
            for p in (list(negative_paths) if negative_paths is not None else [])
            if p and Path(p).is_file()
        ]

        if not valid_refs:
            self._centroid = None
            self._negative_embeddings = []
            self._ref_sha256s = []
            self._neg_sha256s = []
            return False

        ref_entries: List[Tuple[Path, str]] = [
            (path, compute_file_sha256(path)) for path in valid_refs
        ]
        neg_entries: List[Tuple[Path, str]] = [
            (path, compute_file_sha256(path)) for path in valid_negs
        ]
        ref_key = sorted(sha for _, sha in ref_entries)
        neg_key = sorted(sha for _, sha in neg_entries)

        if (
            self._centroid is not None
            and self._ref_sha256s == ref_key
            and self._neg_sha256s == neg_key
        ):
            return True

        ref_embs: List[np.ndarray] = []
        for _attempt in range(2):
            identity_before = self._loaded_cache_identity
            ref_embs = []
            cache_invalidated = False
            for path, sha in ref_entries:
                cached_vec = self._slice_embeddings.get(sha) if self.cache_embeddings else None
                if cached_vec is not None:
                    vec: Optional[np.ndarray] = cached_vec
                elif retag_only:
                    vec = None
                else:
                    vec = self._extract_embedding(path)
                    if (
                        identity_before is not None
                        and self._loaded_cache_identity != identity_before
                    ):
                        if vec is not None and self.cache_embeddings:
                            self._slice_embeddings[sha] = vec
                            self._slice_cache_dirty = True
                        cache_invalidated = True
                        break
                    if vec is not None and self.cache_embeddings:
                        self._slice_embeddings[sha] = vec
                        self._slice_cache_dirty = True
                if vec is not None:
                    ref_embs.append(vec)
            if not cache_invalidated:
                break

        if not ref_embs or (retag_only and len(ref_embs) != len(ref_entries)):
            self._centroid = None
            self._negative_embeddings = []
            self._ref_sha256s = []
            self._neg_sha256s = []
            return False

        target_dim = ref_embs[0].shape[0]
        aligned_refs = [vec for vec in ref_embs if vec.shape == (target_dim,)]
        if not aligned_refs:
            self._centroid = None
            self._negative_embeddings = []
            self._ref_sha256s = []
            self._neg_sha256s = []
            return False

        centroid = _normalize_embedding(np.mean(np.stack(aligned_refs, axis=0), axis=0))
        if centroid is None:
            self._centroid = None
            self._negative_embeddings = []
            self._ref_sha256s = []
            self._neg_sha256s = []
            return False

        neg_embs: List[np.ndarray] = []
        for path, sha in neg_entries:
            cached_vec = self._slice_embeddings.get(sha) if self.cache_embeddings else None
            if cached_vec is not None:
                vec = cached_vec
            elif retag_only:
                vec = None
            else:
                vec = self._extract_embedding(path)
                if vec is not None and self.cache_embeddings:
                    self._slice_embeddings[sha] = vec
                    self._slice_cache_dirty = True
            if vec is not None and vec.shape == centroid.shape:
                neg_embs.append(vec)

        if retag_only and len(neg_embs) != len(neg_entries):
            self._centroid = None
            self._negative_embeddings = []
            self._ref_sha256s = []
            self._neg_sha256s = []
            return False

        self._centroid = centroid
        self._negative_embeddings = neg_embs
        self._ref_sha256s = ref_key
        self._neg_sha256s = neg_key
        self._ref_meta = self._cache_identity_metadata()
        self._ref_meta["reference_sha256s"] = list(self._ref_sha256s)
        self._ref_meta["negative_sha256s"] = list(self._neg_sha256s)
        self._ref_meta["dim"] = int(centroid.shape[0])
        self._ref_cache_dirty = not retag_only

        if not retag_only and self.cache_embeddings and self.cache_dir is not None:
            self._save_ref_cache()

        return True

    def verify_slice(
        self,
        wav_path: Union[str, Path],
        audio_sha256: Optional[str] = None,
        *,
        retag_only: bool = False,
    ) -> Dict[str, Any]:
        """Score a slice against the resolved reference centroid and classify speaker purity."""
        if self._centroid is None:
            return unknown_speaker_result()

        path = Path(wav_path)
        sha = str(audio_sha256).strip() if audio_sha256 else ""
        if not sha:
            if not path.is_file():
                return unknown_speaker_result()
            sha = compute_file_sha256(path)

        cached = False
        emb: Optional[np.ndarray] = None
        if self.cache_embeddings and sha in self._slice_embeddings:
            emb = self._slice_embeddings[sha]
            cached = True
        elif retag_only:
            return unknown_speaker_result()
        else:
            emb = self._extract_embedding(path)
            if emb is None:
                return unknown_speaker_result()
            if self.cache_embeddings:
                self._slice_embeddings[sha] = emb
                self._slice_cache_dirty = True

        sim_raw = _compute_cosine_similarity(emb, self._centroid)
        if sim_raw is None or not math.isfinite(sim_raw):
            return unknown_speaker_result()
        sim = round(float(sim_raw), 4)

        margin: Optional[float] = None
        if self._negative_embeddings:
            neg_sims: List[float] = []
            for neg in self._negative_embeddings:
                neg_sim = _compute_cosine_similarity(emb, neg)
                if neg_sim is not None and math.isfinite(neg_sim):
                    neg_sims.append(float(neg_sim))
            if neg_sims:
                margin = round(float(sim_raw - max(neg_sims)), 4)

        if sim < self.mismatch_similarity:
            purity = "mismatch"
        elif self.min_margin is not None and margin is not None and margin < self.min_margin:
            purity = "mismatch" if margin < 0.0 else "borderline"
        elif sim >= self.min_similarity:
            purity = "match"
        else:
            purity = "borderline"

        return {
            "speaker_similarity": sim,
            "speaker_margin": margin,
            "speaker_purity": purity,
            "speaker_verify_cached": cached,
        }

    def _save_ref_cache(self) -> None:
        if not self.cache_embeddings or self.cache_dir is None or self._centroid is None:
            return
        ref_path = self.cache_dir / SPEAKER_REF_CACHE_FILENAME
        dim = int(self._centroid.shape[0])
        if self._negative_embeddings:
            neg_matrix = np.stack(self._negative_embeddings, axis=0).astype(np.float32)
        else:
            neg_matrix = np.empty((0, dim), dtype=np.float32)

        meta = self._cache_identity_metadata()
        meta["reference_sha256s"] = list(self._ref_sha256s)
        meta["negative_sha256s"] = list(self._neg_sha256s)
        meta["dim"] = dim

        _atomic_write_npz(
            ref_path,
            centroid=self._centroid.astype(np.float32),
            negative_embeddings=neg_matrix,
            meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
        )
        self._ref_cache_dirty = False

    def _save_slice_cache(self) -> None:
        if not self.cache_embeddings or self.cache_dir is None:
            return
        npz_path = self.cache_dir / SPEAKER_EMBEDDINGS_CACHE_FILENAME
        meta_path = self.cache_dir / SPEAKER_EMBEDDINGS_META_FILENAME

        sorted_keys = sorted(self._slice_embeddings.keys())
        if sorted_keys:
            first_dim = int(self._slice_embeddings[sorted_keys[0]].shape[0])
            valid_pairs = [
                (k, self._slice_embeddings[k].astype(np.float32))
                for k in sorted_keys
                if self._slice_embeddings[k].shape == (first_dim,)
            ]
            keys_arr = np.array([k for k, _ in valid_pairs], dtype="<U64")
            embs_arr = np.stack([v for _, v in valid_pairs], axis=0).astype(np.float32)
            dim = first_dim
        else:
            keys_arr = np.array([], dtype="<U64")
            embs_arr = np.empty((0, 0), dtype=np.float32)
            dim = 0

        _atomic_write_npz(npz_path, keys=keys_arr, embeddings=embs_arr)
        meta = self._cache_identity_metadata()
        meta["count"] = int(len(keys_arr))
        meta["dim"] = dim
        _atomic_write_json(meta_path, meta)
        self._slice_cache_dirty = False

    def save_cache(self) -> None:
        """Persist dirty slice embeddings and reference centroid caches to disk."""
        if not self.cache_embeddings or self.cache_dir is None:
            return
        if self._slice_cache_dirty or (
            self._slice_embeddings
            and not (self.cache_dir / SPEAKER_EMBEDDINGS_CACHE_FILENAME).is_file()
        ):
            self._save_slice_cache()
        if self._ref_cache_dirty and self._centroid is not None:
            self._save_ref_cache()

    def release(self) -> None:
        """Release the neural speaker verification model and free GPU/CPU memory."""
        had_scorer = self._scorer is not None
        if self._scorer is not None:
            try:
                self._scorer.release()
            except Exception:
                pass
            self._scorer = None
        if had_scorer and self.available:
            self._scorer_initialized = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
