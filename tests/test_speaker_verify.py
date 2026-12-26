"""Unit tests for modules.enrichment.speaker_verify (zero network/model downloads)."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from modules.enrichment.schema import compute_file_sha256
from modules.enrichment.speaker_verify import (
    DEFAULT_SPEAKER_VERIFY_CFG,
    SPEAKER_EMBEDDINGS_CACHE_FILENAME,
    SPEAKER_EMBEDDINGS_META_FILENAME,
    SPEAKER_REF_CACHE_FILENAME,
    SpeakerPurityVerifier,
    unknown_speaker_result,
)


def _write_dummy_wav(path: Path, payload: bytes) -> Path:
    path.write_bytes(payload)
    return path


def _unit_at_angle(theta_rad: float) -> np.ndarray:
    """Return a 3D unit vector in the xy-plane at angle theta from [1, 0, 0]."""
    return np.array([math.cos(theta_rad), math.sin(theta_rad), 0.0], dtype=np.float32)


def _vec_with_cosine(target_cos: float) -> np.ndarray:
    """Return a unit vector whose cosine similarity with [1, 0, 0] equals target_cos."""
    clamped = max(-1.0, min(1.0, float(target_cos)))
    return np.array([clamped, math.sqrt(max(0.0, 1.0 - clamped * clamped)), 0.0], dtype=np.float32)


class TestSpeakerPurityVerifier(unittest.TestCase):
    def test_unknown_speaker_result_defaults(self) -> None:
        self.assertEqual(
            unknown_speaker_result(),
            {
                "speaker_similarity": None,
                "speaker_margin": None,
                "speaker_purity": "unknown",
                "speaker_verify_cached": False,
            },
        )
        self.assertIn("min_similarity", DEFAULT_SPEAKER_VERIFY_CFG)
        self.assertIn("mismatch_similarity", DEFAULT_SPEAKER_VERIFY_CFG)

    def test_match_borderline_mismatch_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref1 = _write_dummy_wav(tmp / "ref1.wav", b"ref-1-audio")
            ref2 = _write_dummy_wav(tmp / "ref2.wav", b"ref-2-audio")
            s_match = _write_dummy_wav(tmp / "match.wav", b"slice-match")
            s_border = _write_dummy_wav(tmp / "border.wav", b"slice-border")
            s_mismatch = _write_dummy_wav(tmp / "mismatch.wav", b"slice-mismatch")
            s_edge_match = _write_dummy_wav(tmp / "edge_match.wav", b"slice-edge-match")
            s_edge_border = _write_dummy_wav(tmp / "edge_border.wav", b"slice-edge-border")

            # Symmetric refs around [1, 0, 0] -> exact centroid [1, 0, 0]
            embs = {
                "ref1.wav": _unit_at_angle(0.1),
                "ref2.wav": _unit_at_angle(-0.1),
                "match.wav": _vec_with_cosine(0.82),
                "border.wav": _vec_with_cosine(0.55),
                "mismatch.wav": _vec_with_cosine(0.30),
                "edge_match.wav": _vec_with_cosine(0.65),
                "edge_border.wav": _vec_with_cosine(0.45),
            }

            verifier = SpeakerPurityVerifier(
                cfg={
                    "enabled": True,
                    "min_similarity": 0.65,
                    "mismatch_similarity": 0.45,
                    "cache_embeddings": True,
                },
                cache_dir=tmp / "cache",
                embedder_fn=lambda p: embs[p.name],
            )
            self.assertTrue(verifier.resolve_reference_centroid([ref1, ref2]))
            self.assertTrue(verifier.has_reference_centroid)

            res_match = verifier.verify_slice(s_match, compute_file_sha256(s_match))
            self.assertEqual(res_match["speaker_purity"], "match")
            self.assertAlmostEqual(res_match["speaker_similarity"], 0.82, places=4)
            self.assertIsNone(res_match["speaker_margin"])
            self.assertFalse(res_match["speaker_verify_cached"])

            res_border = verifier.verify_slice(s_border, compute_file_sha256(s_border))
            self.assertEqual(res_border["speaker_purity"], "borderline")
            self.assertAlmostEqual(res_border["speaker_similarity"], 0.55, places=4)

            res_mismatch = verifier.verify_slice(s_mismatch, compute_file_sha256(s_mismatch))
            self.assertEqual(res_mismatch["speaker_purity"], "mismatch")
            self.assertAlmostEqual(res_mismatch["speaker_similarity"], 0.30, places=4)

            # Exact boundary values: >= min_similarity is match, >= mismatch_similarity is borderline
            res_edge_m = verifier.verify_slice(s_edge_match, compute_file_sha256(s_edge_match))
            self.assertEqual(res_edge_m["speaker_purity"], "match")
            res_edge_b = verifier.verify_slice(s_edge_border, compute_file_sha256(s_edge_border))
            self.assertEqual(res_edge_b["speaker_purity"], "borderline")

    def test_negative_reference_margin_demotes_ambiguous_and_impostor(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref = _write_dummy_wav(tmp / "ref.wav", b"target-speaker")
            neg = _write_dummy_wav(tmp / "neg.wav", b"other-speaker")
            s_clear = _write_dummy_wav(tmp / "clear.wav", b"clear-target")
            s_ambig = _write_dummy_wav(tmp / "ambig.wav", b"ambiguous-mix")
            s_impostor = _write_dummy_wav(tmp / "impostor.wav", b"closer-to-other")

            # Target centroid = [1, 0, 0], negative ref = [0.6, 0.8, 0]
            embs = {
                "ref.wav": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                "neg.wav": np.array([0.6, 0.8, 0.0], dtype=np.float32),
                # Clear target: sim(ref)=0.98, sim(neg)=0.428 -> margin=+0.552 >= 0.15 -> match
                "clear.wav": np.array([0.98, -0.199, 0.0], dtype=np.float32),
                # Ambiguous: sim(ref)=0.88, sim(neg)=0.908? Let's pick exact angles:
                # Angle 30 deg: cos(30)=0.8660 with ref; neg is at ~53.13 deg -> cos(23.13)=0.9196 (impostor)
                # Angle 20 deg: cos(20)=0.9397 with ref; neg at 53.13 deg -> cos(33.13)=0.8374 -> margin=+0.1023 (<0.15, >=0 -> borderline)
                "ambig.wav": _unit_at_angle(math.radians(20.0)),
                "impostor.wav": _unit_at_angle(math.radians(30.0)),
            }

            verifier = SpeakerPurityVerifier(
                cfg={
                    "enabled": True,
                    "min_similarity": 0.65,
                    "mismatch_similarity": 0.45,
                    "min_margin": 0.15,
                },
                cache_dir=tmp / "cache",
                embedder_fn=lambda p: embs[p.name],
            )
            self.assertTrue(verifier.resolve_reference_centroid([ref], negative_paths=[neg]))
            self.assertEqual(verifier.negative_reference_count, 1)

            res_clear = verifier.verify_slice(s_clear, compute_file_sha256(s_clear))
            self.assertEqual(res_clear["speaker_purity"], "match")
            self.assertGreaterEqual(res_clear["speaker_margin"], 0.15)

            res_ambig = verifier.verify_slice(s_ambig, compute_file_sha256(s_ambig))
            self.assertGreaterEqual(res_ambig["speaker_similarity"], 0.65)
            self.assertGreaterEqual(res_ambig["speaker_margin"], 0.0)
            self.assertLess(res_ambig["speaker_margin"], 0.15)
            self.assertEqual(res_ambig["speaker_purity"], "borderline")

            res_impostor = verifier.verify_slice(s_impostor, compute_file_sha256(s_impostor))
            self.assertGreaterEqual(res_impostor["speaker_similarity"], 0.65)
            self.assertLess(res_impostor["speaker_margin"], 0.0)
            self.assertEqual(res_impostor["speaker_purity"], "mismatch")

    def test_sha256_cache_persistence_and_retag_only_without_model_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cache_dir = tmp / "cache"
            ref = _write_dummy_wav(tmp / "ref.wav", b"ref-audio")
            s_cached = _write_dummy_wav(tmp / "cached.wav", b"cached-slice")
            s_uncached = _write_dummy_wav(tmp / "uncached.wav", b"uncached-slice")

            calls = []

            def fake_embedder(path: Path) -> np.ndarray:
                calls.append(path.name)
                if path.name == "ref.wav":
                    return np.array([1.0, 0.0, 0.0], dtype=np.float32)
                return _vec_with_cosine(0.88)

            cfg = {
                "enabled": True,
                "backend": "wavlm_sv",
                "model_id": "test/wavlm-v1",
                "min_similarity": 0.65,
                "mismatch_similarity": 0.45,
                "cache_embeddings": True,
            }

            v1 = SpeakerPurityVerifier(cfg=cfg, cache_dir=cache_dir, embedder_fn=fake_embedder)
            self.assertTrue(v1.resolve_reference_centroid([ref]))
            sha_cached = compute_file_sha256(s_cached)
            res1 = v1.verify_slice(s_cached, sha_cached)
            self.assertEqual(res1["speaker_purity"], "match")
            self.assertFalse(res1["speaker_verify_cached"])
            v1.save_cache()
            v1.release()

            self.assertTrue((cache_dir / SPEAKER_EMBEDDINGS_CACHE_FILENAME).is_file())
            self.assertTrue((cache_dir / SPEAKER_EMBEDDINGS_META_FILENAME).is_file())
            self.assertTrue((cache_dir / SPEAKER_REF_CACHE_FILENAME).is_file())
            self.assertEqual(calls, ["ref.wav", "cached.wav"])

            # Reload in a fresh verifier with embedder_fn=None and ensure SpeakerSimilarityScorer is NEVER called
            with mock.patch(
                "modules.evaluation.tts.audio_metrics.SpeakerSimilarityScorer",
                side_effect=AssertionError("Neural model must not be loaded in cached/retag_only mode!"),
            ):
                v2 = SpeakerPurityVerifier(cfg=cfg, cache_dir=cache_dir, embedder_fn=None)
                self.assertTrue(v2.resolve_reference_centroid([ref], retag_only=True))

                res2_hit = v2.verify_slice(s_cached, sha_cached, retag_only=True)
                self.assertEqual(res2_hit["speaker_purity"], "match")
                self.assertAlmostEqual(res2_hit["speaker_similarity"], 0.88, places=4)
                self.assertTrue(res2_hit["speaker_verify_cached"])

                sha_uncached = compute_file_sha256(s_uncached)
                res2_miss = v2.verify_slice(s_uncached, sha_uncached, retag_only=True)
                self.assertEqual(res2_miss, unknown_speaker_result())

    def test_cache_invalidation_when_model_id_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cache_dir = tmp / "cache"
            ref = _write_dummy_wav(tmp / "ref.wav", b"ref-audio")
            s1 = _write_dummy_wav(tmp / "s1.wav", b"slice-1")
            sha1 = compute_file_sha256(s1)

            v1 = SpeakerPurityVerifier(
                cfg={"backend": "wavlm_sv", "model_id": "model/v1", "cache_embeddings": True},
                cache_dir=cache_dir,
                embedder_fn=lambda p: np.array([1.0, 0.0, 0.0], dtype=np.float32),
            )
            self.assertTrue(v1.resolve_reference_centroid([ref]))
            r1 = v1.verify_slice(s1, sha1)
            self.assertEqual(r1["speaker_purity"], "match")
            v1.save_cache()

            # Change model_id -> cached slice & centroid must be invalidated
            v2_retag = SpeakerPurityVerifier(
                cfg={"backend": "wavlm_sv", "model_id": "model/v2", "cache_embeddings": True},
                cache_dir=cache_dir,
                embedder_fn=None,
            )
            self.assertFalse(v2_retag.has_reference_centroid)
            self.assertEqual(v2_retag.cached_embedding_count, 0)
            self.assertEqual(v2_retag.verify_slice(s1, sha1, retag_only=True), unknown_speaker_result())

            # Recomputing with new model_id uses fresh embedder instead of stale cache
            new_calls = []

            def v2_embedder(path: Path) -> np.ndarray:
                new_calls.append(path.name)
                if path.name == "ref.wav":
                    return np.array([1.0, 0.0, 0.0], dtype=np.float32)
                return _vec_with_cosine(0.20)

            v2 = SpeakerPurityVerifier(
                cfg={"backend": "wavlm_sv", "model_id": "model/v2", "cache_embeddings": True},
                cache_dir=cache_dir,
                embedder_fn=v2_embedder,
            )
            self.assertTrue(v2.resolve_reference_centroid([ref]))
            r2 = v2.verify_slice(s1, sha1)
            self.assertEqual(r2["speaker_purity"], "mismatch")
            self.assertAlmostEqual(r2["speaker_similarity"], 0.20, places=4)
            self.assertFalse(r2["speaker_verify_cached"])
            self.assertEqual(new_calls, ["ref.wav", "s1.wav"])

    def test_graceful_degradation_when_backend_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref = _write_dummy_wav(tmp / "ref.wav", b"ref-audio")
            s1 = _write_dummy_wav(tmp / "s1.wav", b"slice-1")
            sha1 = compute_file_sha256(s1)

            seen_kwargs = {}

            class _UnavailableScorer:
                def __init__(self, *args, **kwargs) -> None:
                    seen_kwargs.update(kwargs)
                    self.available = False
                    self.unavailable_reason = "Mock missing transformers/speechbrain"
                    self.backend_name = "unavailable"
                    self.model_id = None

                def release(self) -> None:
                    pass

            with mock.patch(
                "modules.evaluation.tts.audio_metrics.SpeakerSimilarityScorer",
                _UnavailableScorer,
            ):
                verifier = SpeakerPurityVerifier(
                    cfg={"enabled": True, "backend": "ecapa"},
                    cache_dir=tmp / "cache",
                )
                # Lazy: not loaded yet
                self.assertTrue(verifier.available)
                self.assertFalse(verifier.resolve_reference_centroid([ref]))
                self.assertEqual(seen_kwargs.get("backend"), "speechbrain")
                self.assertFalse(verifier.available)
                self.assertIn("Mock missing", verifier.unavailable_reason or "")
                self.assertEqual(verifier.verify_slice(s1, sha1), unknown_speaker_result())
                verifier.save_cache()
                verifier.release()

            # Also verify backend="none" degrades gracefully without importing scorer
            disabled = SpeakerPurityVerifier(cfg={"backend": "none"}, cache_dir=tmp / "cache2")
            self.assertFalse(disabled.available)
            self.assertIsNotNone(disabled.unavailable_reason)
            self.assertFalse(disabled.resolve_reference_centroid([ref]))
            self.assertEqual(disabled.verify_slice(s1, sha1), unknown_speaker_result())

    def test_zero_or_none_embeddings_return_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref = _write_dummy_wav(tmp / "ref.wav", b"ref-audio")
            s_zero = _write_dummy_wav(tmp / "zero.wav", b"zero-slice")
            s_none = _write_dummy_wav(tmp / "none.wav", b"none-slice")

            embs = {
                "ref.wav": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                "zero.wav": np.zeros(3, dtype=np.float32),
                "none.wav": None,
            }
            verifier = SpeakerPurityVerifier(
                cfg={"enabled": True},
                cache_dir=tmp / "cache",
                embedder_fn=lambda p: embs[p.name],
            )
            self.assertTrue(verifier.resolve_reference_centroid([ref]))
            self.assertEqual(
                verifier.verify_slice(s_zero, compute_file_sha256(s_zero)),
                unknown_speaker_result(),
            )
            self.assertEqual(
                verifier.verify_slice(s_none, compute_file_sha256(s_none)),
                unknown_speaker_result(),
            )

    def test_auto_backend_tries_cached_backend_first_and_invalidates_on_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cache_dir = tmp / "cache"
            ref = _write_dummy_wav(tmp / "ref.wav", b"ref-audio")
            s_cached = _write_dummy_wav(tmp / "cached.wav", b"cached-slice")
            s_new = _write_dummy_wav(tmp / "new.wav", b"new-slice")
            sha_cached = compute_file_sha256(s_cached)

            # Seed cache as if created earlier under backend="auto" resolving to speechbrain (3D embeddings)
            v_seed = SpeakerPurityVerifier(
                cfg={"backend": "auto", "cache_embeddings": True},
                cache_dir=cache_dir,
                embedder_fn=lambda p: np.array([1.0, 0.0, 0.0], dtype=np.float32),
            )
            self.assertTrue(v_seed.resolve_reference_centroid([ref]))
            v_seed.verify_slice(s_cached, sha_cached)
            # Rewrite resolved identity in cache files to speechbrain/ecapa
            v_seed.resolved_backend = "speechbrain"
            v_seed.resolved_model_id = "speechbrain/spkrec-ecapa-voxceleb"
            v_seed._slice_cache_dirty = True
            v_seed._ref_cache_dirty = True
            v_seed.save_cache()

            init_calls = []

            class _FakeFallbackScorer:
                def __init__(self, backend="auto", model_id=None, device="cuda") -> None:
                    init_calls.append((backend, model_id))
                    if backend == "speechbrain":
                        self.available = False
                        self.unavailable_reason = "speechbrain not installed"
                        self.backend_name = "unavailable"
                        self.model_id = None
                    else:
                        self.available = True
                        self.unavailable_reason = None
                        self.backend_name = "wavlm_sv"
                        self.model_id = "microsoft/wavlm-base-plus-sv"

                def extract_embedding(self, wav_path: Path) -> np.ndarray:
                    # Different embedding dimension (4D vs cached 3D)
                    return np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)

                def release(self) -> None:
                    pass

            with mock.patch(
                "modules.evaluation.tts.audio_metrics.SpeakerSimilarityScorer",
                _FakeFallbackScorer,
            ):
                v_auto = SpeakerPurityVerifier(
                    cfg={"backend": "auto", "cache_embeddings": True},
                    cache_dir=cache_dir,
                )
                self.assertEqual(
                    v_auto._loaded_cache_identity,
                    ("speechbrain", "speechbrain/spkrec-ecapa-voxceleb"),
                )
                self.assertTrue(v_auto.has_reference_centroid)
                self.assertGreaterEqual(v_auto.cached_embedding_count, 1)

                # Uncached slice forces _ensure_scorer(): tries speechbrain first, falls back to wavlm_sv,
                # and invalidates stale 3D caches so 4D and 3D embedding spaces are never mixed.
                res = v_auto.verify_slice(s_new, compute_file_sha256(s_new))
                self.assertEqual(res, unknown_speaker_result())
                self.assertEqual(
                    init_calls,
                    [
                        ("speechbrain", "speechbrain/spkrec-ecapa-voxceleb"),
                        ("auto", None),
                    ],
                )
                self.assertFalse(v_auto.has_reference_centroid)
                self.assertNotIn(sha_cached, v_auto._slice_embeddings)
                self.assertEqual(v_auto._negative_embeddings, [])
                self.assertIsNone(v_auto._ref_meta)
                self.assertTrue(v_auto._slice_cache_dirty)
                self.assertTrue(v_auto._ref_cache_dirty)
                self.assertEqual(
                    v_auto._loaded_cache_identity,
                    ("wavlm_sv", "microsoft/wavlm-base-plus-sv"),
                )

    def test_mismatched_slice_cache_and_ref_cache_identities_reject_ref_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cache_dir = tmp / "cache"
            ref = _write_dummy_wav(tmp / "ref.wav", b"ref-audio")
            s1 = _write_dummy_wav(tmp / "s1.wav", b"slice-1")
            sha1 = compute_file_sha256(s1)

            # Write slice cache under wavlm_sv and ref cache under speechbrain
            v_seed = SpeakerPurityVerifier(
                cfg={"backend": "auto", "cache_embeddings": True},
                cache_dir=cache_dir,
                embedder_fn=lambda p: np.array([1.0, 0.0, 0.0], dtype=np.float32),
            )
            self.assertTrue(v_seed.resolve_reference_centroid([ref]))
            v_seed.verify_slice(s1, sha1)

            v_seed.resolved_backend = "wavlm_sv"
            v_seed.resolved_model_id = "microsoft/wavlm-base-plus-sv"
            v_seed._save_slice_cache()

            v_seed.resolved_backend = "speechbrain"
            v_seed.resolved_model_id = "speechbrain/spkrec-ecapa-voxceleb"
            v_seed._save_ref_cache()

            # Loading both must keep slice cache identity and reject the mismatched ref cache
            v_loaded = SpeakerPurityVerifier(
                cfg={"backend": "auto", "cache_embeddings": True},
                cache_dir=cache_dir,
            )
            self.assertEqual(
                v_loaded._loaded_cache_identity,
                ("wavlm_sv", "microsoft/wavlm-base-plus-sv"),
            )
            self.assertIn(sha1, v_loaded._slice_embeddings)
            self.assertFalse(v_loaded.has_reference_centroid)
            self.assertIsNone(v_loaded._ref_meta)


if __name__ == "__main__":
    unittest.main()
