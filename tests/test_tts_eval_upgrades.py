import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import soundfile as sf
import torch

from modules.evaluation.tts import (
    CachedEvalTranscriber,
    CachedReazonSpeechK2Transcriber,
    ModelEvalSpec,
    NaturalnessScorer,
    SpeakerSimilarityScorer,
    center_and_normalize,
    compute_as_norm_score,
    compute_f0_dtw_alignment,
    cosine_similarity,
    extract_jp_accent_phrases,
    is_pyopenjtalk_available,
    l2_normalize,
    render_markdown_report,
    run_tts_benchmark,
)
from modules.evaluation.tts.text_metrics import _pick_onnx_file
from scripts.run_tts_benchmark import _cmd_evaluate, _load_wav_manifest


def _write_pitch_contour_wav(
    path: Path,
    *,
    base_hz: float = 200.0,
    duration_sec: float = 2.0,
    sr: int = 16000,
    amp: float = 0.25,
    semitone_shift: float = 0.0,
) -> Path:
    """Synthesize a frequency-modulated voiced waveform with silent margins."""
    n = int(sr * duration_sec)
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float64)
    norm_t = t / max(duration_sec, 1e-6)
    # Distinct multi-peak pitch contour over normalized time [0, 1]
    contour_st = 3.0 * np.sin(2.0 * np.pi * norm_t) + 1.5 * np.cos(4.0 * np.pi * norm_t)
    inst_freq = base_hz * (2.0 ** ((contour_st + semitone_shift) / 12.0))
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / sr
    wave = (amp * np.sin(phase)).astype(np.float32)
    margin = int(0.08 * sr)
    if len(wave) > margin * 2:
        wave[:margin] = 0.0
        wave[-margin:] = 0.0
    sf.write(str(path), wave, sr, subtype="PCM_16")
    return path


class _FakePrimaryTranscriber:
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    def transcribe_file(self, wav_path: Path, duration_sec: float = 0.0) -> dict:
        text = self.mapping.get(wav_path.stem, "ありがとう")
        return {
            "raw_text": text,
            "canonical_text": text,
            "avg_logprob": -0.15,
            "no_speech_prob": 0.02,
        }

    def release(self) -> None:
        pass


class TestTTSEvalUpgrades(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Reference-Anchored Quality Calibration
    # ------------------------------------------------------------------
    def test_reference_anchored_quality_deltas_with_ground_truth_and_centroid_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            gt_dir = tmp / "gt"
            mod_dir = tmp / "model_a"
            cen_dir = tmp / "centroids"
            gt_dir.mkdir()
            mod_dir.mkdir()
            cen_dir.mkdir()

            gt_wavs = []
            for i in range(2):
                gt_p = _write_pitch_contour_wav(gt_dir / f"u{i}.wav", base_hz=210.0 + i * 10.0)
                _write_pitch_contour_wav(mod_dir / f"u{i}.wav", base_hz=215.0 + i * 10.0)
                gt_wavs.append(gt_p)

            # Case A: Suite WITH gt_wav -> baseline comes from ground_truth
            suite_gt = tmp / "suite_gt.jsonl"
            suite_gt.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "utt_id": f"u{i}",
                            "bucket": "heldout",
                            "text": "こんにちは",
                            "language": "ja",
                            "gt_wav": str(gt_wavs[i]),
                        },
                        ensure_ascii=False,
                    )
                    for i in range(2)
                )
                + "\n",
                encoding="utf-8",
            )

            nat = NaturalnessScorer(
                utmos_fn=lambda p: 3.80 if "gt" in str(p) else 3.50,
                audiobox_fn=lambda p: (
                    {"PQ": 7.20, "PC": 1.5, "CE": 6.40, "CU": 7.0}
                    if "gt" in str(p)
                    else {"PQ": 7.45, "PC": 1.5, "CE": 6.00, "CU": 7.0}
                ),
            )
            res_gt = run_tts_benchmark(
                suite_path=suite_gt,
                model_specs=[ModelEvalSpec(name="model_a", output_dir=mod_dir)],
                skip_asr=True,
                sim_scorer=SpeakerSimilarityScorer(backend="none"),
                nat_scorer=nat,
            )
            baseline_gt = res_gt["reference_quality_baseline"]
            self.assertIsNotNone(baseline_gt)
            self.assertEqual(baseline_gt["source"], "ground_truth")
            self.assertEqual(baseline_gt["n_scored"], 2)
            self.assertAlmostEqual(baseline_gt["utmosv2_mean"], 3.80, places=4)

            ov_a = res_gt["models"][0]["overall"]
            self.assertAlmostEqual(ov_a["utmosv2_delta"], -0.30, places=4)
            self.assertAlmostEqual(ov_a["audiobox_pq_delta"], 0.25, places=4)
            self.assertAlmostEqual(ov_a["audiobox_ce_delta"], -0.40, places=4)

            md = render_markdown_report(
                res_gt,
                {"generated_at_utc": "2026-01-01T00:00:00Z", "python": "3.11", "platform": "linux"},
            )
            self.assertIn("UTMOSv2 Δ", md)
            self.assertIn("-0.300", md)
            self.assertIn("reference_quality_baseline", md)

            # Case B: Authored-only suite (no gt_wav) with 14 centroid_wavs -> samples 10 deterministically
            suite_authored = tmp / "suite_authored.jsonl"
            suite_authored.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "utt_id": f"u{i}",
                            "bucket": "authored",
                            "text": "こんにちは",
                            "language": "ja",
                        },
                        ensure_ascii=False,
                    )
                    for i in range(2)
                )
                + "\n",
                encoding="utf-8",
            )
            centroid_wavs = [
                _write_pitch_contour_wav(cen_dir / f"c_{i:02d}.wav", base_hz=200.0 + i)
                for i in range(14)
            ]
            nat_calls: list[str] = []

            def _utmos_authored(p: Path) -> float:
                nat_calls.append(p.name)
                if "centroids" in str(p):
                    return 4.00
                return 4.12

            nat2 = NaturalnessScorer(
                utmos_fn=_utmos_authored,
                audiobox_fn=lambda p: (
                    {"PQ": 7.0, "PC": 1.0, "CE": 6.5, "CU": 6.8}
                    if "centroids" in str(p)
                    else {"PQ": 7.3, "PC": 1.0, "CE": 6.6, "CU": 6.8}
                ),
            )
            res_auth = run_tts_benchmark(
                suite_path=suite_authored,
                model_specs=[ModelEvalSpec(name="model_a", output_dir=mod_dir)],
                centroid_wavs=centroid_wavs,
                skip_asr=True,
                sim_scorer=SpeakerSimilarityScorer(backend="none"),
                nat_scorer=nat2,
                seed=42,
            )
            baseline_c = res_auth["reference_quality_baseline"]
            self.assertIsNotNone(baseline_c)
            self.assertEqual(baseline_c["source"], "centroid_wavs")
            self.assertEqual(baseline_c["n_scored"], 10)
            self.assertAlmostEqual(baseline_c["utmosv2_mean"], 4.00, places=4)
            ov_auth = res_auth["models"][0]["overall"]
            self.assertAlmostEqual(ov_auth["utmosv2_delta"], 0.12, places=4)
            self.assertAlmostEqual(ov_auth["audiobox_pq_delta"], 0.30, places=4)
            self.assertAlmostEqual(ov_auth["audiobox_ce_delta"], 0.10, places=4)

    # ------------------------------------------------------------------
    # 2. ReDimNet Backend + Cohort Mean Centering & AS-Norm
    # ------------------------------------------------------------------
    def test_redimnet_backend_and_graceful_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wav = _write_pitch_contour_wav(tmp / "clip.wav", duration_sec=1.0, sr=24000)

            class _FakeReDimNet(torch.nn.Module):
                def forward(self, wav_tensor: torch.Tensor) -> torch.Tensor:
                    assert wav_tensor.ndim == 2 and wav_tensor.shape[0] == 1
                    return torch.tensor([[3.0, 4.0, 0.0]], dtype=torch.float32, device=wav_tensor.device)

            with mock.patch("torch.hub.load", return_value=_FakeReDimNet()) as hub_mock:
                scorer = SpeakerSimilarityScorer(backend="redimnet", device="cpu")
                self.assertTrue(scorer.available)
                self.assertEqual(scorer.backend_name, "redimnet")
                self.assertEqual(scorer.model_id, "M:ft_mix:vb2+vox2+cnc")
                hub_mock.assert_called_once_with(
                    "IDRnD/ReDimNet",
                    "ReDimNet",
                    model_name="M",
                    train_type="ft_mix",
                    dataset="vb2+vox2+cnc",
                    trust_repo=True,
                )
                emb = scorer.extract_embedding(wav)
                self.assertIsNotNone(emb)
                self.assertEqual(emb.dtype, np.float32)
                self.assertEqual(emb.shape, (3,))
                np.testing.assert_allclose(emb, np.array([0.6, 0.8, 0.0], dtype=np.float32), atol=1e-5)

            # Invalid model_id format -> graceful unavailable
            bad_spec = SpeakerSimilarityScorer(backend="redimnet", model_id="malformed_id", device="cpu")
            self.assertFalse(bad_spec.available)
            self.assertIsNotNone(bad_spec.unavailable_reason)

            # Hub failure -> graceful unavailable
            with mock.patch("torch.hub.load", side_effect=RuntimeError("offline")):
                offline = SpeakerSimilarityScorer(backend="redimnet", device="cpu")
                self.assertFalse(offline.available)
                self.assertIn("offline", offline.unavailable_reason or "")

    def test_cohort_centering_and_as_norm_recover_positive_margin_on_anisotropic_vectors(self):
        # Anisotropic space where embeddings cluster around hub [1, 0, 0].
        # Rival sits right near the hub; target and generated clip are both on the +y side.
        target = l2_normalize(np.array([0.75, 0.66, 0.0], dtype=np.float32))
        rival = l2_normalize(np.array([0.998, -0.05, 0.0], dtype=np.float32))
        gen = l2_normalize(np.array([0.95, 0.31, 0.0], dtype=np.float32))

        rng = np.random.default_rng(7)
        cohort_list = []
        for _ in range(30):
            v = np.array(
                [1.0, rng.normal(0.0, 0.12), rng.normal(0.0, 0.12)],
                dtype=np.float32,
            )
            cohort_list.append(l2_normalize(v))
        cohort = np.stack(cohort_list, axis=0)
        cohort_mean = np.mean(cohort, axis=0).astype(np.float32)

        raw_margin = cosine_similarity(gen, target) - cosine_similarity(gen, rival)
        self.assertLess(raw_margin, 0.0)

        gen_c = center_and_normalize(gen, cohort_mean)
        target_c = center_and_normalize(target, cohort_mean)
        rival_c = center_and_normalize(rival, cohort_mean)
        centered_margin = cosine_similarity(gen_c, target_c) - cosine_similarity(gen_c, rival_c)
        self.assertGreater(centered_margin, 1.0)

        as_target = compute_as_norm_score(gen, target, cohort, top_k=20)
        as_rival = compute_as_norm_score(gen, rival, cohort, top_k=20)
        self.assertIsNotNone(as_target)
        self.assertIsNotNone(as_rival)
        self.assertGreater(as_target - as_rival, 0.0)

        # Edge cases: empty / too-small / constant cohort
        self.assertIsNone(compute_as_norm_score(gen, target, np.zeros((0, 3), dtype=np.float32)))
        self.assertIsNone(compute_as_norm_score(gen, target, np.ones((1, 3), dtype=np.float32)))
        identical_cohort = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (10, 1))
        self.assertIsNone(compute_as_norm_score(gen, target, identical_cohort))

        # End-to-end runner integration with cohort_wavs + other_centroid_wavs
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for sub in ("target", "rival", "model_a", "cohort"):
                (tmp / sub).mkdir()
            t_wav = _write_pitch_contour_wav(tmp / "target" / "t0.wav", base_hz=180.0, duration_sec=0.5)
            r_wav = _write_pitch_contour_wav(tmp / "rival" / "r0.wav", base_hz=190.0, duration_sec=0.5)
            m_wav = _write_pitch_contour_wav(tmp / "model_a" / "u0.wav", base_hz=200.0, duration_sec=0.5)
            c_wavs = [
                _write_pitch_contour_wav(
                    tmp / "cohort" / f"c{i:02d}.wav",
                    base_hz=210.0 + i * 2.0,
                    duration_sec=0.5,
                )
                for i in range(len(cohort_list))
            ]

            emb_map: dict[str, np.ndarray] = {
                str(t_wav): target,
                str(r_wav): rival,
                str(m_wav): gen,
                **{str(p): cohort_list[i] for i, p in enumerate(c_wavs)},
            }
            suite_p = tmp / "suite.jsonl"
            suite_p.write_text(
                json.dumps({"utt_id": "u0", "bucket": "ja", "text": "テスト", "language": "ja"}) + "\n",
                encoding="utf-8",
            )
            res = run_tts_benchmark(
                suite_path=suite_p,
                model_specs=[ModelEvalSpec(name="model_a", output_dir=tmp / "model_a")],
                centroid_wavs=[t_wav],
                other_centroid_wavs={"rival": [r_wav]},
                cohort_wavs=c_wavs,
                skip_asr=True,
                sim_scorer=SpeakerSimilarityScorer(backend="redimnet", embedder_fn=lambda p: emb_map[str(p)]),
                nat_scorer=NaturalnessScorer(),
            )
            ov = res["models"][0]["overall"]
            self.assertEqual(res["cohort_wav_count"], len(c_wavs))
            self.assertLess(ov["speaker_margin_mean"], 0.0)
            self.assertGreater(ov["speaker_margin_centered_mean"], 1.0)
            self.assertGreater(ov["speaker_margin_asnorm_mean"], 0.0)
            self.assertIsNotNone(ov["sim_centroid_asnorm_mean"])

    # ------------------------------------------------------------------
    # 3. Secondary Japanese ASR (ReazonSpeech-k2 CPU)
    # ------------------------------------------------------------------
    def test_secondary_asr_reazonspeech_k2_metrics_cache_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mod_dir = tmp / "model_a"
            mod_dir.mkdir()
            w0 = _write_pitch_contour_wav(mod_dir / "u0.wav", duration_sec=1.0)
            w1 = _write_pitch_contour_wav(mod_dir / "u1.wav", duration_sec=1.1)

            suite_p = tmp / "suite.jsonl"
            suite_p.write_text(
                "\n".join(
                    [
                        json.dumps({"utt_id": "u0", "bucket": "ja", "text": "ありがとう", "language": "ja"}, ensure_ascii=False),
                        json.dumps({"utt_id": "u1", "bucket": "ja", "text": "おはよう", "language": "ja"}, ensure_ascii=False),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # Primary ASR: perfect on both u0 and u1 (CER_reading = 0.0)
            pri_tr = CachedEvalTranscriber(
                transcriber=_FakePrimaryTranscriber({"u0": "ありがとう", "u1": "おはよう"})
            )
            # Secondary ASR: agrees on u0, fails completely on u1 (disagreement > 0.10)
            sec_calls: list[str] = []
            sec_cache = tmp / "sec_cache.json"

            def _sec_fn(p: Path) -> str:
                sec_calls.append(p.name)
                return "ありがとう" if p.stem == "u0" else "ぜんぜんちがう"

            sec_tr = CachedReazonSpeechK2Transcriber(cache_path=sec_cache, transcribe_fn=_sec_fn)
            self.assertTrue(sec_tr.available)

            res = run_tts_benchmark(
                suite_path=suite_p,
                model_specs=[ModelEvalSpec(name="model_a", output_dir=mod_dir)],
                transcriber=pri_tr,
                secondary_transcriber=sec_tr,
                sim_scorer=SpeakerSimilarityScorer(backend="none"),
                nat_scorer=NaturalnessScorer(),
            )
            self.assertEqual(len(sec_calls), 2)
            ov = res["models"][0]["overall"]
            self.assertAlmostEqual(ov["cer_reading_micro"], 0.0, places=5)
            self.assertGreater(ov["cer_reading_secondary_micro"], 0.3)
            self.assertAlmostEqual(
                ov["cer_reading_max_micro"], ov["cer_reading_secondary_micro"], places=5
            )
            self.assertAlmostEqual(ov["asr_disagreement_rate"], 0.5, places=5)

            utts = {u["utt_id"]: u for u in res["models"][0]["utterances"]}
            self.assertFalse(utts["u0"]["asr_disagreement"])
            self.assertTrue(utts["u1"]["asr_disagreement"])

            md = render_markdown_report(
                res,
                {"generated_at_utc": "2026-01-01T00:00:00Z", "python": "3.11", "platform": "linux"},
            )
            self.assertIn("CER Read (2nd)", md)
            self.assertIn("CER Read (Max)", md)
            self.assertIn("ASR Disagree", md)

            # Cache reload check -> zero new calls
            sec_calls_2: list[str] = []
            sec_tr_reloaded = CachedReazonSpeechK2Transcriber(
                cache_path=sec_cache,
                transcribe_fn=lambda p: (sec_calls_2.append(p.name), "SHOULD_NOT_RUN")[1],
            )
            self.assertEqual(sec_tr_reloaded.transcribe(w0), "ありがとう")
            self.assertEqual(sec_tr_reloaded.transcribe(w1), "ぜんぜんちがう")
            self.assertEqual(len(sec_calls_2), 0)

            # Graceful fallback when sherpa_onnx is missing
            with mock.patch.dict(sys.modules, {"sherpa_onnx": None}):
                unavail = CachedReazonSpeechK2Transcriber(model_dir=tmp / "nonexistent")
                self.assertFalse(unavail.available)
                self.assertIsNotNone(unavail.unavailable_reason)
                self.assertIsNone(unavail.transcribe(w0))

    # ------------------------------------------------------------------
    # 4. Held-Out Parallel Prosody (F0 DTW) & Japanese Accent-Nucleus Helper
    # ------------------------------------------------------------------
    def test_f0_dtw_alignment_time_stretch_and_semitone_shift(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            gt_wav = _write_pitch_contour_wav(tmp / "gt.wav", base_hz=200.0, duration_sec=2.0)
            stretched_wav = _write_pitch_contour_wav(
                tmp / "stretched.wav", base_hz=200.0, duration_sec=2.4
            )
            shifted_wav = _write_pitch_contour_wav(
                tmp / "shifted.wav", base_hz=200.0, duration_sec=2.3, semitone_shift=3.0
            )
            silent_wav = tmp / "silent.wav"
            sf.write(str(silent_wav), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")

            # Identical contour with 1.2x time stretch
            dtw_stretch = compute_f0_dtw_alignment(stretched_wav, gt_wav)
            self.assertIsNotNone(dtw_stretch["f0_corr_dtw"])
            self.assertIsNotNone(dtw_stretch["f0_rmse_dtw_st"])
            self.assertGreater(dtw_stretch["f0_corr_dtw"], 0.90)
            self.assertLess(dtw_stretch["f0_rmse_dtw_st"], 0.6)

            # Same contour shifted by +3.0 semitones and time-stretched
            dtw_shift = compute_f0_dtw_alignment(shifted_wav, gt_wav)
            self.assertIsNotNone(dtw_shift["f0_corr_dtw"])
            self.assertIsNotNone(dtw_shift["f0_rmse_dtw_st"])
            self.assertGreater(dtw_shift["f0_corr_dtw"], 0.90)
            self.assertAlmostEqual(dtw_shift["f0_rmse_dtw_st"], 3.0, delta=0.4)

            # Silent audio safely returns None
            dtw_silent = compute_f0_dtw_alignment(silent_wav, gt_wav)
            self.assertIsNone(dtw_silent["f0_corr_dtw"])
            self.assertIsNone(dtw_silent["f0_rmse_dtw_st"])

            # Wired end-to-end through runner
            mod_dir = tmp / "model_a"
            mod_dir.mkdir()
            _write_pitch_contour_wav(mod_dir / "u0.wav", base_hz=200.0, duration_sec=2.4)
            suite_p = tmp / "suite.jsonl"
            suite_p.write_text(
                json.dumps(
                    {
                        "utt_id": "u0",
                        "bucket": "heldout",
                        "text": "テスト",
                        "language": "ja",
                        "gt_wav": str(gt_wav),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            res = run_tts_benchmark(
                suite_path=suite_p,
                model_specs=[ModelEvalSpec(name="model_a", output_dir=mod_dir)],
                skip_asr=True,
                sim_scorer=SpeakerSimilarityScorer(backend="none"),
                nat_scorer=NaturalnessScorer(),
            )
            ov = res["models"][0]["overall"]
            self.assertIsNotNone(ov["f0_corr_dtw_mean"])
            self.assertGreater(ov["f0_corr_dtw_mean"], 0.90)
            self.assertLess(ov["f0_rmse_dtw_st_mean"], 0.6)

            md = render_markdown_report(
                res,
                {"generated_at_utc": "2026-01-01T00:00:00Z", "python": "3.11", "platform": "linux"},
            )
            self.assertIn("F0 DTW r", md)
            self.assertIn("F0 DTW RMSE (st)", md)

    def test_extract_jp_accent_phrases_and_unavailable_fallback(self):
        if is_pyopenjtalk_available():
            phrases = extract_jp_accent_phrases("橋と箸と端")
            self.assertIsNotNone(phrases)
            self.assertEqual(len(phrases), 3)
            self.assertEqual(phrases[0]["mora_count"], 3)
            self.assertEqual(phrases[1]["mora_count"], 3)
            self.assertNotEqual(phrases[0]["accent_nucleus"], phrases[1]["accent_nucleus"])
            self.assertEqual(extract_jp_accent_phrases("   "), [])

        with mock.patch("modules.evaluation.tts.text_metrics._get_pyopenjtalk", return_value=None):
            self.assertIsNone(extract_jp_accent_phrases("こんにちは"))

    def test_load_wav_manifest_formats(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            w = _write_pitch_contour_wav(tmp / "a.wav", duration_sec=0.3)

            m1 = tmp / "m1.json"
            m1.write_text(json.dumps({"wavs": [str(w)]}), encoding="utf-8")
            self.assertEqual(_load_wav_manifest(m1), [w])

            m2 = tmp / "m2.json"
            m2.write_text(json.dumps({"clips": [{"wav_path": "a.wav"}]}), encoding="utf-8")
            self.assertEqual(_load_wav_manifest(m2), [w.resolve()])

            m3 = tmp / "m3.json"
            m3.write_text(json.dumps({"centroid_wavs": [str(w)]}), encoding="utf-8")
            self.assertEqual(_load_wav_manifest(m3), [w])

    # ------------------------------------------------------------------
    # 5. Regression Tests (P1 & P2 Fixes)
    # ------------------------------------------------------------------
    def test_reazonspeech_k2_padding_none_callback_pick_onnx_and_offline_first(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wav = _write_pitch_contour_wav(tmp / "sample.wav", duration_sec=0.5, sr=16000)

            # 1) _pick_onnx_file prefers fp32 over .int8.onnx
            model_dir = tmp / "model"
            model_dir.mkdir()
            (model_dir / "encoder-epoch-99-avg-1.int8.onnx").write_bytes(b"int8")
            (model_dir / "encoder-epoch-99-avg-1.onnx").write_bytes(b"fp32")
            (model_dir / "decoder-epoch-99-avg-1.int8.onnx").write_bytes(b"int8")
            (model_dir / "decoder-epoch-99-avg-1.onnx").write_bytes(b"fp32")
            (model_dir / "joiner-epoch-99-avg-1.int8.onnx").write_bytes(b"int8")
            (model_dir / "joiner-epoch-99-avg-1.onnx").write_bytes(b"fp32")
            (model_dir / "tokens.txt").write_text("<blk> 0\n", encoding="utf-8")

            self.assertEqual(_pick_onnx_file(model_dir, "encoder").name, "encoder-epoch-99-avg-1.onnx")
            self.assertEqual(_pick_onnx_file(model_dir, "decoder").name, "decoder-epoch-99-avg-1.onnx")
            self.assertEqual(_pick_onnx_file(model_dir, "joiner").name, "joiner-epoch-99-avg-1.onnx")

            # 2) Verify 0.9s zero-padding on both ends before stream.accept_waveform
            accepted: list[tuple[int, np.ndarray]] = []

            class _FakeStream:
                def __init__(self) -> None:
                    self.result = SimpleNamespace(text="テスト")

                def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
                    accepted.append((sr, np.asarray(samples, dtype=np.float32).copy()))

            class _FakeRecognizer:
                def create_stream(self) -> _FakeStream:
                    return _FakeStream()

                def decode_stream(self, stream: _FakeStream) -> None:
                    pass

            fake_sherpa = SimpleNamespace(
                OfflineRecognizer=SimpleNamespace(
                    from_transducer=mock.MagicMock(return_value=_FakeRecognizer())
                )
            )
            cache_file = tmp / "k2_cache.json"
            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}):
                tr = CachedReazonSpeechK2Transcriber(cache_path=cache_file, model_dir=model_dir)
                self.assertTrue(tr.available)
                text = tr.transcribe(wav)
                tr.save_cache()

            self.assertEqual(text, "テスト")
            self.assertEqual(len(accepted), 1)
            sr_used, padded = accepted[0]
            self.assertEqual(sr_used, 16000)
            pad_samples = int(0.9 * 16000)
            expected_len = int(0.5 * 16000) + 2 * pad_samples
            self.assertEqual(len(padded), expected_len)
            np.testing.assert_array_equal(padded[:pad_samples], np.zeros(pad_samples, dtype=np.float32))
            np.testing.assert_array_equal(padded[-pad_samples:], np.zeros(pad_samples, dtype=np.float32))
            self.assertGreater(float(np.max(np.abs(padded[pad_samples:-pad_samples]))), 0.05)

            # Cache key uses bumped pad09 suffix
            saved_cache = json.loads(cache_file.read_text(encoding="utf-8"))
            self.assertTrue(any(k.endswith(":reazonspeech-k2-v2-pad09") for k in saved_cache.keys()))

            # 3) transcribe_fn returning None produces "" (not "None")
            tr_none = CachedReazonSpeechK2Transcriber(transcribe_fn=lambda _p: None)
            self.assertEqual(tr_none.transcribe(wav), "")

            # 4) Offline-first snapshot_download fallback passes allow_patterns & ignore_patterns
            snap_mock = mock.MagicMock(side_effect=[RuntimeError("not cached"), str(model_dir)])
            fake_hf = SimpleNamespace(snapshot_download=snap_mock)
            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa, "huggingface_hub": fake_hf}):
                tr_dl = CachedReazonSpeechK2Transcriber()
                self.assertTrue(tr_dl.available)
            self.assertEqual(snap_mock.call_count, 2)
            self.assertEqual(
                snap_mock.call_args_list[0],
                mock.call("reazon-research/reazonspeech-k2-v2", local_files_only=True),
            )
            self.assertEqual(
                snap_mock.call_args_list[1],
                mock.call(
                    "reazon-research/reazonspeech-k2-v2",
                    allow_patterns=["tokens.txt", "encoder*.onnx", "decoder*.onnx", "joiner*.onnx"],
                    ignore_patterns=["*.int8.onnx"],
                ),
            )

    def test_secondary_asr_skipped_for_non_japanese_utterances(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mod_dir = tmp / "model_a"
            mod_dir.mkdir()
            _write_pitch_contour_wav(mod_dir / "u_en.wav", duration_sec=0.8)
            _write_pitch_contour_wav(mod_dir / "u_ja.wav", duration_sec=0.8)

            suite_p = tmp / "suite.jsonl"
            suite_p.write_text(
                "\n".join(
                    [
                        json.dumps({"utt_id": "u_en", "bucket": "en", "text": "hello world", "language": "en"}),
                        json.dumps({"utt_id": "u_ja", "bucket": "ja", "text": "こんにちは", "language": "ja"}, ensure_ascii=False),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            sec_called: list[str] = []
            sec_tr = CachedReazonSpeechK2Transcriber(
                transcribe_fn=lambda p: (sec_called.append(p.stem), "こんにちは")[1]
            )
            pri_tr = CachedEvalTranscriber(
                transcriber=_FakePrimaryTranscriber({"u_en": "hello world", "u_ja": "こんにちは"})
            )
            res = run_tts_benchmark(
                suite_path=suite_p,
                model_specs=[ModelEvalSpec(name="model_a", output_dir=mod_dir)],
                transcriber=pri_tr,
                secondary_transcriber=sec_tr,
                sim_scorer=SpeakerSimilarityScorer(backend="none"),
                nat_scorer=NaturalnessScorer(),
            )
            self.assertEqual(sec_called, ["u_ja"])
            utts = {u["utt_id"]: u for u in res["models"][0]["utterances"]}
            self.assertNotIn("asr_hypothesis_secondary", utts["u_en"])
            self.assertEqual(utts["u_ja"]["asr_hypothesis_secondary"], "こんにちは")

    def test_reference_quality_baseline_centroid_fallback_when_gt_unscored_and_gt_topup_to_10(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            gt_dir = tmp / "gt"
            mod_dir = tmp / "model_a"
            cen_dir = tmp / "centroids"
            gt_dir.mkdir()
            mod_dir.mkdir()
            cen_dir.mkdir()

            # Case 1: Mixed bucket where GT item is NOT selected by naturalness_per_bucket=1
            # so ground_truth has n_scored == 0 -> must fall back to centroid_wavs!
            gt_wav = _write_pitch_contour_wav(gt_dir / "u00.wav", duration_sec=0.6)
            cen_wav = _write_pitch_contour_wav(cen_dir / "c00.wav", duration_sec=0.6)
            suite_rows = []
            for i in range(10):
                uid = f"u{i:02d}"
                _write_pitch_contour_wav(mod_dir / f"{uid}.wav", duration_sec=0.6)
                row = {"utt_id": uid, "bucket": "mixed", "text": "テスト", "language": "ja"}
                if i == 0:
                    row["gt_wav"] = str(gt_wav)
                suite_rows.append(row)

            # Pick a seed where rng.choice(sorted(ids), 1) does NOT choose "u00"
            chosen_seed = 42
            for cand_seed in range(100):
                pick = str(np.random.default_rng(cand_seed).choice([f"u{i:02d}" for i in range(10)], 1, replace=False)[0])
                if pick != "u00":
                    chosen_seed = cand_seed
                    break

            suite_mixed = tmp / "suite_mixed.jsonl"
            suite_mixed.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in suite_rows) + "\n",
                encoding="utf-8",
            )
            nat1 = NaturalnessScorer(
                utmos_fn=lambda p: 3.9 if "centroids" in str(p) else 3.5,
                audiobox_fn=lambda p: {"PQ": 7.5, "PC": 1.0, "CE": 5.5, "CU": 6.0},
            )
            res1 = run_tts_benchmark(
                suite_path=suite_mixed,
                model_specs=[ModelEvalSpec(name="model_a", output_dir=mod_dir)],
                centroid_wavs=[cen_wav],
                skip_asr=True,
                sim_scorer=SpeakerSimilarityScorer(backend="none"),
                nat_scorer=nat1,
                naturalness_per_bucket=1,
                seed=chosen_seed,
            )
            self.assertEqual(res1["reference_quality_baseline"]["source"], "centroid_wavs")
            self.assertEqual(res1["reference_quality_baseline"]["n_scored"], 1)
            self.assertAlmostEqual(res1["reference_quality_baseline"]["utmosv2_mean"], 3.9, places=4)
            self.assertAlmostEqual(res1["models"][0]["overall"]["utmosv2_delta"], -0.4, places=4)

            # Case 2: 12 GT clips with naturalness_per_bucket=2 -> scores 2 in GT batch,
            # then tops up 8 more deterministic GT clips without re-scoring the 2 already scored!
            gt2_dir = tmp / "gt12"
            mod2_dir = tmp / "mod12"
            gt2_dir.mkdir()
            mod2_dir.mkdir()
            rows12 = []
            for i in range(12):
                uid = f"g{i:02d}"
                gp = _write_pitch_contour_wav(gt2_dir / f"{uid}.wav", base_hz=190.0 + i, duration_sec=0.5)
                _write_pitch_contour_wav(mod2_dir / f"{uid}.wav", base_hz=200.0 + i, duration_sec=0.5)
                rows12.append({"utt_id": uid, "bucket": "heldout", "text": "テスト", "language": "ja", "gt_wav": str(gp)})
            suite12 = tmp / "suite12.jsonl"
            suite12.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows12) + "\n",
                encoding="utf-8",
            )
            scored_gt_paths: list[str] = []

            def _track_utmos(p: Path) -> float:
                if "gt12" in str(p):
                    scored_gt_paths.append(p.name)
                    return 3.2
                return 3.0

            nat2 = NaturalnessScorer(utmos_fn=_track_utmos)
            res2 = run_tts_benchmark(
                suite_path=suite12,
                model_specs=[ModelEvalSpec(name="model_a", output_dir=mod2_dir)],
                skip_asr=True,
                sim_scorer=SpeakerSimilarityScorer(backend="none"),
                nat_scorer=nat2,
                naturalness_per_bucket=2,
                seed=42,
            )
            self.assertEqual(res2["reference_quality_baseline"]["source"], "ground_truth")
            self.assertEqual(res2["reference_quality_baseline"]["n_scored"], 10)
            self.assertEqual(len(scored_gt_paths), 10)
            self.assertEqual(len(set(scored_gt_paths)), 10)  # zero redundant work

    def test_load_wav_manifest_prefers_manifest_dir_and_cli_rejects_empty_or_missing_cohort(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cwd_dir = tmp / "cwd_dir"
            sub_dir = tmp / "sub_dir"
            cwd_dir.mkdir()
            sub_dir.mkdir()
            _write_pitch_contour_wav(cwd_dir / "same.wav", duration_sec=0.3)
            sub_wav = _write_pitch_contour_wav(sub_dir / "same.wav", duration_sec=0.3)
            manifest = sub_dir / "manifest.json"
            manifest.write_text(json.dumps({"wavs": ["same.wav"]}), encoding="utf-8")

            prev_cwd = os.getcwd()
            try:
                os.chdir(cwd_dir)
                resolved = _load_wav_manifest(manifest)
            finally:
                os.chdir(prev_cwd)
            self.assertEqual(resolved, [sub_wav.resolve()])

            # CLI _cmd_evaluate raises ValueError on empty / bad-key / missing --cohort-manifest
            empty_cohort = tmp / "empty_cohort.json"
            empty_cohort.write_text(json.dumps({"wrong_key": ["same.wav"]}), encoding="utf-8")
            base_args = SimpleNamespace(
                centroid_manifest=None,
                cohort_manifest=str(empty_cohort),
                model=[],
                output_dir=str(tmp / "out"),
                asr_cache=None,
                other_centroid=[],
                suite=str(tmp / "suite.jsonl"),
            )
            with self.assertRaises(ValueError):
                _cmd_evaluate(base_args)

            missing_args = SimpleNamespace(**{**base_args.__dict__, "cohort_manifest": str(tmp / "missing.json")})
            with self.assertRaises(ValueError):
                _cmd_evaluate(missing_args)

    def test_f0_dtw_constant_pitch_invalid_bounds_and_long_clip_downsampling(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sr = 16000
            t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float64)
            w200 = tmp / "const200.wav"
            w220 = tmp / "const220.wav"
            sf.write(str(w200), (0.25 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32), sr, subtype="PCM_16")
            sf.write(str(w220), (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr, subtype="PCM_16")

            # Constant-pitch sine waves -> f0_corr_dtw is None, f0_rmse_dtw_st ≈ 12*log2(220/200) ≈ 1.65
            dtw_flat = compute_f0_dtw_alignment(w220, w200)
            self.assertIsNone(dtw_flat["f0_corr_dtw"])
            self.assertIsNotNone(dtw_flat["f0_rmse_dtw_st"])
            self.assertAlmostEqual(dtw_flat["f0_rmse_dtw_st"], 1.65, delta=0.15)

            # f0_min_hz=0 or f0_max_hz <= f0_min_hz -> safe None dict (no ZeroDivisionError)
            self.assertEqual(
                compute_f0_dtw_alignment(w220, w200, f0_min_hz=0.0, f0_max_hz=550.0),
                {"f0_corr_dtw": None, "f0_rmse_dtw_st": None},
            )
            self.assertEqual(
                compute_f0_dtw_alignment(w220, w200, f0_min_hz=400.0, f0_max_hz=300.0),
                {"f0_corr_dtw": None, "f0_rmse_dtw_st": None},
            )

            # >15s clips downsample uniformly rather than failing or truncating tails
            long_gt = _write_pitch_contour_wav(tmp / "long_gt.wav", base_hz=200.0, duration_sec=16.5)
            long_gen = _write_pitch_contour_wav(tmp / "long_gen.wav", base_hz=200.0, duration_sec=18.0)
            dtw_long = compute_f0_dtw_alignment(long_gen, long_gt)
            self.assertIsNotNone(dtw_long["f0_corr_dtw"])
            self.assertGreater(dtw_long["f0_corr_dtw"], 0.90)
            self.assertIsNotNone(dtw_long["f0_rmse_dtw_st"])
            self.assertLess(dtw_long["f0_rmse_dtw_st"], 0.6)

    def test_single_clip_cohort_skips_centering_and_zero_vector_cosine_returns_none(self):
        # cosine_similarity returns None on zero vectors
        v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        z = np.zeros(3, dtype=np.float32)
        self.assertIsNone(cosine_similarity(z, v))
        self.assertIsNone(cosine_similarity(v, z))
        self.assertIsNone(cosine_similarity(z, z))

        # 1-clip cohort does not produce degenerate centering
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for sub in ("target", "model_a", "cohort"):
                (tmp / sub).mkdir()
            t_wav = _write_pitch_contour_wav(tmp / "target" / "t0.wav", duration_sec=0.5)
            m_wav = _write_pitch_contour_wav(tmp / "model_a" / "u0.wav", duration_sec=0.5)
            c_wav = _write_pitch_contour_wav(tmp / "cohort" / "c0.wav", duration_sec=0.5)
            suite_p = tmp / "suite.jsonl"
            suite_p.write_text(
                json.dumps({"utt_id": "u0", "bucket": "ja", "text": "テスト", "language": "ja"}) + "\n",
                encoding="utf-8",
            )
            emb_map = {
                str(t_wav): np.array([1.0, 0.0, 0.0], dtype=np.float32),
                str(m_wav): np.array([0.8, 0.6, 0.0], dtype=np.float32),
                str(c_wav): np.array([0.8, 0.6, 0.0], dtype=np.float32),
            }
            res = run_tts_benchmark(
                suite_path=suite_p,
                model_specs=[ModelEvalSpec(name="model_a", output_dir=tmp / "model_a")],
                centroid_wavs=[t_wav],
                cohort_wavs=[c_wav],
                skip_asr=True,
                sim_scorer=SpeakerSimilarityScorer(backend="redimnet", embedder_fn=lambda p: emb_map[str(p)]),
                nat_scorer=NaturalnessScorer(),
            )
            ov = res["models"][0]["overall"]
            self.assertIsNone(ov["sim_centroid_centered_mean"])
            self.assertIsNone(ov["sim_centroid_asnorm_mean"])


if __name__ == "__main__":
    unittest.main()
