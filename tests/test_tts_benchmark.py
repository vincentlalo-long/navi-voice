import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from modules.evaluation.tts.runner import _aggregate_item_rows
from modules.evaluation.tts import (
    CachedEvalTranscriber,
    ModelEvalSpec,
    NaturalnessScorer,
    SpeakerSimilarityScorer,
    build_eval_suite_from_processed,
    compute_intelligibility_metrics,
    compute_prosody_alignment,
    evaluate_audio_dsp,
    levenshtein_counts,
    normalize_for_eval,
    run_tts_benchmark,
    write_tts_benchmark_report,
)


def _write_tone_wav(
    path: Path,
    *,
    freq_hz: float = 220.0,
    duration_sec: float = 2.5,
    sr: int = 24000,
    amp: float = 0.25,
    f0_mod_hz: float = 15.0,
) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    # Frequency-modulated tone with 100ms silent margins for CLEAN boundary detection
    inst_freq = freq_hz + f0_mod_hz * np.sin(2.0 * np.pi * 1.5 * t)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / sr
    wave = (amp * np.sin(phase)).astype(np.float32)
    margin = int(0.1 * sr)
    if len(wave) > margin * 2:
        wave[:margin] = 0.0
        wave[-margin:] = 0.0
    sf.write(str(path), wave, sr, subtype="PCM_16")
    return path


class _FakeHardenedTranscriber:
    def __init__(self, text_by_stem: dict[str, str]) -> None:
        self.text_by_stem = text_by_stem
        self.calls: list[str] = []

    def transcribe_file(self, wav_path: Path, duration_sec: float = 0.0) -> dict:
        self.calls.append(wav_path.name)
        text = self.text_by_stem.get(wav_path.stem, "ありがとう")
        return {
            "raw_text": text,
            "canonical_text": text,
            "avg_logprob": -0.18,
            "no_speech_prob": 0.05,
        }

    def release(self) -> None:
        pass


class TestTTSBenchmark(unittest.TestCase):
    def test_levenshtein_and_japanese_intelligibility_metrics(self):
        counts = levenshtein_counts(list("kitten"), list("sitting"))
        self.assertEqual(counts["edits"], 3)
        self.assertEqual(counts["ref_len"], 6)

        # Japanese Hiragana vs Katakana mismatch should have 0 reading CER even in fallback mode
        self.assertEqual(normalize_for_eval("ねえ〜！！", language="ja"), "ねえー")
        res = compute_intelligibility_metrics("ありがとう！", "アリガトウ。", language="ja")
        self.assertGreater(res["cer_surface"], 0.0)
        self.assertAlmostEqual(res["cer_reading"], 0.0, places=5)
        self.assertFalse(res["catastrophic_failure"] is False and res["cer_surface"] > 0.5)

        # Catastrophic failure (>50% CER)
        bad = compute_intelligibility_metrics("理論的には可能よ", "全然違う文章です", language="ja")
        self.assertTrue(bad["catastrophic_failure"])

        # English word-level WER
        en_res = compute_intelligibility_metrics("Hello, world!", "hello word", language="en")
        self.assertAlmostEqual(en_res["wer"], 0.5, places=4)
        self.assertIsNone(en_res["cer_reading"])

    def test_cached_eval_transcriber_reuses_sha256_disk_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wav = _write_tone_wav(tmp / "utt_01.wav")
            cache_path = tmp / "asr_cache.json"
            fake = _FakeHardenedTranscriber({"utt_01": "テスト成功"})

            tr1 = CachedEvalTranscriber(
                model_size="large-v3",
                device="cpu",
                cache_path=cache_path,
                transcriber=fake,
            )
            d1 = tr1.transcribe(wav, duration_sec=2.5, language="ja")
            d2 = tr1.transcribe(wav, duration_sec=2.5, language="ja")
            tr1.save_cache()
            self.assertEqual(d1["canonical_text"], "テスト成功")
            self.assertEqual(d2["canonical_text"], "テスト成功")
            self.assertEqual(len(fake.calls), 1)

            # New instance reloads cache from disk -> zero new calls
            fake2 = _FakeHardenedTranscriber({"utt_01": "SHOULD_NOT_BE_CALLED"})
            tr2 = CachedEvalTranscriber(
                model_size="large-v3",
                device="cpu",
                cache_path=cache_path,
                transcriber=fake2,
            )
            d3 = tr2.transcribe(wav, duration_sec=2.5, language="ja")
            self.assertEqual(d3["canonical_text"], "テスト成功")
            self.assertEqual(len(fake2.calls), 0)

    def test_dsp_prosody_alignment_and_similarity_ceiling(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            gt_wav = _write_tone_wav(tmp / "gt.wav", freq_hz=200.0, duration_sec=2.0)
            gen_wav = _write_tone_wav(tmp / "gen.wav", freq_hz=200.0 * (2 ** (2 / 12)), duration_sec=2.4)

            gt_dsp = evaluate_audio_dsp(gt_wav)
            gen_dsp = evaluate_audio_dsp(gen_wav)
            align = compute_prosody_alignment(gen_dsp, gt_dsp)
            self.assertAlmostEqual(align["duration_ratio"], 1.2, places=2)
            if align["delta_f0_st"] is not None:
                self.assertAlmostEqual(align["delta_f0_st"], 2.0, delta=0.6)

            # Graceful unavailable when disabled
            disabled_sim = SpeakerSimilarityScorer(backend="none")
            self.assertFalse(disabled_sim.available)
            self.assertIsNone(disabled_sim.extract_embedding(gt_wav))

            # Mock embedder checks centroid + leave-one-out Human Ceiling
            c1 = _write_tone_wav(tmp / "c1.wav", freq_hz=210.0)
            c2 = _write_tone_wav(tmp / "c2.wav", freq_hz=215.0)
            c3 = _write_tone_wav(tmp / "c3.wav", freq_hz=220.0)
            embs = {
                "c1.wav": np.array([1.0, 0.0, 0.0]),
                "c2.wav": np.array([0.9, 0.1, 0.0]),
                "c3.wav": np.array([0.95, 0.05, 0.0]),
            }
            sim = SpeakerSimilarityScorer(embedder_fn=lambda p: embs[p.name])
            self.assertTrue(sim.available)
            ceiling = sim.compute_leave_one_out_ceiling([c1, c2, c3])
            self.assertIsNotNone(ceiling)
            self.assertGreater(ceiling, 0.99)

    def test_build_eval_suite_disjoint_sets_and_end_to_end_benchmark_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            processed = tmp / "processed_char"
            slices_dir = processed / "slices"
            slices_dir.mkdir(parents=True)

            # Create 10 synthetic slices: 2 val + 8 train
            manifest_lines = []
            for i in range(10):
                fname = f"char_{i:05d}.wav"
                _write_tone_wav(slices_dir / fname, freq_hz=220.0 + i * 5.0, duration_sec=4.0)
                rec = {
                    "id": i,
                    "filename": fname,
                    "duration_sec": 4.0,
                    "status": "CLEAN",
                    "split": "val" if i < 2 else "train",
                    "asr_diagnostics": {
                        "canonical_text": f"これはテスト発話{i}です。",
                        "language": "ja",
                        "avg_logprob": -0.15 - i * 0.01,
                    },
                    "qc": {
                        "tier": "GOLD",
                        "usable_for_training": True,
                        "usable_for_reference": True,
                    },
                }
                manifest_lines.append(json.dumps(rec, ensure_ascii=False))
            (processed / "manifest.jsonl").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

            suite_dir = tmp / "suite"
            built = build_eval_suite_from_processed(
                processed,
                suite_dir,
                character_id="char",
                n_in_domain=2,
                n_centroid=4,
                include_jp_stress=True,
                seed=42,
            )
            self.assertEqual(built["in_domain_count"], 2)
            self.assertGreater(built["stress_count"], 5)
            self.assertEqual(built["centroid_wav_count"], 4)

            suite_rows = [
                json.loads(ln)
                for ln in (suite_dir / "eval_suite.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            centroid_data = json.loads((suite_dir / "centroid_manifest.json").read_text(encoding="utf-8"))
            eval_gt_wavs = {r["gt_wav"] for r in suite_rows if r.get("gt_wav")}
            centroid_set = set(centroid_data["centroid_wavs"])
            self.assertTrue(eval_gt_wavs.isdisjoint(centroid_set))
            self.assertNotIn(centroid_data["ref_wav"], eval_gt_wavs)
            self.assertNotIn(centroid_data["ref_wav"], centroid_set)

            # Generate synthetic model A & model B outputs for the first 3 suite items
            m_a_dir = tmp / "model_a"
            m_b_dir = tmp / "model_b"
            m_a_dir.mkdir()
            m_b_dir.mkdir()
            timing_a = []
            text_map = {}
            for idx_u, r in enumerate(suite_rows[:3]):
                uid = r["utt_id"]
                _write_tone_wav(m_a_dir / f"{uid}.wav", freq_hz=230.0 + idx_u * 10.0, duration_sec=3.8)
                _write_tone_wav(m_b_dir / f"{uid}.wav", freq_hz=260.0 + idx_u * 10.0, duration_sec=4.2)
                timing_a.append({"utt_id": uid, "synth_sec": 0.76, "ttfa_ms": 110.0, "peak_vram_mb": 2400.0})
                text_map[uid] = r["text"]
                if r.get("gt_wav"):
                    text_map[Path(r["gt_wav"]).stem] = r["text"]
            (m_a_dir / "timing.jsonl").write_text(
                "\n".join(json.dumps(x) for x in timing_a) + "\n", encoding="utf-8"
            )

            tr = CachedEvalTranscriber(transcriber=_FakeHardenedTranscriber(text_map))
            sim = SpeakerSimilarityScorer(
                embedder_fn=lambda p: np.array([1.0, 0.05] if "model_a" in str(p) else [0.8, 0.6])
            )
            nat = NaturalnessScorer(
                utmos_fn=lambda p: 4.15 if "model_a" in str(p) else 3.65,
                audiobox_fn=lambda p: {"PQ": 7.5, "PC": 1.4, "CE": 6.8, "CU": 7.0},
            )

            result = run_tts_benchmark(
                suite_path=suite_dir / "eval_suite.jsonl",
                model_specs=[
                    ModelEvalSpec(name="model_a", output_dir=m_a_dir, timing_jsonl=m_a_dir / "timing.jsonl", checkpoint_mb=180.0),
                    ModelEvalSpec(name="model_b", output_dir=m_b_dir, checkpoint_mb=420.0),
                ],
                centroid_wavs=[Path(p) for p in centroid_data["centroid_wavs"]],
                transcriber=tr,
                sim_scorer=sim,
                nat_scorer=nat,
            )

            self.assertEqual(len(result["models"]), 2)
            ov_a = result["models"][0]["overall"]
            self.assertEqual(ov_a["n_evaluated"], 3)
            self.assertAlmostEqual(ov_a["cer_surface_micro"], 0.0, places=5)
            self.assertAlmostEqual(ov_a["utmosv2_mean"], 4.15, places=3)
            self.assertAlmostEqual(ov_a["audiobox_pq_mean"], 7.5, places=3)
            self.assertAlmostEqual(ov_a["rtf_median"], 0.2, places=2)
            self.assertAlmostEqual(ov_a["ttfa_ms_median"], 110.0, places=1)
            self.assertAlmostEqual(ov_a["peak_vram_mb_max"], 2400.0, places=1)

            report_dir = tmp / "report"
            artifacts = write_tts_benchmark_report(result, report_dir, generate_plots=True, generate_blind_ab=True)
            self.assertTrue(Path(artifacts["summary_json"]).is_file())
            self.assertTrue(Path(artifacts["report_md"]).is_file())
            self.assertTrue(Path(artifacts["comparison_png"]).is_file())
            self.assertTrue(Path(artifacts["blind_ab_html"]).is_file())
            self.assertTrue(Path(artifacts["blind_ab_key"]).is_file())

            md_text = Path(artifacts["report_md"]).read_text(encoding="utf-8")
            self.assertIn("model_a", md_text)
            self.assertIn("Original recordings", md_text)
            self.assertIn("CER Reading (JP)", md_text)

    def test_clipping_detection_distinguishes_peak_normalization_from_hard_clipping(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sr = 24000
            t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)

            # 1. Clean enveloped sine wave peak-normalized to int16 full scale (+/-32767):
            #    only 1-3 isolated peak samples exceed -0.05 dBFS (not true digital clipping).
            envelope = np.exp(-0.5 * ((t - 0.5) / 0.008) ** 2).astype(np.float32)
            clean_wave = envelope * np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)
            clean_wave = clean_wave / float(np.max(np.abs(clean_wave))) * (32767.0 / 32768.0)
            clean_wav = tmp / "peak_normalized.wav"
            sf.write(str(clean_wav), clean_wave, sr, subtype="PCM_16")

            clean_dsp = evaluate_audio_dsp(clean_wav)
            self.assertGreater(clean_dsp["clipping_rate"], 0.0)
            self.assertEqual(clean_dsp["clipped_run_count"], 0)
            self.assertFalse(clean_dsp["has_clipping"])
            clean_agg = _aggregate_item_rows([{"wav_found": True, **clean_dsp}])
            self.assertEqual(clean_agg["clipping_pct"], 0.0)

            # 2. Hard-clipped waveform with contiguous flat-topped samples at full scale.
            clipped_wave = np.clip(2.5 * np.sin(2.0 * np.pi * 220.0 * t), -1.0, 1.0).astype(np.float32)
            clipped_wav = tmp / "hard_clipped.wav"
            sf.write(str(clipped_wav), clipped_wave, sr, subtype="PCM_16")

            clipped_dsp = evaluate_audio_dsp(clipped_wav)
            self.assertGreater(clipped_dsp["clipped_run_count"], 0)
            self.assertTrue(clipped_dsp["has_clipping"])
            clipped_agg = _aggregate_item_rows([{"wav_found": True, **clipped_dsp}])
            self.assertEqual(clipped_agg["clipping_pct"], 100.0)

            # 3. Legacy rows lacking has_clipping fall back to clipping_rate >= 0.001.
            legacy_clean = _aggregate_item_rows([{"wav_found": True, "clipping_rate": 0.0001}])
            legacy_clipped = _aggregate_item_rows([{"wav_found": True, "clipping_rate": 0.002}])
            self.assertEqual(legacy_clean["clipping_pct"], 0.0)
            self.assertEqual(legacy_clipped["clipping_pct"], 100.0)

    def test_clipping_detection_boundary_runs_and_empty_audio(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sr = 24000

            # 1. Clipping run starting at sample 0
            start_clip = np.zeros(sr, dtype=np.float32)
            start_clip[:4] = 1.0
            start_wav = tmp / "clip_start.wav"
            sf.write(str(start_wav), start_clip, sr, subtype="PCM_16")
            start_dsp = evaluate_audio_dsp(start_wav)
            self.assertEqual(start_dsp["clipped_run_count"], 1)
            self.assertTrue(start_dsp["has_clipping"])

            # 2. Clipping run ending at sample N-1
            end_clip = np.zeros(sr, dtype=np.float32)
            end_clip[-4:] = -1.0
            end_wav = tmp / "clip_end.wav"
            sf.write(str(end_wav), end_clip, sr, subtype="PCM_16")
            end_dsp = evaluate_audio_dsp(end_wav)
            self.assertEqual(end_dsp["clipped_run_count"], 1)
            self.assertTrue(end_dsp["has_clipping"])

            # 3. Both start (0) and end (N-1) clipped runs
            both_clip = np.zeros(sr, dtype=np.float32)
            both_clip[:3] = 1.0
            both_clip[-3:] = -1.0
            both_wav = tmp / "clip_both.wav"
            sf.write(str(both_wav), both_clip, sr, subtype="PCM_16")
            both_dsp = evaluate_audio_dsp(both_wav)
            self.assertEqual(both_dsp["clipped_run_count"], 2)
            self.assertTrue(both_dsp["has_clipping"])

            # 4. Empty audio edge case (0 samples)
            empty_wav = tmp / "empty.wav"
            sf.write(str(empty_wav), np.zeros(0, dtype=np.float32), sr, subtype="PCM_16")
            empty_dsp = evaluate_audio_dsp(empty_wav)
            self.assertEqual(empty_dsp["duration_sec"], 0.0)
            self.assertEqual(empty_dsp["clipped_run_count"], 0)
            self.assertFalse(empty_dsp["has_clipping"])


if __name__ == "__main__":
    unittest.main()
