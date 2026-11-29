import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

import scripts.run_enrichment_audit as audit_cli
import scripts.voice_dataset_miner as miner
from modules.enrichment.schema import compute_file_sha256


class _FakeEnglishTranscriber:
    def __init__(self, model_size, device, compute_type, language="en", beam_size=5):
        self.language = language

    def transcribe_file(self, audio_path: Path, duration_sec: float):
        from modules.enrichment.text_norm import canonicalize_text, compute_speaking_rates

        raw = "(laughter) Welcome to the show! Let us begin now."
        canon = canonicalize_text(raw, language=self.language)
        rates = compute_speaking_rates(
            canon,
            speech_duration_sec=max(0.2, duration_sec - 0.2),
            language=self.language,
        )
        return {
            "raw_text": raw,
            "canonical_text": canon,
            "language": self.language,
            "detected_language": self.language,
            "language_probability": 0.96,
            "avg_logprob": -0.22,
            "no_speech_prob": 0.04,
            "compression_ratio": 1.25,
            "mean_word_prob": 0.91,
            **rates,
            "hallucination_flags": [],
        }

    def release(self):
        pass


def _write_voiced_wav(path: Path, freq_hz: float = 160.0, duration_sec: float = 4.0, sr: int = 16000) -> None:
    pad = np.zeros(int(sr * 0.3), dtype=np.float32)
    body_dur = max(0.4, duration_sec - 0.6)
    t = np.linspace(0.0, body_dur, int(sr * body_dur), endpoint=False)
    body = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    wave = np.concatenate([pad, body, pad])
    sf.write(str(path), wave, sr, subtype="PCM_16")


class TestMultilingualPipelineE2E(unittest.TestCase):
    def test_english_profile_runs_end_to_end_and_audit_uses_profile_cfg(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slices_dir = root / "processed" / "energy" / "en_podcast" / "slices"
            slices_dir.mkdir(parents=True)
            _write_voiced_wav(slices_dir / "pod_00000.wav")

            profile_path = root / "en_podcast.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "speaker": {"name": "Alex", "language": "EN", "file_prefix": "pod"},
                        "paths": {"raw_dir": str(root / "raw"), "output_dir": str(root / "processed")},
                        "asr": {"language": "en", "model_size": "large-v3", "device": "cpu"},
                        "emotion_rules": {
                            "happy": {"label": "Happy", "keywords": ["welcome"]},
                            "default_label": "Neutral",
                        },
                    }
                ),
                encoding="utf-8",
            )

            argv = [
                "voice_dataset_miner.py",
                "--config", str(Path("configs/default_config.json").resolve()),
                "--profile", str(profile_path),
                "--slicer", "energy",
                "--skip-slicing",
                "--device", "cpu",
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                miner, "HardenedWhisperTranscriber", _FakeEnglishTranscriber
            ), contextlib.redirect_stdout(io.StringIO()):
                miner.main()

            out_dir = root / "processed" / "energy" / "en_podcast"
            meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(len(meta), 1)
            rec = meta[0]
            self.assertEqual(rec["text"], "Welcome to the show! Let us begin now.")
            self.assertEqual(rec["provenance"]["asr_language"], "en")
            self.assertEqual(rec["qc"]["tier"], "GOLD")
            self.assertIn("f0_iqr_st", rec["prosody"])

            # Audit CLI succeeds and forwards config cleanly
            report_dir = root / "audit_out"
            audit_argv = [
                "run_enrichment_audit.py",
                "--processed-dir", str(out_dir),
                "--output-dir", str(report_dir),
                "--profile", str(profile_path),
            ]
            with mock.patch.object(sys, "argv", audit_argv), contextlib.redirect_stdout(io.StringIO()):
                audit_cli.main()
            summary = json.loads((report_dir / "enrichment_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["waterfall"]["gold_count"], 1)

            # Switching asr.language on the same WAV invalidates ASR cache but keeps human_review
            meta[0]["human_review"] = {
                "reviewed": True,
                "verified_primary": "Happy",
                "verified_delivery": "normal",
                "notes": "verified",
            }
            (out_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            vi_profile = json.loads(profile_path.read_text(encoding="utf-8"))
            vi_profile["asr"]["language"] = "vi"
            vi_profile["speaker"]["language"] = "VI"
            profile_path.write_text(json.dumps(vi_profile), encoding="utf-8")

            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                miner, "HardenedWhisperTranscriber", _FakeEnglishTranscriber
            ), contextlib.redirect_stdout(io.StringIO()):
                miner.main()
            meta_vi = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_vi[0]["provenance"]["asr_language"], "vi")
            self.assertTrue(meta_vi[0]["human_review"]["reviewed"])

    def test_retag_only_preserves_cached_language_without_override_and_invalidates_with_language_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "processed"
            slices_dir = out_dir / "energy" / "slices"
            slices_dir.mkdir(parents=True)
            wav_path = slices_dir / "pod_00000.wav"
            _write_voiced_wav(wav_path)
            sha = compute_file_sha256(wav_path)

            # 22.0 CPS is valid for English (<= 32.0 / GOLD <= 28.0) but exceeds Japanese defaults (<= 18.0 / GOLD <= 15.0).
            seed = [
                {
                    "id": 0,
                    "filename": "pod_00000.wav",
                    "relative_path": "energy/slices/pod_00000.wav",
                    "absolute_path": str(wav_path),
                    "source_file": "ep1.wav",
                    "start_time_sec": 0.0,
                    "end_time_sec": 4.0,
                    "slicer_method": "energy",
                    "duration_sec": 4.0,
                    "status": "CLEAN",
                    "clean_boundary": True,
                    "clipping_rate": 0.0,
                    "raw_rms_db": -18.0,
                    "raw_peak_db": -3.0,
                    "applied_gain_db": 2.0,
                    "provenance": {
                        "schema_version": "2.0",
                        "audio_sha256": sha,
                        "asr_model": "large-v3",
                        "asr_language": "en",
                    },
                    "human_review": {
                        "reviewed": True,
                        "verified_primary": "Calm",
                        "verified_delivery": "normal",
                        "notes": "keep me",
                    },
                    "asr_diagnostics": {
                        "raw_text": "Welcome back everyone to the show today!",
                        "canonical_text": "Welcome back everyone to the show today!",
                        "avg_logprob": -0.20,
                        "no_speech_prob": 0.03,
                        "compression_ratio": 1.2,
                        "mean_word_prob": 0.90,
                        "speech_duration_sec": 3.5,
                        "clean_char_count": 77,
                        "estimated_unit_count": 20.0,
                        "estimated_mora_count": 20.0,
                        "effective_cps": 22.0,
                        "effective_unit_rate": 5.7,
                        "effective_mora_rate": 5.7,
                        "hallucination_flags": [],
                    },
                }
            ]
            meta_path = out_dir / "energy" / "metadata.json"
            meta_path.write_text(json.dumps(seed), encoding="utf-8")

            cfg_path = root / "cfg.json"
            cfg_data = json.loads(Path("configs/default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["output_dir"] = str(out_dir)
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            # Without --language override, --retag-only preserves cached asr_language="en" and passes EN QC bounds
            argv_retag = [
                "voice_dataset_miner.py",
                "--config", str(cfg_path),
                "--slicer", "energy",
                "--retag-only",
            ]
            with mock.patch.object(sys, "argv", argv_retag), contextlib.redirect_stdout(io.StringIO()):
                miner.main()
            retagged = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(retagged[0]["provenance"]["asr_language"], "en")
            self.assertEqual(retagged[0]["qc"]["tier"], "GOLD")
            self.assertTrue(retagged[0]["human_review"]["reviewed"])

            # With explicit --language vi override, --retag-only invalidates cached EN ASR while preserving human_review
            argv_retag_vi = [*argv_retag, "--language", "vi"]
            with mock.patch.object(sys, "argv", argv_retag_vi), contextlib.redirect_stdout(io.StringIO()):
                miner.main()
            invalidated = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertTrue(invalidated[0]["human_review"]["reviewed"])
            self.assertEqual(invalidated[0]["qc"]["tier"], "REJECT")
            self.assertIn("ASR_EMPTY_TEXT", invalidated[0]["qc"]["reasons"])

    def test_step4_fallback_text_norm_prosody_classifier_iqr_and_audit_config(self):
        class _PartialEnglishTranscriber:
            def __init__(self, model_size, device, compute_type, language="en", beam_size=5):
                self.language = language

            def transcribe_file(self, audio_path: Path, duration_sec: float):
                if audio_path.name == "spk_00000.wav":
                    return {
                        "raw_text": "(laughter) Hello world!!!",
                        "canonical_text": None,
                        "language": "en",
                        "detected_language": "en",
                        "language_probability": 0.95,
                        "avg_logprob": -0.2,
                        "no_speech_prob": 0.04,
                        "compression_ratio": 1.1,
                        "mean_word_prob": 0.92,
                        "speech_duration_sec": 3.0,
                        "hallucination_flags": [],
                    }
                from modules.enrichment.text_norm import canonicalize_text, compute_speaking_rates

                raw = "This is a much longer English sentence for testing speed bins!"
                canon = canonicalize_text(raw, language="en")
                speech_dur = 6.0 if audio_path.name == "spk_00001.wav" else 2.2
                rates = compute_speaking_rates(canon, speech_duration_sec=speech_dur, language="en")
                return {
                    "raw_text": raw,
                    "canonical_text": canon,
                    "language": "en",
                    "detected_language": "en",
                    "language_probability": 0.96,
                    "avg_logprob": -0.2,
                    "no_speech_prob": 0.04,
                    "compression_ratio": 1.1,
                    "mean_word_prob": 0.92,
                    **rates,
                    "hallucination_flags": [],
                }

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slices_dir = root / "processed" / "energy" / "custom_en" / "slices"
            slices_dir.mkdir(parents=True)

            sr = 16000
            rng = np.random.default_rng(7)
            # spk_00000: half noise + half sine -> voiced_fraction ~ 0.50 (< custom 0.70 threshold)
            t2 = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
            half_noise = rng.normal(0.0, 0.10, sr * 2).astype(np.float32)
            half_sine = (0.20 * np.sin(2.0 * np.pi * 170.0 * t2)).astype(np.float32)
            sf.write(str(slices_dir / "spk_00000.wav"), np.concatenate([half_noise, half_sine]), sr, subtype="PCM_16")

            # spk_00001: low pitch (130 Hz), quieter (~ -25 dBFS), 4.0s
            t4 = np.linspace(0.0, 4.0, sr * 4, endpoint=False)
            sf.write(str(slices_dir / "spk_00001.wav"), (0.08 * np.sin(2.0 * np.pi * 130.0 * t4)).astype(np.float32), sr, subtype="PCM_16")

            # spk_00002: high pitch (260 Hz), louder (~ -10 dBFS), 13.5s (> default 12.0s silver limit, <= custom 15.0s)
            t13 = np.linspace(0.0, 13.5, int(sr * 13.5), endpoint=False)
            sf.write(str(slices_dir / "spk_00002.wav"), (0.45 * np.sin(2.0 * np.pi * 260.0 * t13)).astype(np.float32), sr, subtype="PCM_16")

            profile_path = root / "custom_en.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "speaker": {"name": "Sam", "language": "EN", "file_prefix": "spk"},
                        "paths": {"raw_dir": str(root / "raw"), "output_dir": str(root / "processed")},
                        "asr": {"language": "en", "model_size": "large-v3", "device": "cpu"},
                        "emotion_rules": {"default_label": "CalmDefault"},
                        "enrichment": {
                            "qc_gates": {"silver": {"max_duration_sec": 15.0}},
                            "prosody": {
                                "min_voiced_fraction_for_pitch_bins": 0.70,
                                "bin_edges": [10.0, 30.0, 70.0, 90.0],
                                "bin_labels": ["very_low", "low", "normal", "high", "very_high"],
                            },
                            "classifier": {
                                "loud_rms_db": -18.0,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            argv = [
                "voice_dataset_miner.py",
                "--config", str(Path("configs/default_config.json").resolve()),
                "--profile", str(profile_path),
                "--slicer", "energy",
                "--skip-slicing",
                "--device", "cpu",
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                miner, "HardenedWhisperTranscriber", _PartialEnglishTranscriber
            ), contextlib.redirect_stdout(io.StringIO()):
                miner.main()

            out_dir = root / "processed" / "energy" / "custom_en"
            meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(len(meta), 3)
            rec0, rec1, rec2 = meta[0], meta[1], meta[2]
            # Step 4 fallback canonicalized as English (ASCII '!', not fullwidth '！')
            self.assertEqual(rec0["text"], "Hello world!")
            self.assertEqual(rec0["asr_diagnostics"]["speech_unit_type"], "syllable_est")
            # Prosody config wired: min_voiced_fraction=0.70 forces rec0 (~0.50 voiced) to 'unvoiced', 5-bin labels on rec1/rec2
            self.assertEqual(rec0["prosody"]["bins"]["pitch"], "unvoiced")
            self.assertEqual(rec1["prosody"]["bins"]["pitch"], "very_low")
            self.assertEqual(rec2["prosody"]["bins"]["pitch"], "very_high")
            self.assertEqual(rec1["prosody"]["bins"]["energy"], "very_low")
            self.assertEqual(rec2["prosody"]["bins"]["energy"], "very_high")
            # Classifier config wired: loud_rms_db=-18.0 distinguishes normal vs loud_strained
            self.assertEqual(rec1["vocal_expression"]["delivery_mode"], "normal")
            self.assertEqual(rec2["vocal_expression"]["delivery_mode"], "loud_strained")
            self.assertEqual(rec0["category"], "CalmDefault")

            # Audit forwards profile config (min_voiced_fraction=0.70, silver.max_duration_sec=15.0)
            report_dir = root / "audit"
            audit_argv = [
                "run_enrichment_audit.py",
                "--processed-dir", str(out_dir),
                "--output-dir", str(report_dir),
                "--profile", str(profile_path),
            ]
            with mock.patch.object(sys, "argv", audit_argv), contextlib.redirect_stdout(io.StringIO()):
                audit_cli.main()
            summary = json.loads((report_dir / "enrichment_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["waterfall"]["acoustic_safe"], 3)
            self.assertEqual(summary["prosody_summary"]["voiced_count"], 2)
            self.assertEqual(summary["prosody_summary"]["unvoiced_count"], 1)
            self.assertAlmostEqual(summary["prosody_summary"]["min_voiced_fraction"], 0.70, places=2)
            report_md = (report_dir / "enrichment_report.md").read_text(encoding="utf-8")
            self.assertIn("0.70", report_md)

            # Verify --apply-curation with --profile updates metadata, re-exports, and updates report
            curation_path = root / "curation.json"
            curation_path.write_text(
                json.dumps(
                    [
                        {
                            "filename": rec0["filename"],
                            "audio_sha256": rec0["provenance"]["audio_sha256"],
                            "human_review": {
                                "reviewed": True,
                                "verified_primary": "Happy",
                                "verified_delivery": "normal",
                                "notes": "multilingual curation",
                            },
                        }
                    ]
                ),
                encoding="utf-8",
            )
            curated_report_dir = root / "audit_curated"
            curated_audit_argv = [
                "run_enrichment_audit.py",
                "--processed-dir", str(out_dir),
                "--output-dir", str(curated_report_dir),
                "--profile", str(profile_path),
                "--apply-curation", str(curation_path),
            ]
            with mock.patch.object(sys, "argv", curated_audit_argv), contextlib.redirect_stdout(io.StringIO()):
                audit_cli.main()
            curated_meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(curated_meta[0]["category"], "Happy")
            self.assertTrue(curated_meta[0]["human_review"]["reviewed"])
            curated_summary = json.loads((curated_report_dir / "enrichment_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(curated_summary["waterfall"]["human_reviewed_count"], 1)
            self.assertEqual(curated_summary["waterfall"]["acoustic_safe"], 3)

    def test_iqr_outlier_filter_wired_and_skip_transcribe_uses_default_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "processed"
            slices_dir = out_dir / "energy" / "slices"
            slices_dir.mkdir(parents=True)

            records = []
            for idx in range(21):
                wav_path = slices_dir / f"spk_{idx:05d}.wav"
                _write_voiced_wav(wav_path)
                sha = compute_file_sha256(wav_path)
                # First 20 at ~6.0-6.2 unit/s; 21st at 13.5 unit/s (< EN 14.0 cap, caught only by IQR)
                unit_rate = 13.5 if idx == 20 else 6.0 + (idx % 3) * 0.1
                records.append(
                    {
                        "id": idx,
                        "filename": wav_path.name,
                        "relative_path": f"energy/slices/{wav_path.name}",
                        "absolute_path": str(wav_path),
                        "source_file": "ep1.wav",
                        "start_time_sec": idx * 5.0,
                        "end_time_sec": idx * 5.0 + 4.0,
                        "slicer_method": "energy",
                        "duration_sec": 4.0,
                        "status": "CLEAN",
                        "clean_boundary": True,
                        "clipping_rate": 0.0,
                        "raw_rms_db": -20.0,
                        "raw_peak_db": -4.0,
                        "applied_gain_db": 2.0,
                        "provenance": {
                            "schema_version": "2.0",
                            "audio_sha256": sha,
                            "asr_model": "large-v3",
                            "asr_language": "en",
                        },
                        "asr_diagnostics": {
                            "raw_text": "Sample dialogue line.",
                            "canonical_text": "Sample dialogue line.",
                            "language": "en",
                            "avg_logprob": -0.2,
                            "no_speech_prob": 0.02,
                            "compression_ratio": 1.1,
                            "mean_word_prob": 0.9,
                            "speech_duration_sec": 3.5,
                            "clean_char_count": 25,
                            "estimated_unit_count": unit_rate * 3.5,
                            "estimated_mora_count": unit_rate * 3.5,
                            "effective_cps": 7.14,
                            "effective_unit_rate": unit_rate,
                            "effective_mora_rate": unit_rate,
                            "hallucination_flags": [],
                        },
                    }
                )
            meta_path = out_dir / "energy" / "metadata.json"
            meta_path.write_text(json.dumps(records), encoding="utf-8")

            cfg_path = root / "iqr_cfg.json"
            cfg_data = json.loads(Path("configs/default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["output_dir"] = str(out_dir)
            cfg_data["asr"]["language"] = "en"
            cfg_data["emotion_rules"] = {"default_label": "Neutral"}
            cfg_data["enrichment"]["qc_gates"]["asr"]["enable_iqr_rate_filter"] = True
            cfg_data["enrichment"]["qc_gates"]["asr"]["iqr_min_samples"] = 20
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            argv = [
                "voice_dataset_miner.py",
                "--config", str(cfg_path),
                "--slicer", "energy",
                "--retag-only",
            ]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                miner.main()
            updated = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(updated[0]["qc"]["tier"], "GOLD")
            self.assertEqual(updated[20]["qc"]["tier"], "REJECT")
            self.assertIn("ASR_IQR_RATE_OUTLIER", updated[20]["asr_diagnostics"]["hallucination_flags"])

            # Verify --skip-transcribe without ASR uses emotion_rules.default_label ("Neutral")
            pending_dir = root / "pending_processed"
            pending_slices = pending_dir / "energy" / "slices"
            pending_slices.mkdir(parents=True)
            _write_voiced_wav(pending_slices / "spk_00000.wav")
            cfg_data["paths"]["output_dir"] = str(pending_dir)
            cfg_pending = root / "pending_cfg.json"
            cfg_pending.write_text(json.dumps(cfg_data), encoding="utf-8")

            argv_pending = [
                "voice_dataset_miner.py",
                "--config", str(cfg_pending),
                "--slicer", "energy",
                "--skip-slicing",
                "--skip-transcribe",
            ]
            with mock.patch.object(sys, "argv", argv_pending), contextlib.redirect_stdout(io.StringIO()):
                miner.main()
            pending_meta = json.loads((pending_dir / "energy" / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(pending_meta[0]["qc"]["tier"], "PENDING_ASR")
            self.assertEqual(pending_meta[0]["category"], "Neutral")

    def test_auto_language_mode_populates_detected_language_and_reuses_cache_on_resume(self):
        calls = []

        class _AutoTranscriber:
            def __init__(self, model_size, device, compute_type, language="auto", beam_size=5):
                self.language = language

            def transcribe_file(self, audio_path: Path, duration_sec: float):
                from modules.enrichment.text_norm import canonicalize_text, compute_speaking_rates

                calls.append(audio_path.name)
                raw = "Hello from auto detect!"
                canon = canonicalize_text(raw, language="en")
                rates = compute_speaking_rates(canon, speech_duration_sec=3.0, language="en")
                return {
                    "raw_text": raw,
                    "canonical_text": canon,
                    "language": "en",
                    "detected_language": "en",
                    "language_probability": 0.98,
                    "avg_logprob": -0.2,
                    "no_speech_prob": 0.02,
                    "compression_ratio": 1.1,
                    "mean_word_prob": 0.92,
                    **rates,
                    "hallucination_flags": [],
                }

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "processed"
            slices_dir = out_dir / "energy" / "slices"
            slices_dir.mkdir(parents=True)
            _write_voiced_wav(slices_dir / "auto_00000.wav")

            cfg_data = json.loads(Path("configs/default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["output_dir"] = str(out_dir)
            cfg_data["asr"]["language"] = "auto"
            cfg_path = root / "auto_cfg.json"
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            argv = [
                "voice_dataset_miner.py",
                "--config", str(cfg_path),
                "--slicer", "energy",
                "--skip-slicing",
                "--device", "cpu",
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                miner, "HardenedWhisperTranscriber", _AutoTranscriber
            ), contextlib.redirect_stdout(io.StringIO()):
                miner.main()
            self.assertEqual(calls, ["auto_00000.wav"])
            meta = json.loads((out_dir / "energy" / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta[0]["provenance"]["asr_language"], "en")

            # Re-running with asr.language="auto" and --skip-slicing reuses cache without re-transcribing
            calls.clear()
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                miner, "HardenedWhisperTranscriber", _AutoTranscriber
            ), contextlib.redirect_stdout(io.StringIO()):
                miner.main()
            self.assertEqual(calls, [])

    def test_whisper_slicer_in_auto_language_mode_passes_none_unless_audio_language_explicit(self):
        from types import SimpleNamespace
        from modules.slicers import get_slicer as real_get_slicer

        def _make_fake_model(recorded_langs):
            class _FakeModel:
                def transcribe(self, audio, **kwargs):
                    recorded_langs.append(kwargs.get("language"))
                    seg = SimpleNamespace(
                        start=0.0,
                        end=2.5,
                        text="Hello world.",
                        words=[
                            SimpleNamespace(start=0.0, end=1.2, word="Hello"),
                            SimpleNamespace(start=1.3, end=2.5, word=" world."),
                        ],
                    )
                    return [seg], SimpleNamespace(language="en")

            return _FakeModel()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            raw_dir.mkdir(parents=True)
            _write_voiced_wav(raw_dir / "ep1.wav", duration_sec=3.0, sr=16000)

            base_cfg = json.loads(Path("configs/default_config.json").read_text(encoding="utf-8"))
            base_cfg["paths"]["raw_dir"] = str(raw_dir)
            base_cfg["paths"]["output_dir"] = str(root / "processed")
            base_cfg["audio"]["sample_rate"] = 16000

            # Case 1: asr.language="auto" and no audio.language -> WhisperXSlicer gets language=None
            cfg_auto = json.loads(json.dumps(base_cfg))
            cfg_auto["asr"]["language"] = "auto"
            cfg_auto_path = root / "cfg_auto.json"
            cfg_auto_path.write_text(json.dumps(cfg_auto), encoding="utf-8")

            recorded_slicers = []
            recorded_transcribe_langs = []

            def _spy_get_slicer(method, slicer_cfg):
                slicer = real_get_slicer(method, slicer_cfg)
                slicer._model = _make_fake_model(recorded_transcribe_langs)
                recorded_slicers.append((dict(slicer_cfg), slicer))
                return slicer

            argv_auto = [
                "voice_dataset_miner.py",
                "--config", str(cfg_auto_path),
                "--slicer", "whisper",
                "--skip-transcribe",
                "--device", "cpu",
            ]
            with mock.patch.object(sys, "argv", argv_auto), mock.patch(
                "modules.slicers.get_slicer", side_effect=_spy_get_slicer
            ), contextlib.redirect_stdout(io.StringIO()):
                miner.main()

            self.assertEqual(len(recorded_slicers), 1)
            self.assertIsNone(recorded_slicers[0][0]["language"])
            self.assertIsNone(recorded_slicers[0][1].language)
            self.assertEqual(recorded_transcribe_langs, [None])

            # Case 2: asr.language="auto" with explicit audio.language="ja" -> honors "ja"
            cfg_audio_ja = json.loads(json.dumps(base_cfg))
            cfg_audio_ja["asr"]["language"] = "auto"
            cfg_audio_ja["audio"]["language"] = "ja"
            cfg_audio_ja_path = root / "cfg_audio_ja.json"
            cfg_audio_ja_path.write_text(json.dumps(cfg_audio_ja), encoding="utf-8")

            recorded_slicers.clear()
            recorded_transcribe_langs.clear()
            argv_audio_ja = [
                "voice_dataset_miner.py",
                "--config", str(cfg_audio_ja_path),
                "--slicer", "hybrid",
                "--skip-transcribe",
                "--device", "cpu",
            ]
            with mock.patch.object(sys, "argv", argv_audio_ja), mock.patch(
                "modules.slicers.get_slicer", side_effect=_spy_get_slicer
            ), contextlib.redirect_stdout(io.StringIO()):
                miner.main()

            self.assertEqual(len(recorded_slicers), 1)
            self.assertEqual(recorded_slicers[0][0]["language"], "ja")
            self.assertEqual(recorded_slicers[0][1].language, "ja")
            self.assertEqual(recorded_transcribe_langs, ["ja"])


if __name__ == "__main__":
    unittest.main()
