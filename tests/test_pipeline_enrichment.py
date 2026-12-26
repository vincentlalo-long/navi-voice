import contextlib
import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_wav(wav_path: Path, freq_hz: float, duration_sec: float = 4.5, sr: int = 44100) -> None:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wave = (0.35 * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)
    wave[:2000] = 0.0
    wave[-2000:] = 0.0
    sf.write(str(wav_path), wave, sr, subtype="PCM_16")


def _seed_record(idx: int, wav_path: Path, text: str, sha: str, asr_model: str = "large-v3"):
    return {
        "id": idx,
        "filename": wav_path.name,
        "relative_path": f"energy/slices/{wav_path.name}",
        "absolute_path": str(wav_path),
        "source_file": "synthetic.wav",
        "start_time_sec": idx * 5.0,
        "end_time_sec": idx * 5.0 + 4.5,
        "slicer_method": "energy",
        "duration_sec": 4.5,
        "status": "CLEAN",
        "clean_boundary": True,
        "clipping_rate": 0.0,
        "raw_rms_db": -20.0,
        "raw_peak_db": -5.0,
        "applied_gain_db": 4.0,
        "provenance": {"schema_version": "2.0", "audio_sha256": sha, "asr_model": asr_model},
        "asr_diagnostics": {
            "raw_text": text,
            "canonical_text": text,
            "avg_logprob": -0.22,
            "no_speech_prob": 0.03,
            "compression_ratio": 1.12,
            "mean_word_prob": 0.90,
            "speech_duration_sec": 3.8,
            "clean_char_count": len(text),
            "estimated_mora_count": float(len(text)),
            "effective_cps": 3.5,
            "effective_mora_rate": 4.0,
            "hallucination_flags": [],
        },
    }


class TestPipelineEnrichmentCLI(unittest.TestCase):
    def test_miner_retag_only_and_enrichment_audit_end_to_end_without_gpu_asr(self):
        from modules.enrichment.schema import compute_file_sha256

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            slices_dir = tmp / "energy" / "slices"
            slices_dir.mkdir(parents=True)

            seed_records = []
            for idx, (freq, text) in enumerate([
                (230.0, "理論的にはその仮説が正しいわ。"),
                (290.0, "べ、別にあんたのためじゃないわよ！"),
                (210.0, "ご視聴ありがとうございました"),
            ]):
                wav_path = slices_dir / f"audio_{idx:05d}.wav"
                _write_synthetic_wav(wav_path, freq)
                sha = compute_file_sha256(wav_path)
                seed_records.append(_seed_record(idx, wav_path, text, sha))

            meta_path = tmp / "energy" / "metadata.json"
            meta_path.write_text(json.dumps(seed_records, ensure_ascii=False, indent=2), encoding="utf-8")

            cfg_path = tmp / "test_config.json"
            cfg_data = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["output_dir"] = str(tmp)
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            # 1. Run miner in --retag-only mode (must NOT load Whisper, must filter BoH slice #2)
            proc_noprof = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "voice_dataset_miner.py"),
                    "--config", str(cfg_path),
                    "--slicer", "energy",
                    "--retag-only",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_noprof.returncode, 0, msg=proc_noprof.stderr + proc_noprof.stdout)
            list_lines = (tmp / "energy" / "dataset.list").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(list_lines), 2)

            # Verify Phase 2 fields preserved and Schema v2 fields populated
            retagged = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(len(retagged), 3)
            self.assertEqual(retagged[0]["start_time_sec"], 0.0)
            self.assertEqual(retagged[0]["raw_rms_db"], -20.0)
            self.assertEqual(retagged[0]["applied_gain_db"], 4.0)
            self.assertEqual(retagged[0]["qc"]["tier"], "GOLD")
            self.assertEqual(retagged[2]["qc"]["tier"], "REJECT")
            self.assertIn("ASR_BOH_BLACKLIST", retagged[2]["qc"]["reasons"])

            # 2. Run enrichment audit to generate reports & PNG charts
            report_dir = tmp / "reports_enrichment"
            proc2 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "run_enrichment_audit.py"),
                    "--processed-dir", str(tmp / "energy"),
                    "--output-dir", str(report_dir),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc2.returncode, 0, msg=proc2.stderr + proc2.stdout)
            for expected_file in (
                "enrichment_report.md",
                "enrichment_summary.json",
                "qc_waterfall.png",
                "prosody_acoustic_space.png",
                "category_distribution.png",
            ):
                self.assertTrue((report_dir / expected_file).is_file(), expected_file)

            summary = json.loads((report_dir / "enrichment_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["waterfall"]["total_slices"], 3)
            self.assertEqual(summary["waterfall"]["gold_count"], 2)
            self.assertEqual(summary["waterfall"]["reject_count"], 1)
            self.assertIn("ASR_BOH_BLACKLIST", summary["rejection_reasons"])

            report_md = (report_dir / "enrichment_report.md").read_text(encoding="utf-8")
            self.assertIn("qc_waterfall.png", report_md)
            self.assertIn("prosody_acoustic_space.png", report_md)
            self.assertIn("category_distribution.png", report_md)

    def test_enrichment_audit_apply_curation_roundtrip_infers_speaker_from_dataset_list(self):
        from modules.enrichment.schema import compute_file_sha256

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            processed_dir = tmp / "energy" / "kurisu_profile"
            slices_dir = processed_dir / "slices"
            slices_dir.mkdir(parents=True)

            seed_records = []
            for idx, (freq, text) in enumerate([
                (230.0, "理論的にはその仮説が正しいわ。"),
                (290.0, "べ、別にあんたのためじゃないわよ！"),
            ]):
                wav_path = slices_dir / f"audio_{idx:05d}.wav"
                _write_synthetic_wav(wav_path, freq)
                sha = compute_file_sha256(wav_path)
                rec = _seed_record(idx, wav_path, text, sha)
                rec["relative_path"] = f"energy/kurisu_profile/slices/{wav_path.name}"
                seed_records.append(rec)

            meta_path = processed_dir / "metadata.json"
            meta_path.write_text(json.dumps(seed_records, ensure_ascii=False, indent=2), encoding="utf-8")

            cfg_path = tmp / "test_config.json"
            cfg_data = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["output_dir"] = str(tmp)
            cfg_data["speaker"]["name"] = "Kurisu"
            cfg_data["speaker"]["language"] = "JA"
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            # Use example profile rules via temporary profile so emotion categories exist
            profile_data = json.loads((REPO_ROOT / "configs" / "profiles" / "profile.example.json").read_text(encoding="utf-8"))
            profile_data["speaker"]["name"] = "Kurisu"
            profile_path = tmp / "kurisu_profile.json"
            profile_path.write_text(json.dumps(profile_data, ensure_ascii=False), encoding="utf-8")

            proc_mine = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "voice_dataset_miner.py"),
                    "--config", str(cfg_path),
                    "--profile", str(profile_path),
                    "--slicer", "energy",
                    "--retag-only",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_mine.returncode, 0, msg=proc_mine.stderr + proc_mine.stdout)

            cands_path = processed_dir / "reference_candidates.json"
            cands = json.loads(cands_path.read_text(encoding="utf-8"))
            first_cat = next(iter(cands))
            cands[first_cat][0]["human_review"] = {
                "reviewed": True,
                "verified_primary": "Playful/Teasing",
                "verified_delivery": "whisper_breathy",
                "notes": "verified in test",
            }
            edited_path = tmp / "edited_curation.json"
            edited_path.write_text(json.dumps(cands, ensure_ascii=False), encoding="utf-8")

            report_dir = tmp / "audit_out"
            # Do NOT pass --profile to verify run_enrichment_audit infers Kurisu|JA from dataset.list
            proc_audit = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "run_enrichment_audit.py"),
                    "--processed-dir", str(processed_dir),
                    "--output-dir", str(report_dir),
                    "--apply-curation", str(edited_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_audit.returncode, 0, msg=proc_audit.stderr + proc_audit.stdout)

            updated_meta = json.loads((processed_dir / "metadata.json").read_text(encoding="utf-8"))
            reviewed_items = [r for r in updated_meta if r["human_review"]["reviewed"]]
            self.assertEqual(len(reviewed_items), 1)
            self.assertEqual(reviewed_items[0]["category"], "Playful/Teasing")

            reexported_list = (processed_dir / "dataset.list").read_text(encoding="utf-8").splitlines()
            self.assertTrue(all("|Kurisu|JA|" in line for line in reexported_list))

            summary = json.loads((report_dir / "enrichment_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["waterfall"]["human_reviewed_count"], 1)

    def test_miner_skip_transcribe_without_cached_asr_exports_without_rejecting(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            slices_dir = tmp / "energy" / "slices"
            slices_dir.mkdir(parents=True)

            wav_path = slices_dir / "audio_00000.wav"
            _write_synthetic_wav(wav_path, 240.0)

            seed_phase2 = [{
                "id": 0,
                "filename": wav_path.name,
                "relative_path": f"energy/slices/{wav_path.name}",
                "absolute_path": str(wav_path),
                "source_file": "raw_ep01.wav",
                "start_time_sec": 12.5,
                "end_time_sec": 17.0,
                "slicer_method": "energy",
                "duration_sec": 4.5,
                "status": "CLEAN",
                "clean_boundary": True,
                "clipping_rate": 0.0,
                "raw_rms_db": -26.5,
                "raw_peak_db": -8.2,
                "applied_gain_db": 7.2,
                "text": "",
                "chars_per_sec": 0.0,
                "category": "",
            }]
            meta_path = tmp / "energy" / "metadata.json"
            meta_path.write_text(json.dumps(seed_phase2, ensure_ascii=False, indent=2), encoding="utf-8")

            cfg_path = tmp / "test_config.json"
            cfg_data = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["output_dir"] = str(tmp)
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "voice_dataset_miner.py"),
                    "--config", str(cfg_path),
                    "--slicer", "energy",
                    "--skip-slicing",
                    "--skip-transcribe",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)

            exported = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(len(exported), 1)
            self.assertNotEqual(exported[0]["qc"]["tier"], "REJECT")
            self.assertEqual(exported[0]["start_time_sec"], 12.5)
            self.assertEqual(exported[0]["raw_rms_db"], -26.5)
            self.assertIn("f0_median_hz", exported[0]["prosody"])

            with (tmp / "energy" / "metadata.csv").open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertNotEqual(rows[0]["qc_tier"], "REJECT")

    def test_miner_retag_only_invalidates_stale_cache_when_wav_changes(self):
        from modules.enrichment.schema import compute_file_sha256

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            slices_dir = tmp / "energy" / "slices"
            slices_dir.mkdir(parents=True)

            wav_path = slices_dir / "audio_00000.wav"
            _write_synthetic_wav(wav_path, 230.0)
            old_sha = compute_file_sha256(wav_path)

            seed = _seed_record(0, wav_path, "理論的には正しいわ。", old_sha)
            seed["human_review"] = {
                "reviewed": True,
                "verified_primary": "Intellectual/Analytical",
                "verified_delivery": "normal",
                "notes": "stale review",
            }
            meta_path = tmp / "energy" / "metadata.json"
            meta_path.write_text(json.dumps([seed], ensure_ascii=False), encoding="utf-8")

            # Overwrite WAV so SHA256 no longer matches cached metadata
            _write_synthetic_wav(wav_path, 310.0)

            cfg_path = tmp / "test_config.json"
            cfg_data = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["output_dir"] = str(tmp)
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "voice_dataset_miner.py"),
                    "--config", str(cfg_path),
                    "--slicer", "energy",
                    "--retag-only",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertIn("without reusable ASR cache", proc.stdout)

            updated = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertFalse(updated[0]["human_review"]["reviewed"])
            self.assertEqual(updated[0]["qc"]["tier"], "REJECT")
            self.assertIn("ASR_EMPTY_TEXT", updated[0]["qc"]["reasons"])
            self.assertEqual(updated[0]["source_file"], "existing")
            self.assertIsNone(updated[0]["start_time_sec"])
            self.assertIsNone(updated[0]["end_time_sec"])
            self.assertAlmostEqual(updated[0]["raw_rms_db"], updated[0]["rms_db"], places=4)
            self.assertAlmostEqual(updated[0]["raw_peak_db"], updated[0]["peak_db"], places=4)
            self.assertEqual(updated[0]["applied_gain_db"], 0.0)

    def test_enrichment_metrics_and_report_handle_empty_and_single_record_safely(self):
        from modules.evaluation import compute_enrichment_metrics, generate_enrichment_report

        empty_metrics = compute_enrichment_metrics([])
        self.assertEqual(empty_metrics["waterfall"]["total_slices"], 0)
        self.assertEqual(empty_metrics["abstention"]["abstention_rate"], 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_empty = Path(tmpdir) / "empty_report"
            paths_empty = generate_enrichment_report([], out_empty)
            for p in paths_empty.values():
                self.assertTrue(p.is_file(), str(p))

            out_single = Path(tmpdir) / "single_report"
            single_rec = {
                "id": 0,
                "filename": "audio_00000.wav",
                "duration_sec": 3.8,
                "status": "CLEAN",
                "clipping_rate": 0.0,
                "raw_rms_db": -22.0,
                "asr_diagnostics": {
                    "canonical_text": "こんにちは。",
                    "avg_logprob": -0.25,
                    "no_speech_prob": 0.05,
                    "compression_ratio": 1.1,
                    "effective_cps": 2.5,
                    "effective_mora_rate": 2.5,
                    "hallucination_flags": [],
                },
                "prosody": {
                    "f0_median_hz": 0.0,
                    "f0_iqr_hz": 0.0,
                    "voiced_fraction": 0.0,
                    "spectral_centroid_hz": 1100.0,
                    "spectral_flatness": 0.2,
                    "energy_std_db": 2.0,
                    "crest_factor_db": 10.0,
                },
                "vocal_expression": {
                    "delivery_mode": "normal",
                    "auto_tags": {"primary": "Neutral/Dialogue", "status": "suggestion_only"},
                },
                "human_review": {"reviewed": False},
                "qc": {
                    "tier": "GOLD",
                    "reasons": [],
                    "usable_for_training": True,
                    "usable_for_reference": True,
                },
            }
            paths_single = generate_enrichment_report([single_rec], out_single)
            for p in paths_single.values():
                self.assertTrue(p.is_file(), str(p))

            out_voiced_single = Path(tmpdir) / "voiced_single_report"
            voiced_rec = {
                **single_rec,
                "prosody": {
                    "f0_median_hz": 240.0,
                    "f0_iqr_hz": 20.0,
                    "voiced_fraction": 0.85,
                    "spectral_centroid_hz": 1400.0,
                    "spectral_flatness": 0.03,
                    "energy_std_db": 4.0,
                    "crest_factor_db": 12.0,
                },
            }
            paths_voiced = generate_enrichment_report([voiced_rec], out_voiced_single)
            for p in paths_voiced.values():
                self.assertTrue(p.is_file(), str(p))

    def test_enrichment_audit_apply_curation_respects_custom_qc_gates(self):
        from modules.enrichment.schema import compute_file_sha256

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            processed_dir = tmp / "energy"
            slices_dir = processed_dir / "slices"
            slices_dir.mkdir(parents=True)

            wav_path = slices_dir / "audio_00000.wav"
            _write_synthetic_wav(wav_path, 240.0)
            sha = compute_file_sha256(wav_path)

            # avg_logprob = -0.75 is SILVER under default (-0.60) but GOLD under custom (-0.80)
            seed = _seed_record(0, wav_path, "理論的にはその仮説が正しいわ。", sha)
            seed["asr_diagnostics"]["avg_logprob"] = -0.75
            seed["qc"] = {
                "tier": "SILVER",
                "reasons": ["avg_logprob_below_gold"],
                "usable_for_training": True,
                "usable_for_reference": False,
            }
            seed["human_review"] = {
                "reviewed": False,
                "verified_primary": None,
                "verified_delivery": None,
                "notes": "",
            }
            (processed_dir / "metadata.json").write_text(
                json.dumps([seed], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            curation_entries = [
                {
                    "filename": wav_path.name,
                    "audio_sha256": sha,
                    "human_review": {
                        "reviewed": True,
                        "verified_primary": "Intellectual/Analytical",
                        "verified_delivery": "normal",
                        "notes": "promote under custom gold logprob gate",
                    },
                }
            ]
            curation_path = tmp / "curation.json"
            curation_path.write_text(json.dumps(curation_entries, ensure_ascii=False), encoding="utf-8")

            custom_cfg_path = tmp / "custom_qc_config.json"
            cfg_data = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text(encoding="utf-8"))
            cfg_data["enrichment"]["qc_gates"]["gold"]["min_avg_logprob"] = -0.80
            custom_cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            report_dir = tmp / "audit_custom_qc"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "run_enrichment_audit.py"),
                    "--processed-dir", str(processed_dir),
                    "--output-dir", str(report_dir),
                    "--apply-curation", str(curation_path),
                    "--config", str(custom_cfg_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)

            updated_meta = json.loads((processed_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(updated_meta[0]["qc"]["tier"], "GOLD")
            self.assertTrue(updated_meta[0]["qc"]["usable_for_reference"])

            summary = json.loads((report_dir / "enrichment_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["waterfall"]["gold_count"], 1)
            self.assertEqual(summary["waterfall"]["silver_count"], 0)

    def test_fresh_slicing_asr_loop_checkpoint_recovery_and_release(self):
        import scripts.voice_dataset_miner as miner

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            out_dir = tmp / "processed"
            raw_dir.mkdir(parents=True)
            stale_slices_dir = out_dir / "energy" / "slices"
            stale_slices_dir.mkdir(parents=True)
            stale_wav = stale_slices_dir / "audio_00099.wav"
            _write_synthetic_wav(stale_wav, 200.0, duration_sec=1.0)

            sr = 44100
            sil_edge = np.zeros(int(sr * 0.5), dtype=np.float32)
            sil_gap = np.zeros(int(sr * 0.8), dtype=np.float32)
            t_seg = np.linspace(0, 2.6, int(sr * 2.6), endpoint=False, dtype=np.float32)
            seg1 = (0.25 * np.sin(2 * np.pi * 240.0 * t_seg)).astype(np.float32)
            seg2 = (0.25 * np.sin(2 * np.pi * 290.0 * t_seg)).astype(np.float32)
            raw_wave = np.concatenate([sil_edge, seg1, sil_gap, seg2, sil_edge])
            sf.write(str(raw_dir / "dialogue_source.wav"), raw_wave, sr, subtype="PCM_16")

            cfg_path = tmp / "slicing_asr_config.json"
            cfg_data = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["raw_dir"] = str(raw_dir)
            cfg_data["paths"]["output_dir"] = str(out_dir)
            cfg_data["speaker"]["name"] = "Kurisu"
            cfg_data["speaker"]["language"] = "JA"
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            events = {"init": 0, "transcribed": [], "released": 0, "fail_second": True}

            class FakeTranscriber:
                def __init__(self, model_size, device, compute_type, language="ja", beam_size=5):
                    events["init"] += 1
                    self.model_size = model_size
                    self.device = device

                def transcribe_file(self, audio_path: Path, duration_sec: float):
                    events["transcribed"].append(audio_path.name)
                    if events["fail_second"] and len(events["transcribed"]) == 2:
                        raise RuntimeError("simulated mid-run ASR error")
                    text = "理論的には正しいわ。" if audio_path.name == "audio_00000.wav" else "べ、別に！"
                    return {
                        "raw_text": text,
                        "canonical_text": text,
                        "avg_logprob": -0.20,
                        "no_speech_prob": 0.02,
                        "compression_ratio": 1.10,
                        "mean_word_prob": 0.92,
                        "speech_duration_sec": max(0.2, duration_sec - 0.3),
                        "clean_char_count": len(text),
                        "estimated_mora_count": float(len(text)),
                        "effective_cps": 4.0,
                        "effective_mora_rate": 4.5,
                        "hallucination_flags": [],
                    }

                def release(self):
                    events["released"] += 1

            # Pass 1: fresh slicing + ASR failure on 2nd slice -> saves checkpoint & calls release()
            with mock.patch.object(miner, "HardenedWhisperTranscriber", FakeTranscriber):
                with mock.patch.object(
                    sys,
                    "argv",
                    ["voice_dataset_miner.py", "--config", str(cfg_path), "--slicer", "energy", "--device", "cpu"],
                ):
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaisesRegex(RuntimeError, "simulated mid-run ASR error"):
                            miner.main()

            self.assertFalse(stale_wav.exists(), "Stale slice file should be removed after fresh slicing")
            self.assertEqual(events["init"], 1)
            self.assertEqual(events["released"], 1)
            self.assertEqual(events["transcribed"], ["audio_00000.wav", "audio_00001.wav"])

            meta_path = out_dir / "energy" / "metadata.json"
            self.assertTrue(meta_path.is_file())
            checkpoint_records = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(len(checkpoint_records), 2)
            self.assertEqual(checkpoint_records[0]["relative_path"], "energy/slices/audio_00000.wav")
            self.assertEqual(checkpoint_records[0]["asr_diagnostics"]["canonical_text"], "理論的には正しいわ。")
            self.assertNotIn("asr_diagnostics", checkpoint_records[1])

            # Pass 2: resume with --skip-slicing -> reuses slice 0 from checkpoint, transcribes only slice 1
            events["fail_second"] = False
            events["transcribed"] = []
            with mock.patch.object(miner, "HardenedWhisperTranscriber", FakeTranscriber):
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "voice_dataset_miner.py",
                        "--config", str(cfg_path),
                        "--slicer", "energy",
                        "--device", "cpu",
                        "--skip-slicing",
                    ],
                ):
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        miner.main()

            self.assertEqual(events["init"], 2)
            self.assertEqual(events["released"], 2)
            self.assertEqual(events["transcribed"], ["audio_00001.wav"])

            final_records = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(len(final_records), 2)
            self.assertTrue(all(rec["qc"]["tier"] == "GOLD" for rec in final_records))
            dataset_lines = (out_dir / "energy" / "dataset.list").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(dataset_lines), 2)
            self.assertTrue(all("|Kurisu|JA|" in line for line in dataset_lines))

    def test_enrichment_audit_apply_curation_mirrors_custom_paths_filenames(self):
        from modules.enrichment.schema import compute_file_sha256

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            processed_dir = tmp / "energy"
            slices_dir = processed_dir / "slices"
            slices_dir.mkdir(parents=True)

            wav_path = slices_dir / "audio_00000.wav"
            _write_synthetic_wav(wav_path, 240.0)
            sha = compute_file_sha256(wav_path)

            seed = _seed_record(0, wav_path, "理論的にはその仮説が正しいわ。", sha)
            seed["qc"] = {
                "tier": "GOLD",
                "reasons": [],
                "usable_for_training": True,
                "usable_for_reference": True,
            }
            seed["human_review"] = {
                "reviewed": False,
                "verified_primary": None,
                "verified_delivery": None,
                "notes": "",
            }
            custom_meta_json = processed_dir / "custom_meta.json"
            custom_meta_json.write_text(
                json.dumps([seed], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            custom_dataset_list = processed_dir / "custom_dataset.list"
            custom_dataset_list.write_text(
                f"{wav_path}|Kurisu|JA|placeholder\n",
                encoding="utf-8",
            )

            curation_path = tmp / "curation.json"
            curation_path.write_text(
                json.dumps(
                    [
                        {
                            "filename": wav_path.name,
                            "audio_sha256": sha,
                            "human_review": {
                                "reviewed": True,
                                "verified_primary": "Playful/Teasing",
                                "verified_delivery": "whisper_breathy",
                                "notes": "custom path curation test",
                            },
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            cfg_path = tmp / "custom_paths_config.json"
            cfg_data = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["metadata_json"] = "custom_meta.json"
            cfg_data["paths"]["metadata_csv"] = "custom_meta.csv"
            cfg_data["paths"]["dataset_list"] = "custom_dataset.list"
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            report_dir = tmp / "audit_custom_paths"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "run_enrichment_audit.py"),
                    "--processed-dir", str(processed_dir),
                    "--output-dir", str(report_dir),
                    "--apply-curation", str(curation_path),
                    "--config", str(cfg_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)

            updated_custom_meta = json.loads(custom_meta_json.read_text(encoding="utf-8"))
            self.assertTrue(updated_custom_meta[0]["human_review"]["reviewed"])
            self.assertEqual(updated_custom_meta[0]["category"], "Playful/Teasing")

            reexported_custom_list = custom_dataset_list.read_text(encoding="utf-8").splitlines()
            self.assertEqual(reexported_custom_list, [f"{wav_path}|Kurisu|JA|理論的にはその仮説が正しいわ。"])

            custom_csv_path = processed_dir / "custom_meta.csv"
            self.assertTrue(custom_csv_path.is_file())
            with custom_csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["effective_category"], "Playful/Teasing")
            self.assertEqual(rows[0]["human_reviewed"], "True")

    def test_miner_retag_only_rejects_unenriched_phase2_metadata_without_overwriting(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            slices_dir = tmp / "energy" / "slices"
            slices_dir.mkdir(parents=True)

            wav_path = slices_dir / "audio_00000.wav"
            _write_synthetic_wav(wav_path, 240.0)

            seed_phase2 = [
                {
                    "id": 0,
                    "filename": wav_path.name,
                    "relative_path": f"energy/slices/{wav_path.name}",
                    "absolute_path": str(wav_path),
                    "source_file": "raw_ep01.wav",
                    "start_time_sec": 12.5,
                    "end_time_sec": 17.0,
                    "slicer_method": "energy",
                    "duration_sec": 4.5,
                    "status": "CLEAN",
                    "clean_boundary": True,
                    "clipping_rate": 0.0,
                    "raw_rms_db": -26.5,
                    "raw_peak_db": -8.2,
                    "applied_gain_db": 7.2,
                    "text": "元のPhase2テキスト",
                    "chars_per_sec": 3.0,
                    "category": "Neutral",
                }
            ]
            meta_path = tmp / "energy" / "metadata.json"
            meta_path.write_text(json.dumps(seed_phase2, ensure_ascii=False, indent=2), encoding="utf-8")
            original_meta_bytes = meta_path.read_bytes()

            cfg_path = tmp / "test_config.json"
            cfg_data = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["output_dir"] = str(tmp)
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "voice_dataset_miner.py"),
                    "--config", str(cfg_path),
                    "--slicer", "energy",
                    "--retag-only",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            combined_output = proc.stdout + proc.stderr
            self.assertIn("ASR", combined_output)
            self.assertEqual(meta_path.read_bytes(), original_meta_bytes)
            self.assertFalse((tmp / "energy" / "dataset.list").exists())

    def test_miner_group_ebu_r128_snr_and_speaker_verify_end_to_end(self):
        import scripts.voice_dataset_miner as miner

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            out_dir = tmp / "processed"
            raw_dir.mkdir(parents=True)

            sr = 44100
            sil_edge = np.zeros(int(sr * 0.5), dtype=np.float32)
            sil_gap = np.zeros(int(sr * 0.8), dtype=np.float32)
            t_seg = np.linspace(0, 2.6, int(sr * 2.6), endpoint=False, dtype=np.float32)
            # Modulated tones with quiet/loud dynamic range so SNR and group loudness are well-defined
            env = np.where((t_seg % 0.6) < 0.45, 1.0, 0.02).astype(np.float32)
            seg_quiet = (0.08 * env * np.sin(2 * np.pi * 240.0 * t_seg)).astype(np.float32)
            seg_loud = (0.32 * env * np.sin(2 * np.pi * 290.0 * t_seg)).astype(np.float32)
            raw_wave = np.concatenate([sil_edge, seg_quiet, sil_gap, seg_loud, sil_edge])
            sf.write(str(raw_dir / "source_dynamic.wav"), raw_wave, sr, subtype="PCM_16")

            ref_wav = tmp / "target_ref.wav"
            sf.write(str(ref_wav), seg_quiet, sr, subtype="PCM_16")

            cfg_path = tmp / "group_norm_config.json"
            cfg_data = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["raw_dir"] = str(raw_dir)
            cfg_data["paths"]["output_dir"] = str(out_dir)
            cfg_data["speaker"]["name"] = "Kurisu"
            cfg_data["speaker"]["language"] = "JA"
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            # 1. Subprocess CLI run with --norm-method group_ebu_r128 and --skip-transcribe
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "voice_dataset_miner.py"),
                    "--config", str(cfg_path),
                    "--slicer", "energy",
                    "--norm-method", "group_ebu_r128",
                    "--skip-transcribe",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)

            meta_path = out_dir / "energy" / "metadata.json"
            csv_path = out_dir / "energy" / "metadata.csv"
            records = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(len(records), 2)
            for rec in records:
                self.assertEqual(rec["normalization_method"], "group_ebu_r128")
                self.assertIsNotNone(rec["source_group_gain_db"])
                self.assertIsInstance(rec["peak_limiter_trim_db"], (int, float))
                self.assertIsNotNone(rec["noise_floor_db"])
                self.assertIsNotNone(rec["speech_rms_db"])
                self.assertIsNotNone(rec["snr_db"])
                self.assertIsInstance(rec["possible_bgm"], bool)
                self.assertEqual(rec["snr_measured_on"], "raw_chunk")
                self.assertEqual(rec["speaker_purity"], "unknown")
                self.assertIsNone(rec["speaker_similarity"])
                self.assertIsNone(rec["speaker_margin"])
            # Both slices come from the same source so they share source_group_gain_db
            self.assertEqual(records[0]["source_group_gain_db"], records[1]["source_group_gain_db"])

            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            for col in (
                "normalization_method",
                "source_group_gain_db",
                "peak_limiter_trim_db",
                "noise_floor_db",
                "speech_rms_db",
                "snr_db",
                "possible_bgm",
                "snr_measured_on",
                "speaker_similarity",
                "speaker_margin",
                "speaker_purity",
            ):
                self.assertIn(col, rows[0])
            self.assertEqual(rows[0]["normalization_method"], "group_ebu_r128")
            self.assertEqual(rows[0]["snr_measured_on"], "raw_chunk")
            self.assertEqual(rows[0]["speaker_purity"], "unknown")

            # 2. Full enrichment run with mocked SpeakerPurityVerifier + FakeTranscriber
            #    verifying skip_asr_on_mismatch, REJECT (speaker_mismatch), and manifest.jsonl fields.
            sv_events = {"saved": 0, "released": 0, "transcribed": []}

            class FakeVerifier:
                def __init__(self, cfg=None, cache_dir=None, embedder_fn=None):
                    self.unavailable_reason = None

                def resolve_reference_centroid(self, ref_paths, neg_paths=None, *, retag_only=False):
                    return len(ref_paths) > 0

                def verify_slice(self, wav_path, audio_sha256=None, *, retag_only=False):
                    if Path(wav_path).name == "audio_00000.wav":
                        return {
                            "speaker_similarity": 0.91,
                            "speaker_margin": 0.42,
                            "speaker_purity": "match",
                            "speaker_verify_cached": False,
                        }
                    return {
                        "speaker_similarity": 0.22,
                        "speaker_margin": -0.15,
                        "speaker_purity": "mismatch",
                        "speaker_verify_cached": False,
                    }

                def save_cache(self):
                    sv_events["saved"] += 1

                def release(self):
                    sv_events["released"] += 1

            class FakeTranscriber:
                def __init__(self, model_size, device, compute_type, language="ja", beam_size=5):
                    pass

                def transcribe_file(self, audio_path: Path, duration_sec: float):
                    sv_events["transcribed"].append(audio_path.name)
                    text = "理論的にはその仮説が正しいわ。"
                    return {
                        "raw_text": text,
                        "canonical_text": text,
                        "avg_logprob": -0.20,
                        "no_speech_prob": 0.02,
                        "compression_ratio": 1.10,
                        "mean_word_prob": 0.92,
                        "speech_duration_sec": max(0.2, duration_sec - 0.3),
                        "clean_char_count": len(text),
                        "estimated_mora_count": float(len(text)),
                        "effective_cps": 4.0,
                        "effective_mora_rate": 4.5,
                        "hallucination_flags": [],
                    }

                def release(self):
                    pass

            with mock.patch.object(miner, "SpeakerPurityVerifier", FakeVerifier), mock.patch.object(
                miner, "HardenedWhisperTranscriber", FakeTranscriber
            ):
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "voice_dataset_miner.py",
                        "--config", str(cfg_path),
                        "--slicer", "energy",
                        "--device", "cpu",
                        "--skip-slicing",
                        "--speaker-verify",
                        "--speaker-ref", str(ref_wav),
                    ],
                ):
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        miner.main()

            self.assertEqual(sv_events["saved"], 1)
            self.assertEqual(sv_events["released"], 1)
            # Only audio_00000.wav (match) should be transcribed; audio_00001.wav (mismatch) skipped
            self.assertEqual(sv_events["transcribed"], ["audio_00000.wav"])

            final_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(final_meta[0]["qc"]["tier"], "GOLD")
            self.assertEqual(final_meta[0]["speaker_purity"], "match")
            self.assertEqual(final_meta[0]["speaker_similarity"], 0.91)
            self.assertEqual(final_meta[0]["snr_measured_on"], "raw_chunk")
            self.assertEqual(final_meta[0]["normalization_method"], "group_ebu_r128")

            self.assertEqual(final_meta[1]["qc"]["tier"], "REJECT")
            self.assertEqual(final_meta[1]["qc"]["reasons"], ["speaker_mismatch"])
            self.assertEqual(final_meta[1]["speaker_purity"], "mismatch")

            manifest_lines = (out_dir / "energy" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(manifest_lines), 1)
            manifest_entry = json.loads(manifest_lines[0])
            self.assertEqual(manifest_entry["normalization_method"], "group_ebu_r128")
            self.assertIsNotNone(manifest_entry["source_group_gain_db"])
            self.assertIsNotNone(manifest_entry["snr_db"])
            self.assertEqual(manifest_entry["snr_measured_on"], "raw_chunk")
            self.assertEqual(manifest_entry["speaker_purity"], "match")
            self.assertEqual(manifest_entry["speaker_similarity"], 0.91)
            self.assertEqual(manifest_entry["speaker_margin"], 0.42)

    def test_skip_transcribe_with_speaker_verify_does_not_bypass_retag_only_guard(self):
        import scripts.voice_dataset_miner as miner

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_dir = tmp / "processed"
            slices_dir = out_dir / "energy" / "slices"
            slices_dir.mkdir(parents=True)

            wav0 = slices_dir / "audio_00000.wav"
            wav1 = slices_dir / "audio_00001.wav"
            _write_synthetic_wav(wav0, 230.0)
            _write_synthetic_wav(wav1, 290.0)
            ref_wav = tmp / "ref.wav"
            _write_synthetic_wav(ref_wav, 230.0)

            cfg_path = tmp / "cfg.json"
            cfg_data = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["output_dir"] = str(out_dir)
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            class FakeVerifier:
                def __init__(self, cfg=None, cache_dir=None, embedder_fn=None):
                    self.unavailable_reason = None

                def resolve_reference_centroid(self, ref_paths, neg_paths=None, *, retag_only=False):
                    return True

                def verify_slice(self, wav_path, audio_sha256=None, *, retag_only=False):
                    purity = "match" if Path(wav_path).name == "audio_00000.wav" else "mismatch"
                    return {
                        "speaker_similarity": 0.90 if purity == "match" else 0.20,
                        "speaker_margin": None,
                        "speaker_purity": purity,
                        "speaker_verify_cached": False,
                    }

                def save_cache(self):
                    pass

                def release(self):
                    pass

            with mock.patch.object(miner, "SpeakerPurityVerifier", FakeVerifier):
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "voice_dataset_miner.py",
                        "--config", str(cfg_path),
                        "--slicer", "energy",
                        "--device", "cpu",
                        "--skip-slicing",
                        "--skip-transcribe",
                        "--speaker-verify",
                        "--speaker-ref", str(ref_wav),
                    ],
                ):
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        miner.main()

            meta_path = out_dir / "energy" / "metadata.json"
            records = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(len(records), 2)
            # Mismatch slice must NOT receive an empty asr_diagnostics block under --skip-transcribe
            for rec in records:
                self.assertNotIn("asr_diagnostics", rec)
                self.assertEqual(rec["qc"]["tier"], "PENDING_ASR")

            # Subsequent --retag-only must STILL refuse with exit code != 0
            proc_retag = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "voice_dataset_miner.py"),
                    "--config", str(cfg_path),
                    "--slicer", "energy",
                    "--retag-only",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_retag.returncode, 0)

            # Even if an empty asr_diagnostics placeholder exists without asr_model/text, --retag-only must refuse
            records[1]["asr_diagnostics"] = {"raw_text": "", "canonical_text": ""}
            records[1].setdefault("provenance", {})["asr_model"] = None
            meta_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            proc_retag2 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "voice_dataset_miner.py"),
                    "--config", str(cfg_path),
                    "--slicer", "energy",
                    "--retag-only",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_retag2.returncode, 0)

    def test_enforce_reject_on_mismatch_false_runs_asr_and_demotes_to_silver(self):
        import scripts.voice_dataset_miner as miner

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_dir = tmp / "processed"
            slices_dir = out_dir / "energy" / "slices"
            slices_dir.mkdir(parents=True)

            wav0 = slices_dir / "audio_00000.wav"
            wav1 = slices_dir / "audio_00001.wav"
            _write_synthetic_wav(wav0, 230.0)
            _write_synthetic_wav(wav1, 290.0)
            ref_wav = tmp / "ref.wav"
            _write_synthetic_wav(ref_wav, 230.0)

            cfg_path = tmp / "soft_mismatch_cfg.json"
            cfg_data = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["output_dir"] = str(out_dir)
            cfg_data["enrichment"]["qc_gates"]["speaker"]["enforce_reject_on_mismatch"] = False
            # Explicitly confirm skip_asr_on_mismatch remains True by default
            self.assertTrue(cfg_data["enrichment"]["speaker_verification"]["skip_asr_on_mismatch"])
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            transcribed = []

            class FakeVerifier:
                def __init__(self, cfg=None, cache_dir=None, embedder_fn=None):
                    self.unavailable_reason = None

                def resolve_reference_centroid(self, ref_paths, neg_paths=None, *, retag_only=False):
                    return True

                def verify_slice(self, wav_path, audio_sha256=None, *, retag_only=False):
                    purity = "match" if Path(wav_path).name == "audio_00000.wav" else "mismatch"
                    return {
                        "speaker_similarity": 0.90 if purity == "match" else 0.25,
                        "speaker_margin": None,
                        "speaker_purity": purity,
                        "speaker_verify_cached": False,
                    }

                def save_cache(self):
                    pass

                def release(self):
                    pass

            class FakeTranscriber:
                def __init__(self, model_size, device, compute_type, language="ja", beam_size=5):
                    pass

                def transcribe_file(self, audio_path: Path, duration_sec: float):
                    transcribed.append(audio_path.name)
                    text = "理論的には可能よ。"
                    return {
                        "raw_text": text,
                        "canonical_text": text,
                        "avg_logprob": -0.20,
                        "no_speech_prob": 0.02,
                        "compression_ratio": 1.10,
                        "mean_word_prob": 0.92,
                        "speech_duration_sec": max(0.2, duration_sec - 0.3),
                        "clean_char_count": len(text),
                        "estimated_mora_count": float(len(text)),
                        "effective_cps": 4.0,
                        "effective_mora_rate": 4.5,
                        "hallucination_flags": [],
                    }

                def release(self):
                    pass

            with mock.patch.object(miner, "SpeakerPurityVerifier", FakeVerifier), mock.patch.object(
                miner, "HardenedWhisperTranscriber", FakeTranscriber
            ):
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "voice_dataset_miner.py",
                        "--config", str(cfg_path),
                        "--slicer", "energy",
                        "--device", "cpu",
                        "--skip-slicing",
                        "--speaker-verify",
                        "--speaker-ref", str(ref_wav),
                    ],
                ):
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        miner.main()

            self.assertEqual(transcribed, ["audio_00000.wav", "audio_00001.wav"])
            records = json.loads((out_dir / "energy" / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(records[0]["qc"]["tier"], "GOLD")
            self.assertEqual(records[1]["qc"]["tier"], "SILVER")
            self.assertTrue(records[1]["qc"]["usable_for_training"])
            self.assertIn("speaker_mismatch", records[1]["qc"]["reasons"])
            self.assertEqual(records[1]["text"], "理論的には可能よ。")

    def test_speaker_verify_device_config_warnings_and_snr_gain_reversion(self):
        import scripts.voice_dataset_miner as miner

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_dir = tmp / "processed"
            slices_dir = out_dir / "energy" / "slices"
            slices_dir.mkdir(parents=True)

            sr = 44100
            t = np.linspace(0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
            env = np.where((t % 0.6) < 0.45, 1.0, 0.02).astype(np.float32)
            wave = (0.30 * env * np.sin(2 * np.pi * 240.0 * t)).astype(np.float32)
            wav0 = slices_dir / "audio_00000.wav"
            sf.write(str(wav0), wave, sr, subtype="PCM_16")

            # Seed legacy metadata with applied_gain_db=12.0 and no snr_measured_on
            meta_path = out_dir / "energy" / "metadata.json"
            meta_path.write_text(
                json.dumps(
                    [
                        {
                            "id": 0,
                            "filename": wav0.name,
                            "relative_path": f"energy/slices/{wav0.name}",
                            "absolute_path": str(wav0),
                            "source_file": "legacy.wav",
                            "start_time_sec": 0.0,
                            "end_time_sec": 3.0,
                            "slicer_method": "energy",
                            "duration_sec": 3.0,
                            "status": "CLEAN",
                            "clean_boundary": True,
                            "clipping_rate": 0.0,
                            "raw_rms_db": -26.0,
                            "raw_peak_db": -13.0,
                            "applied_gain_db": 12.0,
                        }
                    ]
                ),
                encoding="utf-8",
            )

            ref_wav = tmp / "ref.wav"
            sf.write(str(ref_wav), wave, sr, subtype="PCM_16")
            missing_neg = tmp / "does_not_exist_neg.wav"

            cfg_path = tmp / "sv_device_cfg.json"
            cfg_data = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text(encoding="utf-8"))
            cfg_data["paths"]["output_dir"] = str(out_dir)
            cfg_data["asr"]["device"] = "cuda"
            cfg_data["enrichment"]["speaker_verification"]["device"] = "cpu"
            cfg_data["enrichment"]["speaker_verification"]["negative_reference_audio"] = [str(missing_neg)]
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            captured_sv_devices = []

            class FakeVerifier:
                def __init__(self, cfg=None, cache_dir=None, embedder_fn=None):
                    captured_sv_devices.append((cfg or {}).get("device"))
                    self.unavailable_reason = None

                def resolve_reference_centroid(self, ref_paths, neg_paths=None, *, retag_only=False):
                    return True

                def verify_slice(self, wav_path, audio_sha256=None, *, retag_only=False):
                    return {
                        "speaker_similarity": 0.90,
                        "speaker_margin": None,
                        "speaker_purity": "match",
                        "speaker_verify_cached": False,
                    }

                def save_cache(self):
                    pass

                def release(self):
                    pass

            stdout_buf = io.StringIO()
            with mock.patch("torch.cuda.is_available", return_value=True), mock.patch.object(
                miner, "SpeakerPurityVerifier", FakeVerifier
            ):
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "voice_dataset_miner.py",
                        "--config", str(cfg_path),
                        "--slicer", "energy",
                        "--skip-slicing",
                        "--skip-transcribe",
                        "--speaker-verify",
                        "--speaker-ref", str(ref_wav),
                    ],
                ):
                    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(io.StringIO()):
                        miner.main()

            # enrichment.speaker_verification.device="cpu" must NOT be overwritten by asr.device="cuda"
            self.assertEqual(captured_sv_devices, ["cpu"])
            # Missing negative_reference_audio prints a warning
            self.assertIn("negative_reference_audio not found", stdout_buf.getvalue())

            # SNR on existing slice reverts applied_gain_db=12.0 before estimate_audio_snr
            records = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(records[0]["snr_measured_on"], "normalized_slice_gain_reverted")
            self.assertIsNotNone(records[0]["noise_floor_db"])
            self.assertLess(records[0]["noise_floor_db"], -40.0)

            # Passing --speaker-ref while speaker_verify is disabled prints a warning
            stdout_disabled = io.StringIO()
            with mock.patch("torch.cuda.is_available", return_value=True):
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "voice_dataset_miner.py",
                        "--config", str(cfg_path),
                        "--slicer", "energy",
                        "--skip-slicing",
                        "--skip-transcribe",
                        "--speaker-ref", str(ref_wav),
                    ],
                ):
                    with contextlib.redirect_stdout(stdout_disabled), contextlib.redirect_stderr(io.StringIO()):
                        miner.main()
            self.assertIn("--speaker-ref was provided, but speaker verification is disabled", stdout_disabled.getvalue())


if __name__ == "__main__":
    unittest.main()
