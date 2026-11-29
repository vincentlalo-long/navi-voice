import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from modules.enrichment.packager import export_enriched_dataset, select_reference_prompts
from modules.evaluation.enrichment.metrics import compute_enrichment_metrics
from modules.evaluation.enrichment.report import generate_enrichment_report
from modules.slicers.whisper_slicer import WhisperXSlicer


class TestPackagerAuditAndSlicerGeneric(unittest.TestCase):
    def test_packager_uses_expanded_language_label_and_config_ref_target_duration(self):
        records = [
            {
                "id": 0,
                "filename": "vi_00000.wav",
                "relative_path": "slices/vi_00000.wav",
                "absolute_path": "/tmp/vi_00000.wav",
                "source_file": "ep1.wav",
                "start_time_sec": 0.0,
                "end_time_sec": 5.0,
                "duration_sec": 5.0,
                "status": "CLEAN",
                "asr_diagnostics": {"canonical_text": "Xin chào mọi người.", "avg_logprob": -0.2},
                "vocal_expression": {"delivery_mode": "normal", "auto_tags": {"primary": "Calm", "confidence": 0.8}},
                "prosody": {"bins": {"pitch": "normal", "speed": "normal", "energy": "normal"}},
                "provenance": {"audio_sha256": "sha0"},
                "qc": {"tier": "GOLD", "usable_for_training": True, "usable_for_reference": True},
            },
            {
                "id": 1,
                "filename": "vi_00001.wav",
                "relative_path": "slices/vi_00001.wav",
                "absolute_path": "/tmp/vi_00001.wav",
                "source_file": "ep1.wav",
                "start_time_sec": 5.0,
                "end_time_sec": 13.0,
                "duration_sec": 8.0,
                "status": "CLEAN",
                "asr_diagnostics": {"canonical_text": "Hôm nay trời rất đẹp.", "avg_logprob": -0.2},
                "vocal_expression": {"delivery_mode": "normal", "auto_tags": {"primary": "Calm", "confidence": 0.8}},
                "prosody": {"bins": {"pitch": "normal", "speed": "normal", "energy": "normal"}},
                "provenance": {"audio_sha256": "sha1"},
                "qc": {"tier": "GOLD", "usable_for_training": True, "usable_for_reference": True},
            },
        ]
        # With target_duration_sec=8.0, the 8.0s clip outranks the 5.0s clip
        _, active = select_reference_prompts(records, target_duration_sec=8.0)
        self.assertEqual(active["Calm"][0]["filename"], "vi_00001.wav")

        with tempfile.TemporaryDirectory() as tmp:
            paths = export_enriched_dataset(
                records,
                Path(tmp),
                speaker_name="Linh",
                speaker_lang="VI",
                cfg={
                    "enrichment": {
                        "packager": {
                            "reference_target_duration_sec": 8.0,
                            "style_prompt_template": "{language} | {category} | {delivery} | {pitch}/{speed}/{energy}",
                        }
                    }
                },
            )
            first_line = json.loads(paths["manifest_jsonl"].read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(first_line["style_prompt"], "Vietnamese | Calm | normal | normal/normal/normal")
            ref_prompts = json.loads(paths["reference_prompts"].read_text(encoding="utf-8"))
            self.assertEqual(ref_prompts["Calm"][0]["filename"], "vi_00001.wav")

    def test_packager_derives_target_duration_from_custom_gold_window_and_exports_new_csv_cols(self):
        records = [
            {
                "id": 0,
                "filename": "fr_00000.wav",
                "relative_path": "slices/fr_00000.wav",
                "absolute_path": "/tmp/fr_00000.wav",
                "source_file": "ep1.wav",
                "start_time_sec": 0.0,
                "end_time_sec": 5.0,
                "duration_sec": 5.0,
                "status": "CLEAN",
                "asr_diagnostics": {
                    "canonical_text": "Bonjour tout le monde.",
                    "avg_logprob": -0.2,
                    "effective_unit_rate": 4.2,
                    "detected_language": "fr",
                    "language_probability": 0.985,
                },
                "prosody": {"f0_iqr_st": 3.45},
                "provenance": {"audio_sha256": "sha0"},
                "qc": {"tier": "GOLD", "usable_for_training": True, "usable_for_reference": True},
            },
            {
                "id": 1,
                "filename": "fr_00001.wav",
                "relative_path": "slices/fr_00001.wav",
                "absolute_path": "/tmp/fr_00001.wav",
                "source_file": "ep1.wav",
                "start_time_sec": 5.0,
                "end_time_sec": 13.0,
                "duration_sec": 8.0,
                "status": "CLEAN",
                "asr_diagnostics": {
                    "canonical_text": "Il fait beau aujourd'hui.",
                    "avg_logprob": -0.2,
                    "effective_unit_rate": 4.6,
                    "detected_language": "fr",
                    "language_probability": 0.991,
                },
                "prosody": {"f0_iqr_st": 4.10},
                "provenance": {"audio_sha256": "sha1"},
                "qc": {"tier": "GOLD", "usable_for_training": True, "usable_for_reference": True},
            },
        ]

        # Custom gold reference window [6.0, 10.0] -> midpoint 8.0s favors fr_00001.wav over 5.0s
        with tempfile.TemporaryDirectory() as tmp:
            paths = export_enriched_dataset(
                copy.deepcopy(records),
                Path(tmp),
                speaker_name="Claire",
                speaker_lang="fr",
                cfg={
                    "emotion_rules": {"default_label": "Neutral"},
                    "enrichment": {
                        "qc_gates": {
                            "gold": {
                                "reference_min_duration_sec": 6.0,
                                "reference_max_duration_sec": 10.0,
                            }
                        },
                        "packager": {
                            "reference_target_duration_sec": None,
                        },
                    },
                },
            )
            ref_prompts = json.loads(paths["reference_prompts"].read_text(encoding="utf-8"))
            self.assertIn("Neutral", ref_prompts)
            self.assertEqual(ref_prompts["Neutral"][0]["filename"], "fr_00001.wav")

            first_manifest = json.loads(paths["manifest_jsonl"].read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(
                first_manifest["style_prompt"],
                "French speaker, Neutral tone, normal delivery, normal pitch, normal speed, normal energy.",
            )

            with paths["metadata_csv"].open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["f0_iqr_st"], "3.45")
            self.assertEqual(rows[0]["effective_unit_rate"], "4.2")
            self.assertEqual(rows[0]["detected_language"], "fr")
            self.assertEqual(rows[0]["language_probability"], "0.985")

        # Default gold window preserves 5.2s target (so 5.0s beats 8.0s)
        with tempfile.TemporaryDirectory() as tmp_default:
            paths_default = export_enriched_dataset(
                copy.deepcopy(records),
                Path(tmp_default),
                speaker_name="Claire",
                speaker_lang="fr",
                cfg={
                    "enrichment": {
                        "packager": {
                            "style_prompt_template": "{unknown_key}",  # invalid template falls back safely
                        }
                    }
                },
            )
            ref_default = json.loads(paths_default["reference_prompts"].read_text(encoding="utf-8"))
            self.assertEqual(ref_default["Neutral/Dialogue"][0]["filename"], "fr_00000.wav")
            first_default = json.loads(paths_default["manifest_jsonl"].read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("French speaker, Neutral/Dialogue tone", first_default["style_prompt"])

    def test_select_reference_prompts_honors_default_label(self):
        records = [
            {
                "id": 0,
                "filename": "gen_00000.wav",
                "source_file": "ep1.wav",
                "duration_sec": 5.0,
                "asr_diagnostics": {"canonical_text": "Hello.", "avg_logprob": -0.2},
                "qc": {"tier": "GOLD", "usable_for_training": True, "usable_for_reference": True},
            }
        ]
        _, active = select_reference_prompts(records, default_label="Neutral")
        self.assertIn("Neutral", active)
        self.assertEqual(active["Neutral"][0]["effective_category"], "Neutral")

    def test_metrics_acoustic_safe_honors_custom_silver_cfg(self):
        records = [
            {
                "status": "SAFE",
                "duration_sec": 14.0,  # > default 12.0s, but <= custom 15.0s
                "clipping_rate": 0.0,
                "asr_diagnostics": {"canonical_text": "hello world", "hallucination_flags": []},
                "qc": {"tier": "SILVER", "usable_for_training": True, "usable_for_reference": False},
            }
        ]
        custom_cfg = {"enrichment": {"qc_gates": {"silver": {"max_duration_sec": 15.0}}}}
        metrics = compute_enrichment_metrics(records, cfg=custom_cfg)
        self.assertEqual(metrics["waterfall"]["acoustic_safe"], 1)

    def test_metrics_and_report_honor_min_voiced_fraction_and_summarize_new_fields(self):
        records = [
            {
                "id": 0,
                "filename": "vi_00000.wav",
                "duration_sec": 4.0,
                "status": "CLEAN",
                "clipping_rate": 0.0,
                "raw_rms_db": -20.0,
                "asr_diagnostics": {
                    "canonical_text": "Xin chào.",
                    "avg_logprob": -0.2,
                    "no_speech_prob": 0.02,
                    "compression_ratio": 1.1,
                    "effective_cps": 5.0,
                    "effective_unit_rate": 3.5,
                    "effective_mora_rate": 3.5,
                    "hallucination_flags": [],
                },
                "prosody": {
                    "f0_median_hz": 200.0,
                    "f0_iqr_hz": 25.0,
                    "f0_iqr_st": 2.4,
                    "voiced_fraction": 0.25,
                    "spectral_centroid_hz": 1200.0,
                    "spectral_flatness": 0.05,
                    "energy_std_db": 3.0,
                    "crest_factor_db": 12.0,
                },
                "vocal_expression": {"delivery_mode": "normal", "auto_tags": {"primary": "Neutral"}},
                "qc": {"tier": "GOLD", "usable_for_training": True, "usable_for_reference": True},
            },
            {
                "id": 1,
                "filename": "vi_00001.wav",
                "duration_sec": 5.0,
                "status": "CLEAN",
                "clipping_rate": 0.0,
                "raw_rms_db": -19.0,
                "asr_diagnostics": {
                    "canonical_text": "Cảm ơn bạn.",
                    "avg_logprob": -0.15,
                    "no_speech_prob": 0.01,
                    "compression_ratio": 1.0,
                    "effective_cps": 6.0,
                    "effective_unit_rate": 4.5,
                    "effective_mora_rate": 4.5,
                    "hallucination_flags": [],
                },
                "prosody": {
                    "f0_median_hz": 240.0,
                    "f0_iqr_hz": 40.0,
                    "f0_iqr_st": 3.6,
                    "voiced_fraction": 0.65,
                    "spectral_centroid_hz": 1500.0,
                    "spectral_flatness": 0.03,
                    "energy_std_db": 4.0,
                    "crest_factor_db": 13.0,
                },
                "vocal_expression": {"delivery_mode": "normal", "auto_tags": {"primary": "Neutral"}},
                "qc": {"tier": "GOLD", "usable_for_training": True, "usable_for_reference": True},
            },
        ]

        custom_cfg = {
            "enrichment": {
                "prosody": {"min_voiced_fraction_for_pitch_bins": 0.40},
            }
        }
        metrics = compute_enrichment_metrics(records, cfg=custom_cfg)
        ps = metrics["prosody_summary"]
        self.assertEqual(ps["voiced_count"], 1)
        self.assertEqual(ps["unvoiced_count"], 1)
        self.assertEqual(ps["f0_iqr_st"]["count"], 1)
        self.assertAlmostEqual(ps["f0_iqr_st"]["mean"], 3.6, places=3)
        self.assertEqual(ps["effective_unit_rate"]["count"], 2)
        self.assertAlmostEqual(ps["effective_unit_rate"]["mean"], 4.0, places=3)

        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_enrichment_report(records, Path(tmp), cfg=custom_cfg)
            md = paths["enrichment_report_md"].read_text(encoding="utf-8")
            self.assertIn("0.40", md)
            self.assertIn("`f0_iqr_st`", md)
            self.assertIn("`effective_unit_rate`", md)

    def test_whisper_slicer_splits_on_ascii_period_but_not_decimals_or_abbreviations(self):
        slicer = WhisperXSlicer(language="en", min_length_ms=2000, max_length_ms=12000)
        words = [
            SimpleNamespace(start=0.0, end=0.3, word=" Dr."),
            SimpleNamespace(start=0.31, end=0.7, word=" Smith"),
            SimpleNamespace(start=0.71, end=1.1, word=" paid"),
            SimpleNamespace(start=1.11, end=1.5, word=" 3.14"),
            SimpleNamespace(start=1.51, end=2.0, word=" dollars."),
            SimpleNamespace(start=2.05, end=2.5, word=" Thanks!"),
        ]
        sentences = slicer._group_words_into_sentences(words)
        self.assertEqual(len(sentences), 2)
        self.assertAlmostEqual(sentences[0][0], 0.0)
        self.assertAlmostEqual(sentences[0][1], 2.0)
        self.assertAlmostEqual(sentences[1][0], 2.05)

    def test_whisper_slicer_is_sentence_end_token_edge_cases(self):
        for tok in (
            "はい。",
            "すごい！",
            "本当？",
            "Wait!",
            "What?",
            "Well…",
            "line\n",
            " done.",
            ' "done."',
            " 1999.",
            " 3.14.",
            "...",
            ".",
        ):
            self.assertTrue(WhisperXSlicer._is_sentence_end_token(tok), msg=f"Expected True for {tok!r}")

        for tok in (
            "",
            "   ",
            "word",
            "3.14",
            " Mr.",
            "Mrs.",
            "Ms.",
            "Dr.",
            "Prof.",
            "Sr.",
            "Jr.",
            "St.",
            "vs.",
            "etc.",
            "e.g.",
            "i.e.",
            "U.S.",
            "U.K.",
            "TP.",
            " A.",
            "j.",
            ' "Dr.',
            "etc.,",
        ):
            self.assertFalse(WhisperXSlicer._is_sentence_end_token(tok), msg=f"Expected False for {tok!r}")


if __name__ == "__main__":
    unittest.main()
