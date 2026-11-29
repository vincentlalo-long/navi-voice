import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from modules.enrichment.packager import export_enriched_dataset, select_reference_prompts
from modules.evaluation.enrichment.metrics import compute_enrichment_metrics
from modules.evaluation.enrichment.report import generate_enrichment_report
from modules.evaluation.enrichment.visualize import plot_prosody_acoustic_space_png
from modules.slicers.hybrid_slicer import HybridSlicer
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

    def test_whisper_and_hybrid_slicers_resolve_auto_and_none_language_to_none(self):
        for raw_lang in (None, "", "   ", "auto", "AUTO", "unknown", "und", "generic"):
            slicer = WhisperXSlicer(language=raw_lang)
            self.assertIsNone(slicer.language, msg=f"Expected None for direct init {raw_lang!r}")
            from_cfg = WhisperXSlicer.from_config({"language": raw_lang})
            self.assertIsNone(from_cfg.language, msg=f"Expected None for from_config {raw_lang!r}")
            hybrid = HybridSlicer.from_config({"language": raw_lang})
            self.assertIsNone(hybrid.language, msg=f"Expected None for HybridSlicer {raw_lang!r}")

        self.assertEqual(WhisperXSlicer().language, "ja")
        self.assertEqual(WhisperXSlicer.from_config({}).language, "ja")
        self.assertEqual(WhisperXSlicer.from_config({"language": "en-US"}).language, "en")
        self.assertEqual(WhisperXSlicer(language="VI").language, "vi")

        class _FakeWhisperModel:
            def __init__(self):
                self.calls = []

            def transcribe(self, audio, **kwargs):
                self.calls.append(kwargs)
                seg = SimpleNamespace(
                    start=0.0,
                    end=1.0,
                    text="Hello.",
                    words=[SimpleNamespace(start=0.0, end=1.0, word="Hello.")],
                )
                return [seg], SimpleNamespace(language="en")

        fake_model = _FakeWhisperModel()
        auto_slicer = WhisperXSlicer.from_config({"language": "auto"})
        auto_slicer._model = fake_model
        auto_slicer._extract_words(np.zeros(16000, dtype=np.float32), 16000)
        self.assertEqual(len(fake_model.calls), 1)
        self.assertIsNone(fake_model.calls[0]["language"])

    def test_prosody_acoustic_space_plot_honors_cfg_thresholds_and_default_label(self):
        records = [
            {
                "id": 0,
                "filename": "en_00000.wav",
                "duration_sec": 4.0,
                "status": "CLEAN",
                "clipping_rate": 0.0,
                "raw_rms_db": -25.0,
                "asr_diagnostics": {
                    "canonical_text": "First utterance.",
                    "avg_logprob": -0.30,
                    "no_speech_prob": 0.02,
                    "compression_ratio": 1.2,
                    "effective_cps": 12.0,
                    "hallucination_flags": [],
                },
                "prosody": {
                    "f0_median_hz": 180.0,
                    "voiced_fraction": 0.25,  # >= 0.15 default, < 0.40 custom
                },
                "qc": {"tier": "GOLD", "usable_for_training": True, "usable_for_reference": True},
            },
            {
                "id": 1,
                "filename": "en_00001.wav",
                "duration_sec": 5.0,
                "status": "CLEAN",
                "clipping_rate": 0.0,
                "raw_rms_db": -16.0,
                "asr_diagnostics": {
                    "canonical_text": "Second English utterance for rate check.",
                    "avg_logprob": -0.70,
                    "no_speech_prob": 0.03,
                    "compression_ratio": 1.4,
                    "effective_cps": 22.0,
                    "hallucination_flags": [],
                },
                "prosody": {
                    "f0_median_hz": 240.0,
                    "voiced_fraction": 0.70,
                },
                "qc": {"tier": "SILVER", "usable_for_training": True, "usable_for_reference": False},
            },
        ]
        en_cfg = {
            "asr": {"language": "en"},
            "emotion_rules": {"default_label": "NeutralCustom"},
            "enrichment": {
                "prosody": {"min_voiced_fraction_for_pitch_bins": 0.40},
                "classifier": {"whisper_rms_db": -35.0, "loud_rms_db": -16.5},
                "qc_gates": {
                    "silver": {"min_avg_logprob": -1.2, "max_compression_ratio": 2.6},
                    "gold": {"min_avg_logprob": -0.5, "max_compression_ratio": 1.9},
                },
            },
        }

        import matplotlib.pyplot as plt

        captured_figs = []
        orig_subplots = plt.subplots

        def _capture_subplots(*args, **kwargs):
            fig, axes = orig_subplots(*args, **kwargs)
            captured_figs.append(fig)
            return fig, axes

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "audit"
            with mock.patch("matplotlib.pyplot.subplots", side_effect=_capture_subplots):
                paths = generate_enrichment_report(records, out_dir, cfg=en_cfg)
            self.assertTrue(paths["prosody_acoustic_space_png"].is_file())

            # generate_enrichment_report creates 3 figures; prosody_acoustic_space is the 2nd (2x2 axes)
            prosody_figs = [f for f in captured_figs if len(f.axes) == 4]
            self.assertEqual(len(prosody_figs), 1)
            ax1, ax2, ax3, ax4 = prosody_figs[0].axes

            ax1_labels = [lbl.get_text() for lbl in ax1.get_xticklabels()]
            self.assertEqual(ax1_labels, ["NeutralCustom"])
            # Only rec1 (vf=0.70 >= 0.40) should contribute to F0 boxplot (median=240.0)
            self.assertAlmostEqual(float(ax1.lines[4].get_ydata()[0]), 240.0, places=2)

            ax2_legend = [t.get_text() for t in ax2.get_legend().get_texts()]
            self.assertIn("Quiet Ref (-35 dB)", ax2_legend)
            self.assertIn("Loud Ref (-16.5 dB)", ax2_legend)
            ax2_xvals = [float(line.get_xdata()[0]) for line in ax2.get_lines() if len(line.get_xdata()) == 2]
            self.assertIn(-35.0, ax2_xvals)
            self.assertIn(-16.5, ax2_xvals)

            ax3_legend = [t.get_text() for t in ax3.get_legend().get_texts()]
            self.assertIn("Min Silver Gate (3 cps)", ax3_legend)
            self.assertIn("Max Silver Gate (32 cps)", ax3_legend)
            self.assertIn("Valid Rate Band [3, 32]", ax3_legend)
            self.assertNotIn("Valid Rate Band [1.2, 18.0]", ax3_legend)
            ax3_xvals = [float(line.get_xdata()[0]) for line in ax3.get_lines() if len(line.get_xdata()) == 2]
            self.assertIn(3.0, ax3_xvals)
            self.assertIn(32.0, ax3_xvals)

            ax4_legend = [t.get_text() for t in ax4.get_legend().get_texts()]
            self.assertIn("Silver Min Logprob (-1.2)", ax4_legend)
            self.assertIn("Silver Max Compression (2.6)", ax4_legend)
            self.assertIn("Gold Min Logprob (-0.5)", ax4_legend)
            self.assertIn("Gold Max Compression (1.9)", ax4_legend)

        # Fallback when cfg is None preserves Japanese defaults [1.2, 18] and Neutral/Dialogue
        captured_figs.clear()
        with tempfile.TemporaryDirectory() as tmp_default:
            out_png = Path(tmp_default) / "default_prosody.png"
            with mock.patch("matplotlib.pyplot.subplots", side_effect=_capture_subplots):
                plot_prosody_acoustic_space_png(records, out_png)
            self.assertTrue(out_png.is_file())
            ax1_d, ax2_d, ax3_d, _ = captured_figs[0].axes
            self.assertEqual([lbl.get_text() for lbl in ax1_d.get_xticklabels()], ["Neutral/Dialogue"])
            ax2_d_legend = [t.get_text() for t in ax2_d.get_legend().get_texts()]
            self.assertIn("Quiet Ref (-32 dB)", ax2_d_legend)
            self.assertIn("Loud Ref (-14 dB)", ax2_d_legend)
            ax3_d_legend = [t.get_text() for t in ax3_d.get_legend().get_texts()]
            self.assertIn("Valid Rate Band [1.2, 18]", ax3_d_legend)

        # Auto/default config with Vietnamese records resolves Vietnamese rate band [2.5, 30]
        captured_figs.clear()
        vi_records = [
            {
                "id": 0,
                "asr_diagnostics": {
                    "language": "vi",
                    "effective_cps": 24.0,
                    "avg_logprob": -0.2,
                    "compression_ratio": 1.1,
                },
                "qc": {"tier": "GOLD"},
            }
        ]
        default_cfg_with_ja = {"asr": {"language": "ja"}}
        with tempfile.TemporaryDirectory() as tmp_vi:
            out_vi = Path(tmp_vi) / "vi_prosody.png"
            with mock.patch("matplotlib.pyplot.subplots", side_effect=_capture_subplots):
                plot_prosody_acoustic_space_png(vi_records, out_vi, cfg=default_cfg_with_ja)
            ax3_vi_legend = [t.get_text() for t in captured_figs[0].axes[2].get_legend().get_texts()]
            self.assertIn("Valid Rate Band [2.5, 30]", ax3_vi_legend)


if __name__ == "__main__":
    unittest.main()
