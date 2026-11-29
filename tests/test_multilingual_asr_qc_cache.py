import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from modules.enrichment.asr import HardenedWhisperTranscriber
from modules.enrichment.quality_control import (
    evaluate_asr_gates,
    evaluate_corpus_rate_outliers,
    evaluate_slice_qc,
)
from modules.enrichment.schema import (
    finalize_record_v2,
    merge_cached_record,
    resolve_effective_emotion,
)


class _DummyWhisperModel:
    def __init__(self, text, detected_lang="en", lang_prob=0.95):
        self.text = text
        self.detected_lang = detected_lang
        self.lang_prob = lang_prob
        self.last_kwargs = None

    def transcribe(self, audio_path, **kwargs):
        self.last_kwargs = kwargs
        seg = SimpleNamespace(
            text=self.text,
            avg_logprob=-0.25,
            no_speech_prob=0.05,
            tokens=[1, 2, 3, 4],
            words=[
                SimpleNamespace(start=0.0, end=1.0, probability=0.92),
                SimpleNamespace(start=1.0, end=2.0, probability=0.90),
            ],
        )
        info = SimpleNamespace(
            language=self.detected_lang,
            language_probability=self.lang_prob,
        )
        return [seg], info


class TestMultilingualAsrQcCache(unittest.TestCase):
    def test_asr_dispatches_language_and_captures_info_metadata(self):
        dummy = _DummyWhisperModel("(laughter) Hello world!!!", detected_lang="en", lang_prob=0.97)
        tr = HardenedWhisperTranscriber("large-v3", "cpu", "int8", language="en", model=dummy)
        diag = tr.transcribe_file(Path("dummy.wav"), duration_sec=2.0)
        self.assertEqual(diag["canonical_text"], "Hello world!")
        self.assertEqual(diag["detected_language"], "en")
        self.assertAlmostEqual(diag["language_probability"], 0.97, places=4)
        self.assertEqual(diag["speech_unit_type"], "syllable_est")
        self.assertEqual(dummy.last_kwargs["language"], "en")

    def test_asr_auto_language_passes_none_to_whisper_and_uses_detected_profile(self):
        dummy = _DummyWhisperModel("Xin chào các bạn!", detected_lang="vi", lang_prob=0.93)
        tr = HardenedWhisperTranscriber("large-v3", "cpu", "int8", language="auto", model=dummy)
        diag = tr.transcribe_file(Path("dummy.wav"), duration_sec=2.0)
        self.assertIsNone(dummy.last_kwargs["language"])
        self.assertEqual(diag["language"], "vi")
        self.assertEqual(diag["speech_unit_type"], "syllable")

    def test_cache_invalidates_when_asr_language_changes_but_keeps_human_review(self):
        fresh = {"filename": "a.wav", "duration_sec": 3.0}
        cached = {
            "provenance": {"audio_sha256": "abc", "asr_model": "large-v3", "asr_language": "ja"},
            "human_review": {"reviewed": True, "verified_primary": "Calm", "verified_delivery": "normal", "notes": "ok"},
            "asr_diagnostics": {"canonical_text": "こんにちは"},
        }
        merged_en, reused_en = merge_cached_record(
            fresh, cached, "abc", expected_asr_model="large-v3", expected_asr_language="en"
        )
        self.assertFalse(reused_en)
        self.assertTrue(merged_en["human_review"]["reviewed"])
        self.assertNotIn("asr_diagnostics", merged_en)

        # Legacy cache without provenance.asr_language still reuses when expected is ja
        legacy_cached = {
            "provenance": {"audio_sha256": "abc", "asr_model": "large-v3"},
            "asr_diagnostics": {"canonical_text": "こんにちは"},
        }
        _, reused_legacy = merge_cached_record(
            fresh, legacy_cached, "abc", expected_asr_model="large-v3", expected_asr_language="ja"
        )
        self.assertTrue(reused_legacy)

    def test_english_speech_at_22_cps_passes_gold_with_default_config(self):
        cfg = json.loads(Path("configs/default_config.json").read_text(encoding="utf-8"))
        cfg["asr"]["language"] = "en"
        asr_diag = {
            "raw_text": "Welcome back to the podcast everyone, glad you are here!",
            "canonical_text": "Welcome back to the podcast everyone, glad you are here!",
            "language": "en",
            "detected_language": "en",
            "language_probability": 0.96,
            "avg_logprob": -0.25,
            "no_speech_prob": 0.05,
            "compression_ratio": 1.3,
            "mean_word_prob": 0.90,
            "clean_char_count": 44,
            "effective_cps": 22.0,
            "effective_unit_rate": 7.0,
            "effective_mora_rate": 7.0,
            "hallucination_flags": [],
        }
        flags = evaluate_asr_gates(asr_diag, duration_sec=4.0, cfg=cfg, language="en")
        self.assertEqual(flags, [])
        rec = {
            "status": "CLEAN",
            "duration_sec": 4.0,
            "clipping_rate": 0.0,
            "asr_diagnostics": asr_diag,
            "vocal_expression": {"auto_tags": {"primary": "Neutral"}},
        }
        qc = evaluate_slice_qc(rec, cfg=cfg, language="en", default_label="Neutral")
        self.assertEqual(qc["tier"], "GOLD")
        self.assertTrue(qc["usable_for_reference"])

    def test_language_mismatch_and_low_lang_prob_flags(self):
        asr_diag = {
            "raw_text": "Bonjour tout le monde",
            "canonical_text": "Bonjour tout le monde",
            "language": "en",
            "detected_language": "fr",
            "language_probability": 0.55,
            "avg_logprob": -0.3,
            "no_speech_prob": 0.05,
            "compression_ratio": 1.2,
            "mean_word_prob": 0.85,
            "clean_char_count": 18,
            "effective_cps": 9.0,
            "effective_unit_rate": 3.0,
        }
        flags = evaluate_asr_gates(
            asr_diag,
            duration_sec=2.5,
            cfg={"min_language_probability": 0.80, "enforce_expected_language": True},
            language="en",
        )
        self.assertIn("ASR_LOW_LANG_PROB", flags)
        self.assertIn("ASR_LANG_MISMATCH", flags)

    def test_emilia_iqr_corpus_rate_outlier_gate(self):
        records = [
            {
                "speaker": "spk",
                "asr_diagnostics": {
                    "effective_unit_rate": 6.0 + (i % 3) * 0.2,
                    "hallucination_flags": [],
                },
                "qc": {"tier": "GOLD"},
            }
            for i in range(24)
        ]
        records.append(
            {
                "speaker": "spk",
                "asr_diagnostics": {"effective_unit_rate": 25.0, "hallucination_flags": []},
                "qc": {"tier": "SILVER"},
            }
        )
        bounds = evaluate_corpus_rate_outliers(
            records,
            cfg={"enable_iqr_rate_filter": True, "iqr_multiplier": 1.5, "iqr_min_samples": 20},
        )
        self.assertIn("spk", bounds)
        self.assertIn("ASR_IQR_RATE_OUTLIER", records[-1]["asr_diagnostics"]["hallucination_flags"])
        self.assertEqual(records[0]["asr_diagnostics"]["hallucination_flags"], [])

    def test_resolve_effective_emotion_respects_custom_default_label(self):
        cat, delivery, verified = resolve_effective_emotion({}, default_label="Neutral")
        self.assertEqual((cat, delivery, verified), ("Neutral", "normal", False))
        rec = finalize_record_v2({}, default_label="Neutral")
        self.assertEqual(rec["category"], "Neutral")

    def test_english_over_rate_and_legacy_mora_rate_override(self):
        cfg = json.loads(Path("configs/default_config.json").read_text(encoding="utf-8"))
        cfg["asr"]["language"] = "en"
        diag = {
            "raw_text": "Fast speech sample",
            "canonical_text": "Fast speech sample",
            "language": "en",
            "avg_logprob": -0.2,
            "no_speech_prob": 0.05,
            "compression_ratio": 1.1,
            "mean_word_prob": 0.9,
            "clean_char_count": 16,
            "effective_cps": 20.0,
            "effective_unit_rate": 16.0,  # > EN default 14.0, < JA default 25.0
        }
        flags = evaluate_asr_gates(diag, duration_sec=2.0, cfg=cfg, language="en")
        self.assertIn("ASR_OVER_RATE", flags)

        legacy_override = {"enrichment": {"qc_gates": {"asr": {"max_effective_mora_rate": 10.0}}}}
        flags_legacy = evaluate_asr_gates(
            {**diag, "effective_unit_rate": 12.0},
            duration_sec=2.0,
            cfg=legacy_override,
            language="en",
        )
        self.assertIn("ASR_OVER_RATE", flags_legacy)

    def test_extra_boh_substrings_and_auto_language_mismatch_suppression(self):
        diag = {
            "raw_text": "Please visit custom outro channel",
            "canonical_text": "Please visit custom outro channel",
            "language": "fr",
            "detected_language": "fr",
            "language_probability": 0.92,
            "avg_logprob": -0.2,
            "no_speech_prob": 0.05,
            "compression_ratio": 1.1,
            "mean_word_prob": 0.9,
            "clean_char_count": 29,
            "effective_cps": 12.0,
            "effective_unit_rate": 4.5,
        }
        flags = evaluate_asr_gates(
            diag,
            duration_sec=2.5,
            cfg={
                "asr": {"language": "auto"},
                "enrichment": {
                    "qc_gates": {
                        "asr": {
                            "enforce_expected_language": True,
                            "extra_boh_substrings": ["custom outro"],
                        }
                    }
                },
            },
            language="auto",
        )
        self.assertIn("ASR_BOH_BLACKLIST", flags)
        self.assertNotIn("ASR_LANG_MISMATCH", flags)

    def test_cache_legacy_ja_invalidated_for_en_and_reused_preserves_language(self):
        fresh = {"filename": "a.wav", "duration_sec": 3.0}
        legacy_cached = {
            "provenance": {"audio_sha256": "abc", "asr_model": "large-v3"},
            "asr_diagnostics": {"canonical_text": "こんにちは"},
        }
        _, reused_en = merge_cached_record(
            fresh, legacy_cached, "abc", expected_asr_model="large-v3", expected_asr_language="en"
        )
        self.assertFalse(reused_en)

        en_cached = {
            "provenance": {"audio_sha256": "abc", "asr_model": "large-v3", "asr_language": "en-US"},
            "asr_diagnostics": {"canonical_text": "Hello"},
        }
        merged_en, reused_match = merge_cached_record(
            fresh, en_cached, "abc", expected_asr_model="large-v3", expected_asr_language="en"
        )
        self.assertTrue(reused_match)
        self.assertEqual(merged_en["provenance"]["asr_language"], "en-US")

    def test_iqr_outlier_disabled_min_samples_and_idempotency(self):
        records = [
            {
                "speaker": "spk",
                "asr_diagnostics": {"effective_unit_rate": 6.0, "hallucination_flags": []},
            }
            for _ in range(20)
        ] + [
            {
                "speaker": "spk",
                "asr_diagnostics": {"effective_unit_rate": 25.0, "hallucination_flags": []},
            }
        ]
        # Disabled by default -> no bounds, no flags
        self.assertEqual(evaluate_corpus_rate_outliers(records, cfg={}), {})
        self.assertEqual(records[-1]["asr_diagnostics"]["hallucination_flags"], [])

        # Below min_samples -> skipped
        self.assertEqual(
            evaluate_corpus_rate_outliers(
                records[:10],
                cfg={"enable_iqr_rate_filter": True, "iqr_min_samples": 20},
            ),
            {},
        )

        # Enabled and re-run twice -> zero duplicate flags, constant cluster not self-flagged
        cfg_iqr = {"enable_iqr_rate_filter": True, "iqr_multiplier": 1.5, "iqr_min_samples": 20}
        bounds1 = evaluate_corpus_rate_outliers(records, cfg=cfg_iqr)
        bounds2 = evaluate_corpus_rate_outliers(records, cfg=cfg_iqr)
        self.assertIn("spk", bounds1)
        self.assertEqual(bounds1, bounds2)
        self.assertEqual(records[0]["asr_diagnostics"]["hallucination_flags"], [])
        self.assertEqual(records[-1]["asr_diagnostics"]["hallucination_flags"], ["ASR_IQR_RATE_OUTLIER"])


if __name__ == "__main__":
    unittest.main()
