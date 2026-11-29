import json
import unittest
from pathlib import Path

from modules.tagging.classifier import TAGGER_VERSION, CategoryClassifier


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default_config.json"


class TestGenericClassifier(unittest.TestCase):
    def test_generic_domain_emotion_keys_resolve_default_acoustic_hints(self):
        rules = {
            "angry": {"label": "Angry", "keywords": ["furious"]},
            "sad": {"label": "Sad", "keywords": ["sorry"]},
            "happy": {"label": "Happy", "keywords": ["wonderful"]},
            "calm": {"label": "Calm", "keywords": ["steady"]},
            "default_label": "Neutral",
        }
        clf = CategoryClassifier(rules)
        rich = clf.classify_rich(
            "Stop right there!",
            stats={"raw_rms_db": -16.0},
            prosody={
                "voiced_fraction": 0.75,
                "spectral_flatness": 0.04,
                "spectral_centroid_hz": 1600.0,
                "f0_iqr_st": 7.0,
                "bins": {"pitch": "high", "speed": "fast", "energy": "high"},
            },
        )
        self.assertEqual(rich["auto_tags"]["primary"], "Angry")
        self.assertGreater(rich["auto_tags"]["scores"]["Angry"], rich["auto_tags"]["scores"]["Calm"])

    def test_arousal_uses_semitone_iqr_when_present(self):
        clf = CategoryClassifier({"default_label": "Neutral"})
        low_var = clf.classify_rich(
            "hello",
            stats={"raw_rms_db": -22.0},
            prosody={"f0_iqr_hz": 50.0, "f0_iqr_st": 2.5},
        )
        high_var = clf.classify_rich(
            "hello",
            stats={"raw_rms_db": -22.0},
            prosody={"f0_iqr_hz": 50.0, "f0_iqr_st": 7.5},
        )
        self.assertGreater(high_var["auto_tags"]["arousal_est"], low_var["auto_tags"]["arousal_est"])

    def test_configurable_delivery_and_abstention_thresholds(self):
        clf = CategoryClassifier(
            {"default_label": "Neutral"},
            classifier_cfg={"loud_rms_db": -18.0, "whisper_rms_db": -26.0},
        )
        loud = clf.classify_rich(
            "loud podcast",
            stats={"raw_rms_db": -17.0},
            prosody={"voiced_fraction": 0.7, "spectral_flatness": 0.04, "spectral_centroid_hz": 1200.0},
        )
        self.assertEqual(loud["delivery_mode"], "loud_strained")

        whisper = clf.classify_rich(
            "quiet whisper",
            stats={"raw_rms_db": -28.0},
            prosody={"voiced_fraction": 0.25, "spectral_flatness": 0.18, "spectral_centroid_hz": 1100.0},
        )
        self.assertEqual(whisper["delivery_mode"], "whisper_breathy")

    def test_all_generic_domain_stems_receive_default_hints_and_differentiate(self):
        stems = [
            "angry",
            "agitated",
            "furious",
            "rage",
            "excited",
            "joy",
            "happy",
            "cheerful",
            "sad",
            "melancholy",
            "sorrow",
            "calm",
            "gentle",
            "soft",
            "warm",
            "fear",
            "anxious",
            "nervous",
            "sarcastic",
            "teasing",
            "playful",
            "analytical",
            "intellectual",
            "serious",
            "defensive",
            "flustered",
            "high_emotion",
        ]
        rules = {stem: {"label": stem.title(), "keywords": []} for stem in stems}
        rules["default_label"] = "Neutral"
        clf = CategoryClassifier(rules)
        for _, label, _, hints in clf._categories:
            self.assertTrue(hints, f"Expected default acoustic hints for category {label}")

        # Verify positive vs negative valence categories reflect distinct directions
        sad_vs_calm = CategoryClassifier(
            {
                "sad": {"label": "Sad", "keywords": ["lonely"]},
                "calm": {"label": "Calm", "keywords": ["peaceful"]},
                "default_label": "Neutral",
            }
        )
        sad_res = sad_vs_calm.classify_rich(
            "I feel lonely…",
            stats={"raw_rms_db": -26.0},
            prosody={"bins": {"pitch": "low", "speed": "slow", "energy": "low"}},
        )
        calm_res = sad_vs_calm.classify_rich(
            "Everything is peaceful…",
            stats={"raw_rms_db": -26.0},
            prosody={"bins": {"pitch": "low", "speed": "slow", "energy": "low"}},
        )
        self.assertEqual(sad_res["auto_tags"]["primary"], "Sad")
        self.assertLess(sad_res["auto_tags"]["valence_est"], 0.0)
        self.assertEqual(calm_res["auto_tags"]["primary"], "Calm")
        self.assertGreater(calm_res["auto_tags"]["valence_est"], 0.0)

    def test_valence_prefers_semitone_slope_and_arousal_prefers_effective_unit_rate(self):
        clf = CategoryClassifier({"default_label": "Neutral"})
        # Equal Hz slope, different semitone slope -> semitone slope dominates
        flat_st = clf.classify_rich(
            "hello",
            stats={"raw_rms_db": -22.0},
            prosody={"f0_slope_hz_per_sec": 30.0, "f0_slope_st_per_sec": 1.0},
        )
        steep_st = clf.classify_rich(
            "hello",
            stats={"raw_rms_db": -22.0},
            prosody={"f0_slope_hz_per_sec": 30.0, "f0_slope_st_per_sec": 10.0},
        )
        self.assertGreater(steep_st["auto_tags"]["valence_est"], flat_st["auto_tags"]["valence_est"])

        # Legacy prosody without semitone keys still falls back cleanly to Hz
        legacy_hz = clf.classify_rich(
            "hello",
            stats={"raw_rms_db": -22.0},
            prosody={"f0_iqr_hz": 40.0, "f0_slope_hz_per_sec": 30.0},
        )
        self.assertGreater(legacy_hz["auto_tags"]["valence_est"], 0.0)

        # effective_unit_rate takes precedence over effective_mora_rate / effective_cps / chars_per_sec
        slow_unit = clf.classify_rich(
            "hello",
            stats={
                "raw_rms_db": -22.0,
                "chars_per_sec": 20.0,
                "asr_diagnostics": {
                    "effective_unit_rate": 2.5,
                    "effective_mora_rate": 15.0,
                    "effective_cps": 15.0,
                },
            },
            prosody={"f0_iqr_st": 4.0},
        )
        fast_unit = clf.classify_rich(
            "hello",
            stats={
                "raw_rms_db": -22.0,
                "chars_per_sec": 2.0,
                "asr_diagnostics": {
                    "effective_unit_rate": 11.0,
                    "effective_mora_rate": 2.0,
                    "effective_cps": 2.0,
                },
            },
            prosody={"f0_iqr_st": 4.0},
        )
        self.assertGreater(fast_unit["auto_tags"]["arousal_est"], slow_unit["auto_tags"]["arousal_est"])

    def test_extended_five_bin_labels_and_very_high_delivery_mode(self):
        rules = {
            "angry": {"label": "Angry", "keywords": []},
            "calm": {"label": "Calm", "keywords": []},
            "default_label": "Neutral",
        }
        clf = CategoryClassifier(rules)
        loud_five_bin = clf.classify_rich(
            "Wait!",
            stats={"raw_rms_db": -16.0},
            prosody={
                "voiced_fraction": 0.7,
                "spectral_flatness": 0.04,
                "spectral_centroid_hz": 1950.0,
                "bins": {"pitch": "very_high", "speed": "very_high", "energy": "very_high"},
            },
        )
        self.assertEqual(loud_five_bin["delivery_mode"], "loud_strained")
        self.assertEqual(loud_five_bin["auto_tags"]["primary"], "Angry")

        quiet_five_bin = clf.classify_rich(
            "…",
            stats={"raw_rms_db": -24.0},
            prosody={
                "voiced_fraction": 0.7,
                "spectral_flatness": 0.04,
                "spectral_centroid_hz": 1100.0,
                "bins": {"pitch": "very_low", "speed": "very_low", "energy": "very_low"},
            },
        )
        self.assertEqual(quiet_five_bin["auto_tags"]["primary"], "Calm")

    def test_abstention_and_fusion_knobs_and_default_config_match(self):
        from modules.tagging.classifier import DEFAULT_CLASSIFIER_CFG

        self.assertEqual(TAGGER_VERSION, "2.0.0")
        cfg_data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertIn("classifier", cfg_data["enrichment"])
        self.assertEqual(cfg_data["enrichment"]["classifier"], DEFAULT_CLASSIFIER_CFG)

        # Disabling abstain_on_pitch_energy_contradiction prevents abstention on high-pitch + low-energy
        rules = {
            "angry": {"label": "Angry", "keywords": []},
            "default_label": "Neutral",
        }
        no_abstain_clf = CategoryClassifier(
            rules,
            classifier_cfg={"abstain_on_pitch_energy_contradiction": False},
        )
        res = no_abstain_clf.classify_rich(
            "plain text",
            stats={"raw_rms_db": -30.0},
            prosody={"bins": {"pitch": "high", "speed": "normal", "energy": "low"}},
        )
        self.assertEqual(res["auto_tags"]["status"], "suggestion_only")
        self.assertNotEqual(res["auto_tags"]["primary"], "Uncertain")

        # Configurable fusion & secondary_threshold & loud_centroid_hz
        custom_clf = CategoryClassifier(
            {
                "angry": {"label": "Angry", "keywords": ["furious"]},
                "calm": {"label": "Calm", "keywords": []},
                "default_label": "Neutral",
            },
            classifier_cfg={
                "loud_centroid_hz": 1400.0,
                "lexical_weight": 0.9,
                "prosody_weight": 0.1,
                "secondary_threshold": 0.05,
                "tie_min_raw_score": 0.95,
            },
        )
        custom_res = custom_clf.classify_rich(
            "I am furious",
            stats={"raw_rms_db": -16.0},
            prosody={
                "spectral_centroid_hz": 1500.0,
                "bins": {"pitch": "low", "speed": "slow", "energy": "high"},
            },
        )
        self.assertEqual(custom_res["delivery_mode"], "loud_strained")
        self.assertEqual(custom_res["auto_tags"]["primary"], "Angry")
        self.assertIn("Calm", custom_res["auto_tags"]["secondary"])

    def test_case_insensitive_keyword_matching_for_latin_scripts(self):
        clf = CategoryClassifier(
            {
                "happy": {"label": "Happy", "keywords": ["welcome"]},
                "default_label": "Neutral",
            }
        )
        res = clf.classify_rich("Welcome to the show!", stats={"raw_rms_db": -20.0})
        self.assertEqual(res["text_cue"]["matched_category"], "Happy")
        self.assertEqual(res["text_cue"]["matched_keywords"], ["welcome"])
        self.assertEqual(res["auto_tags"]["primary"], "Happy")


if __name__ == "__main__":
    unittest.main()
