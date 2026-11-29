import unittest

from modules.enrichment.lang_profiles import (
    get_boh_substrings,
    get_language_label,
    get_language_profile,
    normalize_language_code,
)
from modules.enrichment.text_norm import (
    canonicalize_text,
    compute_speaking_rates,
    count_phonetic_units,
    detect_boh_hallucination,
    detect_repetition_anomaly,
)


class TestLangProfilesAndTextNorm(unittest.TestCase):
    def test_normalize_language_code_and_labels(self):
        self.assertEqual(normalize_language_code("JA"), "ja")
        self.assertEqual(normalize_language_code("jp"), "ja")
        self.assertEqual(normalize_language_code("en-US"), "en")
        self.assertEqual(normalize_language_code("vi-VN"), "vi")
        self.assertEqual(normalize_language_code("zh-CN"), "zh")
        self.assertEqual(normalize_language_code("auto"), "generic")
        self.assertEqual(normalize_language_code(None), "generic")
        self.assertEqual(get_language_label("VI"), "Vietnamese")
        self.assertEqual(get_language_label("fr-FR"), "French")
        self.assertEqual(get_language_profile("fr").code, "generic")

    def test_canonicalize_preserves_ascii_punctuation_for_en_and_vi(self):
        self.assertEqual(
            canonicalize_text("(laughter) Hello!!! Really??? [music]", language="en"),
            "Hello! Really?",
        )
        self.assertEqual(
            canonicalize_text("(cười) Xin chào!!! Bạn khoẻ không??? [nhạc]", language="vi"),
            "Xin chào! Bạn khoẻ không?",
        )
        # Japanese still normalizes to CJK fullwidth punctuation
        self.assertEqual(
            canonicalize_text("本当!!! (笑)", language="ja"),
            "本当！",
        )

    def test_count_phonetic_units_per_language(self):
        # English: vowel-cluster syllable estimate (hello=2, world=1 -> 3.0)
        chars_en, units_en, kind_en = count_phonetic_units("Hello world!", language="en")
        self.assertEqual(chars_en, 10)
        self.assertEqual(kind_en, "syllable_est")
        self.assertAlmostEqual(units_en, 3.0, places=2)

        # Vietnamese: whitespace-delimited monosyllabic tokens (4 syllables)
        chars_vi, units_vi, kind_vi = count_phonetic_units("Xin chào các bạn.", language="vi")
        self.assertEqual(kind_vi, "syllable")
        self.assertAlmostEqual(units_vi, 4.0, places=2)
        self.assertGreater(chars_vi, 10)

        # Mandarin: 1.0 unit per Hanzi (not 1.8)
        chars_zh, units_zh, kind_zh = count_phonetic_units("你好世界。", language="zh")
        self.assertEqual(chars_zh, 4)
        self.assertEqual(kind_zh, "hanzi_syllable")
        self.assertAlmostEqual(units_zh, 4.0, places=2)

        # Korean: 1.0 unit per Hangul syllable block
        chars_ko, units_ko, kind_ko = count_phonetic_units("안녕하세요.", language="ko")
        self.assertEqual(chars_ko, 5)
        self.assertEqual(kind_ko, "hangul_syllable")
        self.assertAlmostEqual(units_ko, 5.0, places=2)

    def test_compute_speaking_rates_includes_generic_and_legacy_keys(self):
        rates = compute_speaking_rates("Xin chào các bạn", speech_duration_sec=1.0, language="vi")
        self.assertEqual(rates["language"], "vi")
        self.assertEqual(rates["speech_unit_type"], "syllable")
        self.assertAlmostEqual(rates["estimated_unit_count"], 4.0, places=2)
        self.assertAlmostEqual(rates["effective_unit_rate"], 4.0, places=2)
        # Legacy fields remain populated for Schema v2.0 compatibility
        self.assertAlmostEqual(rates["effective_mora_rate"], 4.0, places=2)
        self.assertGreater(rates["effective_cps"], 10.0)

    def test_boh_is_partitioned_by_language_and_supports_extra_blacklist(self):
        en_boh = get_boh_substrings("en")
        self.assertIn("Thank you for watching", en_boh)
        self.assertNotIn("チャンネル登録", en_boh)
        self.assertIsNotNone(detect_boh_hallucination("Subscribe to my channel!", language="en"))
        self.assertIsNotNone(detect_boh_hallucination("Hãy subscribe cho kênh nhé", language="vi"))
        self.assertIsNotNone(
            detect_boh_hallucination(
                "Custom Outro Phrase",
                language="en",
                extra_blacklist=["custom outro"],
            )
        )

    def test_repetition_anomaly_catches_word_loops_in_latin_scripts(self):
        self.assertTrue(
            detect_repetition_anomaly(
                "thank you thank you thank you thank you thank you",
                language="en",
            )
        )
        self.assertTrue(
            detect_repetition_anomaly(
                "cảm ơn cảm ơn cảm ơn cảm ơn cảm ơn",
                language="vi",
            )
        )
        self.assertFalse(
            detect_repetition_anomaly("no, no, no, that is not true", language="en")
        )


if __name__ == "__main__":
    unittest.main()
