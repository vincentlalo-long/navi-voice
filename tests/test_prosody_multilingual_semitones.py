import unittest
import numpy as np

from modules.tagging.prosody import assign_speaker_prosody_bins, extract_prosody_features


def _make_vibrato_tone(sr: int, duration_sec: float, f0_low: float, f0_high: float) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    inst_f0 = np.linspace(f0_low, f0_high, t.size)
    phase = 2.0 * np.pi * np.cumsum(inst_f0) / sr
    return (0.4 * np.sin(phase)).astype(np.float32)


class TestProsodySemitonesAndBins(unittest.TestCase):
    def test_semitone_iqr_is_octave_invariant_across_bass_and_soprano(self):
        sr = 16000
        # Both sweep exactly 1 octave (ratio 2.0 -> 12 semitones total; IQR ~ 6 semitones)
        bass = _make_vibrato_tone(sr, 1.0, 100.0, 200.0)
        soprano = _make_vibrato_tone(sr, 1.0, 220.0, 440.0)

        p_bass = extract_prosody_features(bass, sr, f0_min_hz=75.0, f0_max_hz=550.0)
        p_soprano = extract_prosody_features(soprano, sr, f0_min_hz=75.0, f0_max_hz=550.0)

        self.assertIn("f0_iqr_st", p_bass)
        self.assertIn("f0_slope_st_per_sec", p_bass)
        # Linear Hz differs by >2x, while semitone IQR stays close (~6 st)
        self.assertGreater(p_soprano["f0_iqr_hz"], 1.8 * p_bass["f0_iqr_hz"])
        self.assertAlmostEqual(p_bass["f0_iqr_st"], p_soprano["f0_iqr_st"], delta=1.0)
        self.assertGreater(p_bass["f0_slope_st_per_sec"], 0.0)

    def test_assign_speaker_prosody_bins_honors_custom_voiced_threshold_and_5_bins(self):
        records = [
            {
                "speaker": "spk",
                "raw_rms_db": -30.0 + i * 2.0,
                "asr_diagnostics": {"effective_unit_rate": 3.0 + i * 0.5},
                "prosody": {"f0_median_hz": 120.0 + i * 10.0, "voiced_fraction": 0.25 if i == 0 else 0.8},
                "qc": {"tier": "GOLD"},
            }
            for i in range(10)
        ]
        quantiles = assign_speaker_prosody_bins(
            records,
            min_voiced_fraction=0.30,
            bin_edges=(10.0, 30.0, 70.0, 90.0),
            bin_labels=("very_low", "low", "normal", "high", "very_high"),
        )
        # Record 0 has voiced_fraction=0.25 < 0.30 -> unvoiced
        self.assertEqual(records[0]["prosody"]["bins"]["pitch"], "unvoiced")
        self.assertEqual(records[1]["prosody"]["bins"]["pitch"], "very_low")
        self.assertEqual(records[-1]["prosody"]["bins"]["pitch"], "very_high")
        self.assertIn("edges", quantiles["spk"])

    def test_assign_speaker_prosody_bins_validates_bin_labels_and_edges(self):
        with self.assertRaises(ValueError):
            assign_speaker_prosody_bins(
                [],
                bin_edges=(20.0, 80.0),
                bin_labels=("low", "high"),
            )
        with self.assertRaises(ValueError):
            assign_speaker_prosody_bins(
                [],
                bin_edges=(10.0, 30.0, 70.0, 90.0),
                bin_labels=None,
            )

    def test_speed_prefers_effective_unit_rate_and_default_edges_omit_metadata(self):
        records = [
            {
                "speaker": "spk",
                "raw_rms_db": -20.0,
                "asr_diagnostics": {"effective_unit_rate": 2.0, "effective_mora_rate": 99.0},
                "prosody": {"f0_median_hz": 180.0, "voiced_fraction": 0.9},
                "qc": {"tier": "GOLD"},
            },
            {
                "speaker": "spk",
                "raw_rms_db": -20.0,
                "asr_diagnostics": {"effective_unit_rate": 5.0, "effective_mora_rate": 1.0},
                "prosody": {"f0_median_hz": 180.0, "voiced_fraction": 0.9},
                "qc": {"tier": "GOLD"},
            },
            {
                "speaker": "spk",
                "raw_rms_db": -20.0,
                "asr_diagnostics": {"effective_unit_rate": 8.0, "effective_mora_rate": 1.0},
                "prosody": {"f0_median_hz": 180.0, "voiced_fraction": 0.9},
                "qc": {"tier": "GOLD"},
            },
        ]
        quantiles = assign_speaker_prosody_bins(records)
        self.assertNotIn("edges", quantiles["spk"])
        self.assertEqual(records[0]["prosody"]["bins"]["speed"], "low")
        self.assertEqual(records[1]["prosody"]["bins"]["speed"], "normal")
        self.assertEqual(records[2]["prosody"]["bins"]["speed"], "high")
        # Constant F0 and energy should fall in middle ("normal") bin even in 5-bin mode
        assign_speaker_prosody_bins(
            records,
            bin_edges=(10.0, 30.0, 70.0, 90.0),
            bin_labels=("very_low", "low", "normal", "high", "very_high"),
        )
        self.assertEqual(records[0]["prosody"]["bins"]["pitch"], "normal")
        self.assertEqual(records[0]["prosody"]["bins"]["energy"], "normal")

    def test_assign_speaker_prosody_bins_supports_odd_length_bin_edges(self):
        records = [
            {
                "speaker": "spk",
                "raw_rms_db": -28.0 + i * 2.0,
                "asr_diagnostics": {"effective_unit_rate": 3.0 + i * 1.0},
                "prosody": {"f0_median_hz": 100.0 + i * 20.0, "voiced_fraction": 0.9},
                "qc": {"tier": "GOLD"},
            }
            for i in range(4)
        ]

        # 1 edge -> 2 bins (median split)
        assign_speaker_prosody_bins(
            records,
            bin_edges=(50.0,),
            bin_labels=("low", "high"),
        )
        self.assertEqual(
            [r["prosody"]["bins"]["pitch"] for r in records],
            ["low", "low", "high", "high"],
        )

        # 3 edges -> 4 quartile bins: p25=115, p50=130, p75=145 for [100, 120, 140, 160]
        assign_speaker_prosody_bins(
            records,
            bin_edges=(25.0, 50.0, 75.0),
            bin_labels=("q1", "q2", "q3", "q4"),
        )
        self.assertEqual(
            [r["prosody"]["bins"]["pitch"] for r in records],
            ["q1", "q2", "q3", "q4"],
        )
        self.assertEqual(
            [r["prosody"]["bins"]["speed"] for r in records],
            ["q1", "q2", "q3", "q4"],
        )


if __name__ == "__main__":
    unittest.main()
