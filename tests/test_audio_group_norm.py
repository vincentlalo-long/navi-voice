import unittest
from unittest.mock import patch
import numpy as np

from modules.audio import (
    apply_group_gain_with_ceiling,
    compute_group_ebur128_gain,
    measure_group_loudness_ebur128,
)


def _rms_db(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2)))
    return float(20.0 * np.log10(max(rms, 1e-12)))


class TestAudioGroupNorm(unittest.TestCase):
    def setUp(self):
        self.sr = 24000

    def _make_tone(self, duration_sec: float, rms_db: float, freq: float = 440.0) -> np.ndarray:
        n = int(round(duration_sec * self.sr))
        t = np.arange(n, dtype=np.float64) / self.sr
        sig = np.sin(2.0 * np.pi * freq * t)
        sig /= np.sqrt(np.mean(sig**2))
        return (sig * (10.0 ** (rms_db / 20.0))).astype(np.float32)

    def test_preserves_relative_dynamic_range_within_source(self):
        whisper = self._make_tone(1.2, rms_db=-30.0, freq=330.0)
        normal = self._make_tone(1.2, rms_db=-12.0, freq=440.0)

        gain_db, measured_lufs = compute_group_ebur128_gain(
            [whisper, normal], self.sr, target_lufs=-23.0, max_gain_db=18.0
        )
        self.assertIsNotNone(measured_lufs)

        whisper_out, whisper_trim = apply_group_gain_with_ceiling(
            whisper, gain_db, peak_ceiling_db=-1.0
        )
        normal_out, normal_trim = apply_group_gain_with_ceiling(
            normal, gain_db, peak_ceiling_db=-1.0
        )

        self.assertEqual(whisper_trim, 0.0)
        self.assertEqual(normal_trim, 0.0)

        diff_before = _rms_db(normal) - _rms_db(whisper)
        diff_after = _rms_db(normal_out) - _rms_db(whisper_out)
        self.assertAlmostEqual(diff_before, 18.0, delta=0.2)
        self.assertAlmostEqual(diff_after, 18.0, delta=0.2)

    def test_peak_ceiling_trims_only_spike_slice(self):
        normal_a = self._make_tone(1.5, rms_db=-28.0, freq=400.0)
        normal_b = self._make_tone(1.5, rms_db=-28.0, freq=500.0)
        # Short loud transient spike inside an otherwise moderate slice
        spike_slice = self._make_tone(1.5, rms_db=-28.0, freq=450.0)
        spike_slice[5000:5020] = 0.75

        gain_db, measured_lufs = compute_group_ebur128_gain(
            [normal_a, normal_b, spike_slice], self.sr, target_lufs=-18.0, max_gain_db=18.0
        )
        self.assertIsNotNone(measured_lufs)
        self.assertGreater(gain_db, 5.0)

        out_a, trim_a = apply_group_gain_with_ceiling(normal_a, gain_db, peak_ceiling_db=-1.0)
        out_b, trim_b = apply_group_gain_with_ceiling(normal_b, gain_db, peak_ceiling_db=-1.0)
        out_spike, trim_spike = apply_group_gain_with_ceiling(
            spike_slice, gain_db, peak_ceiling_db=-1.0
        )

        self.assertEqual(trim_a, 0.0)
        self.assertEqual(trim_b, 0.0)
        self.assertLess(trim_spike, 0.0)

        expected_ceiling = 10.0 ** (-1.0 / 20.0)
        self.assertAlmostEqual(float(np.max(np.abs(out_spike))), expected_ceiling, places=4)
        # Non-spike slices received the full unaltered group gain
        self.assertAlmostEqual(_rms_db(out_a) - _rms_db(normal_a), gain_db, delta=0.1)
        self.assertAlmostEqual(_rms_db(out_b) - _rms_db(normal_b), gain_db, delta=0.1)

    def test_aligns_two_sources_with_10db_offset_to_same_target_lufs(self):
        src_a = [
            self._make_tone(1.0, rms_db=-26.0, freq=350.0),
            self._make_tone(1.0, rms_db=-22.0, freq=520.0),
        ]
        # Source B is 10 dB louder than Source A
        src_b = [chunk * (10.0 ** (10.0 / 20.0)) for chunk in src_a]

        target_lufs = -23.0
        gain_a, lufs_a = compute_group_ebur128_gain(src_a, self.sr, target_lufs=target_lufs)
        gain_b, lufs_b = compute_group_ebur128_gain(src_b, self.sr, target_lufs=target_lufs)

        self.assertIsNotNone(lufs_a)
        self.assertIsNotNone(lufs_b)
        self.assertAlmostEqual(lufs_b - lufs_a, 10.0, delta=0.2)
        self.assertAlmostEqual(gain_a - gain_b, 10.0, delta=0.2)

        norm_a = [apply_group_gain_with_ceiling(c, gain_a)[0] for c in src_a]
        norm_b = [apply_group_gain_with_ceiling(c, gain_b)[0] for c in src_b]

        aligned_lufs_a = measure_group_loudness_ebur128(norm_a, self.sr)
        aligned_lufs_b = measure_group_loudness_ebur128(norm_b, self.sr)

        self.assertAlmostEqual(aligned_lufs_a, target_lufs, delta=0.2)
        self.assertAlmostEqual(aligned_lufs_b, target_lufs, delta=0.2)
        self.assertAlmostEqual(aligned_lufs_a, aligned_lufs_b, delta=0.1)

    def test_clamps_group_gain_to_max_gain_db(self):
        very_quiet = [self._make_tone(1.0, rms_db=-55.0)]
        gain_boost, lufs_quiet = compute_group_ebur128_gain(
            very_quiet, self.sr, target_lufs=-23.0, max_gain_db=18.0
        )
        self.assertIsNotNone(lufs_quiet)
        self.assertEqual(gain_boost, 18.0)

        very_loud = [self._make_tone(1.0, rms_db=-3.0)]
        gain_cut, lufs_loud = compute_group_ebur128_gain(
            very_loud, self.sr, target_lufs=-23.0, max_gain_db=12.0
        )
        self.assertIsNotNone(lufs_loud)
        self.assertEqual(gain_cut, -12.0)

    def test_graceful_fallback_on_empty_silent_short_and_missing_pyloudnorm(self):
        # Empty chunks
        self.assertIsNone(measure_group_loudness_ebur128([], self.sr))
        self.assertEqual(compute_group_ebur128_gain([], self.sr), (0.0, None))

        # Silent chunks
        silent = [np.zeros(self.sr, dtype=np.float32)]
        self.assertIsNone(measure_group_loudness_ebur128(silent, self.sr))
        self.assertEqual(compute_group_ebur128_gain(silent, self.sr), (0.0, None))

        # Total duration < 400ms
        short = [self._make_tone(0.15, rms_db=-18.0), self._make_tone(0.15, rms_db=-18.0)]
        self.assertIsNone(measure_group_loudness_ebur128(short, self.sr))
        self.assertEqual(compute_group_ebur128_gain(short, self.sr), (0.0, None))

        # Non-finite chunks only
        bad = [np.full(self.sr, np.nan, dtype=np.float32)]
        self.assertIsNone(measure_group_loudness_ebur128(bad, self.sr))
        self.assertEqual(compute_group_ebur128_gain(bad, self.sr), (0.0, None))

        # Missing pyloudnorm fallback (prints warning and returns None / (0.0, None))
        import contextlib
        import io

        valid = [self._make_tone(1.0, rms_db=-20.0)]
        buf = io.StringIO()
        with patch("modules.audio.utils._get_loudness_meter", side_effect=ImportError("no pyloudnorm")), contextlib.redirect_stdout(buf):
            self.assertIsNone(measure_group_loudness_ebur128(valid, self.sr))
            self.assertEqual(compute_group_ebur128_gain(valid, self.sr), (0.0, None))
        self.assertIn(
            "[!] Warning: 'pyloudnorm' is not installed. Cannot measure group loudness; falling back to 0 dB gain.",
            buf.getvalue(),
        )

        # Empty slice to apply_group_gain_with_ceiling
        empty = np.array([], dtype=np.float32)
        out_empty, trim_empty = apply_group_gain_with_ceiling(empty, 6.0)
        self.assertEqual(len(out_empty), 0)
        self.assertEqual(trim_empty, 0.0)


if __name__ == "__main__":
    unittest.main()
