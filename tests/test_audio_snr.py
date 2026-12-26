import unittest
import numpy as np

from modules.audio import estimate_audio_snr


class TestAudioSnr(unittest.TestCase):
    def setUp(self):
        self.sr = 24000
        self.rng = np.random.default_rng(42)

    def _make_speech_burst(self, duration_sec: float, rms_db: float) -> np.ndarray:
        n = int(round(duration_sec * self.sr))
        t = np.arange(n, dtype=np.float64) / self.sr
        # Harmonic speech-like tone complex
        sig = (
            0.6 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 880.0 * t)
        )
        sig /= np.sqrt(np.mean(sig**2))
        return sig * (10.0 ** (rms_db / 20.0))

    def _make_noise(self, duration_sec: float, rms_db: float) -> np.ndarray:
        n = int(round(duration_sec * self.sr))
        noise = self.rng.standard_normal(n)
        noise /= np.sqrt(np.mean(noise**2))
        return noise * (10.0 ** (rms_db / 20.0))

    def test_clean_speech_with_quiet_floor_has_high_snr_and_no_bgm_flag(self):
        # 0.6s quiet floor (-70 dB) + 1.2s speech (-16 dB) + 0.6s quiet floor (-70 dB)
        noise = self._make_noise(2.4, -70.0)
        speech = self._make_speech_burst(1.2, -16.0)
        clip = noise.copy()
        start = int(0.6 * self.sr)
        clip[start : start + len(speech)] += speech

        result = estimate_audio_snr(clip.astype(np.float32), self.sr)

        self.assertIsNotNone(result["snr_db"])
        self.assertIsNotNone(result["noise_floor_db"])
        self.assertIsNotNone(result["speech_rms_db"])
        self.assertGreater(result["snr_db"], 25.0)
        self.assertLess(result["noise_floor_db"], -60.0)
        self.assertAlmostEqual(result["speech_rms_db"], -16.0, delta=2.0)
        self.assertIs(result["possible_bgm"], False)

    def test_speech_with_loud_bgm_bed_flags_possible_bgm(self):
        # Continuous -22 dB background bed + speech burst at -12 dB
        bgm_bed = self._make_noise(2.4, -22.0)
        speech = self._make_speech_burst(1.2, -12.0)
        clip = bgm_bed.copy()
        start = int(0.6 * self.sr)
        clip[start : start + len(speech)] += speech

        result = estimate_audio_snr(clip.astype(np.float32), self.sr)

        self.assertIsNotNone(result["snr_db"])
        self.assertLess(result["snr_db"], 18.0)
        self.assertGreater(result["noise_floor_db"], -35.0)
        self.assertIs(result["possible_bgm"], True)

    def test_short_clip_and_pure_silence_return_none_metrics(self):
        short_clip = self._make_speech_burst(0.3, -15.0).astype(np.float32)
        short_res = estimate_audio_snr(short_clip, self.sr)
        self.assertEqual(
            short_res,
            {
                "noise_floor_db": None,
                "speech_rms_db": None,
                "snr_db": None,
                "possible_bgm": False,
            },
        )

        silence = np.zeros(int(1.5 * self.sr), dtype=np.float32)
        silence_res = estimate_audio_snr(silence, self.sr)
        self.assertEqual(
            silence_res,
            {
                "noise_floor_db": None,
                "speech_rms_db": None,
                "snr_db": None,
                "possible_bgm": False,
            },
        )

    def test_empty_and_non_finite_audio_return_none_metrics(self):
        empty_res = estimate_audio_snr(np.array([], dtype=np.float32), self.sr)
        self.assertIsNone(empty_res["snr_db"])
        self.assertIs(empty_res["possible_bgm"], False)

        nan_clip = self._make_speech_burst(1.0, -18.0)
        nan_clip[100] = np.nan
        nan_res = estimate_audio_snr(nan_clip, self.sr)
        self.assertIsNone(nan_res["snr_db"])
        self.assertIs(nan_res["possible_bgm"], False)

        inf_clip = self._make_speech_burst(1.0, -18.0)
        inf_clip[200] = np.inf
        inf_res = estimate_audio_snr(inf_clip, self.sr)
        self.assertIsNone(inf_res["snr_db"])
        self.assertIs(inf_res["possible_bgm"], False)

    def test_low_level_only_noise_falls_back_to_none_and_constant_loud_flags_bgm(self):
        # Above 1e-6 peak (-65 dB) but p75 <= -55 dB -> should return None metrics
        very_quiet_noise = self._make_noise(1.0, -65.0).astype(np.float32)
        quiet_res = estimate_audio_snr(very_quiet_noise, self.sr)
        self.assertIsNone(quiet_res["snr_db"])
        self.assertIs(quiet_res["possible_bgm"], False)

        # Constant -22 dB tone (no frames > noise_floor + 6 dB, falls back to p75 > -55 dB)
        constant_loud = self._make_speech_burst(1.0, -22.0).astype(np.float32)
        loud_res = estimate_audio_snr(constant_loud, self.sr)
        self.assertIsNotNone(loud_res["snr_db"])
        self.assertLess(loud_res["snr_db"], 1.0)
        self.assertIs(loud_res["possible_bgm"], True)


if __name__ == "__main__":
    unittest.main()
