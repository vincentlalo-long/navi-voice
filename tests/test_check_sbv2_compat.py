import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.check_sbv2_compat import check_esd_export, check_processed_dataset, run_checks


def _write_wav(path: Path, duration: float = 3.0, sr: int = 44100, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((int(sr * duration), channels), dtype=np.float32)
    sf.write(str(path), data, sr, subtype="PCM_16")


def _record(filename: str, text: str = "こんにちは。", **overrides):
    rec = {
        "id": 0,
        "filename": filename,
        "duration_sec": 3.0,
        "status": "CLEAN",
        "asr_diagnostics": {"canonical_text": text, "language": "ja"},
        "vocal_expression": {"delivery_mode": "normal"},
        "speaker": "Speaker",
        "qc": {"tier": "GOLD", "usable_for_training": True, "usable_for_reference": True},
    }
    rec.update(overrides)
    return rec


def _issue_codes(section):
    return {issue["code"] for issue in section["issues"]}


class TestCheckSbv2Compat(unittest.TestCase):
    def test_processed_dataset_ok_and_existing_list_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "energy" / "speaker"
            _write_wav(dataset_dir / "slices" / "k_00000.wav")
            _write_wav(dataset_dir / "slices" / "k_00001.wav", duration=4.0)
            records = [_record("k_00000.wav"), _record("k_00001.wav", id=1, text="元気ですか？")]
            (dataset_dir / "metadata.json").write_text(
                json.dumps(records, ensure_ascii=False), encoding="utf-8"
            )
            (dataset_dir / "dataset.list").write_text(
                f"{dataset_dir / 'slices' / 'k_00000.wav'}|Speaker|JA|こんにちは。\n",
                encoding="utf-8",
            )

            section = check_processed_dataset(dataset_dir)
            codes = _issue_codes(section)
            self.assertEqual(section["error_count"], 0)
            self.assertEqual(section["summary"]["usable_records"], 2)
            self.assertEqual(section["summary"]["sample_rates"], {"44100": 2})
            self.assertEqual(section["summary"]["channels"], {"1": 2})
            self.assertEqual(section["summary"]["languages"], {"ja": 2})
            self.assertAlmostEqual(section["summary"]["usable_duration_sec"], 7.0, places=2)
            self.assertIn("LIST_ABSOLUTE_PATHS", codes)
            self.assertIn("LIST_LANGUAGE_CODES", codes)
            self.assertIn("TOO_FEW_UTTERANCES", codes)
            self.assertIn("TOO_SHORT_TOTAL_DURATION", codes)
            # Existing warnings are not hard errors.
            self.assertNotIn("EMPTY_TEXT", codes)

    def test_processed_dataset_reports_hard_errors_and_wave_format_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "dataset"
            _write_wav(dataset_dir / "slices" / "bad_sr.wav", sr=22050)
            _write_wav(dataset_dir / "slices" / "stereo long name.wav", duration=14.0, channels=2)
            records = [
                _record("bad_sr.wav"),
                _record("stereo long name.wav", id=1),
                _record("missing.wav", id=2, text=""),
                _record(
                    "bad_sr.wav",
                    id=3,
                    text="Xin chào|bạn",
                    asr_diagnostics={"canonical_text": "Xin chào|bạn", "language": "vi"},
                ),
                {
                    "id": 4,
                    "filename": "bad_sr.wav",
                    "asr_diagnostics": {"canonical_text": "skipped", "language": "ja"},
                    "qc": {"tier": "REJECT", "usable_for_training": False},
                },
            ]
            (dataset_dir / "metadata.json").write_text(
                json.dumps(records, ensure_ascii=False), encoding="utf-8"
            )

            section = check_processed_dataset(dataset_dir)
            codes = _issue_codes(section)
            self.assertEqual(section["error_count"], 2)
            self.assertEqual(section["summary"]["usable_records"], 4)
            self.assertEqual(section["summary"]["reject_records"], 1)
            self.assertEqual(section["summary"]["languages"], {"ja": 3, "vi": 1})
            self.assertIn("WAV_MISSING", codes)
            self.assertIn("EMPTY_TEXT", codes)
            self.assertIn("SAMPLE_RATE_NOT_44100", codes)
            self.assertIn("NON_MONO", codes)
            self.assertIn("DURATION_OUTSIDE_RECOMMENDED", codes)
            self.assertIn("FILENAME_WHITESPACE", codes)
            self.assertIn("TEXT_NEEDS_SANITIZE", codes)
            self.assertIn("UNSUPPORTED_LANGUAGE", codes)

    def test_processed_dataset_delivery_styles_need_two_eligible_styles(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "dataset"
            _write_wav(dataset_dir / "slices" / "k_00000.wav")
            records = [
                _record("k_00000.wav", id=0),
                _record(
                    "k_00000.wav",
                    id=1,
                    vocal_expression={"delivery_mode": "loud_strained"},
                ),
            ]
            (dataset_dir / "metadata.json").write_text(
                json.dumps(records, ensure_ascii=False), encoding="utf-8"
            )

            fallback = check_processed_dataset(dataset_dir, styles="delivery", min_style_count=30)
            self.assertIn("STYLE_FALLBACK_NEUTRAL", _issue_codes(fallback))

            ready = check_processed_dataset(dataset_dir, styles="delivery", min_style_count=1)
            ready_codes = _issue_codes(ready)
            self.assertIn("STYLES_READY", ready_codes)
            self.assertNotIn("STYLE_FALLBACK_NEUTRAL", ready_codes)

    def test_esd_export_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = Path(tmp) / "Data" / "speaker"
            _write_wav(export_dir / "raw" / "ok.wav")
            (export_dir / "esd.list").write_text(
                "ok.wav|Speaker|JP|こんにちは。\n"
                "/abs/path.wav|Speaker|JP|absolute\n"
                "raw/ok.wav|Speaker|JP|raw prefix\n"
                "ok.wav|Speaker|JA|bad lang\n"
                "ok.wav|Speaker|JP|\n"
                "ok.wav|Speaker|JP|too|many\n"
                "missing.wav|Speaker|EN|missing audio\n",
                encoding="utf-8",
            )

            section = check_esd_export(export_dir)
            self.assertIsNotNone(section)
            codes = _issue_codes(section)
            self.assertEqual(section["summary"]["lines"], 7)
            self.assertEqual(section["summary"]["valid_lines"], 1)
            self.assertIn("ESD_ABSOLUTE_PATH", codes)
            self.assertIn("ESD_PATH_INCLUDES_RAW_PREFIX", codes)
            self.assertIn("ESD_BAD_LANGUAGE", codes)
            self.assertIn("ESD_EMPTY_TEXT", codes)
            self.assertIn("ESD_BAD_COLUMNS", codes)
            self.assertIn("WAV_MISSING", codes)
            self.assertEqual(section["summary"]["style_folders"], [])

    def test_esd_export_valid_with_style_subfolders(self):
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = Path(tmp) / "Data" / "speaker"
            _write_wav(export_dir / "raw" / "normal" / "a.wav")
            _write_wav(export_dir / "raw" / "loud" / "b.wav")
            (export_dir / "esd.list").write_text(
                "normal/a.wav|Speaker|JP|こんにちは。\nloud/b.wav|Speaker|JP|やあ！\n",
                encoding="utf-8",
            )

            section = check_esd_export(export_dir)
            codes = _issue_codes(section)
            self.assertEqual(section["error_count"], 0)
            self.assertEqual(section["summary"]["valid_lines"], 2)
            self.assertEqual(section["summary"]["unreferenced_wavs"], 0)
            self.assertEqual(section["summary"]["style_folders"], ["loud", "normal"])
            self.assertIn("STYLE_FOLDERS_PRESENT", codes)

    def test_esd_export_warns_on_duplicate_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = Path(tmp) / "Data" / "speaker"
            _write_wav(export_dir / "raw" / "a.wav")
            _write_wav(export_dir / "raw" / "b.wav")
            (export_dir / "esd.list").write_text(
                "a.wav|Speaker|JP|こんにちは。\nb.wav|Speaker|JP|こんにちは。\n",
                encoding="utf-8",
            )
            section = check_esd_export(export_dir)
            self.assertEqual(section["error_count"], 0)
            self.assertIn("ESD_DUPLICATE_TEXT", _issue_codes(section))

    def test_run_checks_combines_sections_and_missing_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "dataset"
            _write_wav(dataset_dir / "slices" / "k_00000.wav")
            (dataset_dir / "metadata.json").write_text(
                json.dumps([_record("k_00000.wav")], ensure_ascii=False), encoding="utf-8"
            )
            report = run_checks(dataset_dir)
            self.assertTrue(report["passed"])
            self.assertIsNone(report["esd_export"])
            self.assertEqual(report["error_count"], 0)

            missing = run_checks(Path(tmp) / "does_not_exist")
            self.assertFalse(missing["passed"])
            self.assertEqual(missing["issues"][0]["code"], "DATASET_DIR_MISSING")


if __name__ == "__main__":
    unittest.main()
