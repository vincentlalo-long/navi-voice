import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from scripts.check_sbv2_compat import check_esd_export, check_processed_dataset, main, run_checks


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

    def test_yomi_check_valid_japanese_passes_without_yomi_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "dataset"
            _write_wav(dataset_dir / "slices" / "k_00000.wav")
            _write_wav(dataset_dir / "raw" / "k_00000.wav")
            records = [_record("k_00000.wav", text="こんにちは、世界。")]
            (dataset_dir / "metadata.json").write_text(
                json.dumps(records, ensure_ascii=False), encoding="utf-8"
            )
            (dataset_dir / "esd.list").write_text(
                "k_00000.wav|Speaker|JP|こんにちは、世界。\n",
                encoding="utf-8",
            )

            proc = check_processed_dataset(dataset_dir, check_yomi=True)
            esd = check_esd_export(dataset_dir, check_yomi=True)
            assert esd is not None
            for section in (proc, esd):
                codes = _issue_codes(section)
                self.assertEqual(section["error_count"], 0)
                self.assertNotIn("YOMI_CONVERSION_FAILED", codes)
                self.assertNotIn("YOMI_UNCONVERTED_KANJI", codes)

    def test_yomi_check_mocked_failure_empty_and_unconverted_kanji_warnings(self):
        def fake_g2p(text: str, kana: bool = False) -> str:
            if "エラー" in text:
                raise RuntimeError("boom")
            if "空出力" in text:
                return "   "
            if "難読漢字" in text:
                return "ナンドク漢字"
            if text == "……！？":
                return ""
            return "コンニチワ"

        fake_mod = types.SimpleNamespace(g2p=fake_g2p)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            sys.modules, {"pyopenjtalk": fake_mod}
        ):
            dataset_dir = Path(tmp) / "dataset"
            _write_wav(dataset_dir / "slices" / "a.wav")
            records = [
                _record("a.wav", id=0, text="こんにちは。"),
                _record("a.wav", id=1, text="エラーになる文"),
                _record("a.wav", id=2, text="空出力になる文"),
                _record("a.wav", id=3, text="難読漢字テスト"),
                _record("a.wav", id=4, text="……！？"),
                _record(
                    "a.wav",
                    id=5,
                    text="English only",
                    asr_diagnostics={"canonical_text": "English only", "language": "en"},
                ),
            ]
            (dataset_dir / "metadata.json").write_text(
                json.dumps(records, ensure_ascii=False), encoding="utf-8"
            )

            section = check_processed_dataset(dataset_dir, check_yomi=True)
            by_code = {issue["code"]: issue for issue in section["issues"]}
            self.assertEqual(section["error_count"], 0)
            self.assertIn("YOMI_CONVERSION_FAILED", by_code)
            self.assertEqual(by_code["YOMI_CONVERSION_FAILED"]["level"], "warning")
            self.assertEqual(by_code["YOMI_CONVERSION_FAILED"]["count"], 2)
            self.assertIn("YOMI_UNCONVERTED_KANJI", by_code)
            self.assertEqual(by_code["YOMI_UNCONVERTED_KANJI"]["level"], "warning")
            self.assertEqual(by_code["YOMI_UNCONVERTED_KANJI"]["count"], 1)

    def test_yomi_check_missing_pyopenjtalk_degrades_gracefully_with_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            sys.modules, {"pyopenjtalk": None}
        ):
            dataset_dir = Path(tmp) / "dataset"
            _write_wav(dataset_dir / "slices" / "k_00000.wav")
            (dataset_dir / "metadata.json").write_text(
                json.dumps([_record("k_00000.wav")], ensure_ascii=False), encoding="utf-8"
            )

            report = run_checks(dataset_dir, check_yomi=True)
            self.assertTrue(report["passed"])
            self.assertEqual(report["error_count"], 0)
            by_code = {issue["code"]: issue for issue in report["processed"]["issues"]}
            self.assertIn("YOMI_CHECK_SKIPPED", by_code)
            self.assertEqual(by_code["YOMI_CHECK_SKIPPED"]["level"], "info")
            self.assertEqual(by_code["YOMI_CHECK_SKIPPED"]["count"], 1)

            with mock.patch.object(
                sys, "argv", ["check_sbv2_compat.py", "--dataset-dir", str(dataset_dir), "--check-yomi"]
            ), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    main()
            self.assertEqual(ctx.exception.code, 0)

    def test_yomi_check_cjk_extension_a_and_b_on_esd_export(self):
        def fake_g2p(text: str, kana: bool = False) -> str:
            if "𠮟" in text:
                return "テスト𠮟ル"
            if "㐀" in text:
                return "テスト㐀"
            return "コンニチワ"

        fake_mod = types.SimpleNamespace(g2p=fake_g2p)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            sys.modules, {"pyopenjtalk": fake_mod}
        ):
            export_dir = Path(tmp) / "export_ext"
            _write_wav(export_dir / "raw" / "a.wav")
            _write_wav(export_dir / "raw" / "b.wav")
            _write_wav(export_dir / "raw" / "c.wav")
            (export_dir / "esd.list").write_text(
                "a.wav|Speaker|JP|𠮟るテスト\n"
                "b.wav|Speaker|JP|㐀テスト\n"
                "c.wav|Speaker|JP|こんにちは。\n",
                encoding="utf-8",
            )

            section = check_esd_export(export_dir, check_yomi=True)
            assert section is not None
            by_code = {issue["code"]: issue for issue in section["issues"]}
            self.assertEqual(section["error_count"], 0)
            self.assertIn("YOMI_UNCONVERTED_KANJI", by_code)
            self.assertEqual(by_code["YOMI_UNCONVERTED_KANJI"]["level"], "warning")
            self.assertEqual(by_code["YOMI_UNCONVERTED_KANJI"]["count"], 2)

    def test_run_checks_pure_esd_export_dir_passes_with_processed_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = Path(tmp) / "sbv2_export_only"
            _write_wav(export_dir / "raw" / "a.wav")
            _write_wav(export_dir / "raw" / "b.wav")
            (export_dir / "esd.list").write_text(
                "a.wav|Speaker|JP|こんにちは。\nb.wav|Speaker|JP|元気ですか？\n",
                encoding="utf-8",
            )

            report = run_checks(export_dir)
            self.assertTrue(report["passed"])
            self.assertIsNone(report["processed"])
            self.assertIsNotNone(report["esd_export"])
            self.assertEqual(report["error_count"], 0)


if __name__ == "__main__":
    unittest.main()
