import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from notebook.export_sbv2_dataset import export_sbv2


def _write_wav(path: Path, duration: float = 3.0, sr: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(sr * duration), dtype=np.float32), sr, subtype="PCM_16")


class TestExportSbv2Dataset(unittest.TestCase):
    def test_prefers_asr_diagnostics_dedups_and_writes_kaggle_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "processed" / "energy" / "demo"
            out_dir = Path(tmp) / "exports" / "sbv2_demo"
            for i in range(3):
                _write_wav(dataset_dir / "slices" / f"demo_{i:05d}.wav")

            records = [
                {
                    "filename": "demo_00000.wav",
                    "duration_sec": 3.0,
                    "speaker": "Demo",
                    "text": "fallback old text",
                    "asr_diagnostics": {"canonical_text": "こんにちは。", "language": "ja"},
                    "qc": {"tier": "GOLD", "usable_for_training": True},
                },
                {
                    "filename": "demo_00001.wav",
                    "duration_sec": 3.0,
                    "speaker": "Demo",
                    "text": "こんにちは。",
                    "asr_diagnostics": {"canonical_text": "こんにちは。", "language": "ja"},
                    "qc": {"tier": "GOLD", "usable_for_training": True},
                },
                {
                    "filename": "demo_00002.wav",
                    "duration_sec": 3.0,
                    "asr_diagnostics": {"canonical_text": "お元気ですか？", "language": "ja"},
                    "qc": {"tier": "SILVER", "usable_for_training": True},
                },
            ]
            (dataset_dir / "metadata.json").write_text(
                json.dumps(records, ensure_ascii=False), encoding="utf-8"
            )

            summary = export_sbv2(
                dataset_dir,
                out_dir,
                tier="all",
                default_speaker="DemoFallback",
                dedup=True,
                kaggle_dataset_id="user/demo-sbv2",
            )
            self.assertEqual(summary["exported_count"], 2)
            self.assertEqual(summary["skipped"]["duplicate_text"], 1)

            esd_lines = (out_dir / "esd.list").read_text(encoding="utf-8").splitlines()
            self.assertEqual(esd_lines[0], "demo_00000.wav|Demo|JP|こんにちは。")
            self.assertEqual(esd_lines[1], "demo_00002.wav|DemoFallback|JP|お元気ですか？")

            meta = json.loads((out_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["id"], "user/demo-sbv2")
            self.assertEqual(meta["title"], "Demo Sbv2")

    def test_no_dedup_keeps_duplicate_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "processed" / "energy" / "demo"
            out_dir = Path(tmp) / "exports" / "sbv2_demo"
            _write_wav(dataset_dir / "slices" / "a.wav")
            _write_wav(dataset_dir / "slices" / "b.wav")
            records = [
                {
                    "filename": "a.wav",
                    "duration_sec": 3.0,
                    "asr_diagnostics": {"canonical_text": "同じ台詞", "language": "ja"},
                    "qc": {"tier": "GOLD", "usable_for_training": True},
                },
                {
                    "filename": "b.wav",
                    "duration_sec": 3.0,
                    "asr_diagnostics": {"canonical_text": "同じ台詞", "language": "ja"},
                    "qc": {"tier": "GOLD", "usable_for_training": True},
                },
            ]
            (dataset_dir / "metadata.json").write_text(
                json.dumps(records, ensure_ascii=False), encoding="utf-8"
            )
            summary = export_sbv2(dataset_dir, out_dir, tier="gold", dedup=False)
            self.assertEqual(summary["exported_count"], 2)


if __name__ == "__main__":
    unittest.main()
