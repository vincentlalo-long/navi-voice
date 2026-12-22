import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from modules.enrichment.schema import compute_file_sha256
from notebook.export_sbv2_dataset import export_sbv2
from scripts import voice_dataset_miner as miner


class DatasetIntegrityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "processed" / "energy"
        self.out = self.root / "export"
        self.wav = self.source / "slices" / "audio_00000.wav"
        self.wav.parent.mkdir(parents=True)
        self.wave = 0.2 * np.sin(2 * np.pi * 220 * np.arange(44100 * 4) / 44100)
        sf.write(self.wav, self.wave, 44100)
        self.sha = compute_file_sha256(self.wav)
        self.record = {
            "filename": self.wav.name, "duration_sec": 4,
            "provenance": {"audio_sha256": self.sha, "asr_model": "base"},
            "asr_diagnostics": {"raw_text": "ね～", "canonical_text": "ね~", "effective_cps": 999},
            "qc": {"tier": "GOLD", "usable_for_training": True},
        }
        self.manifest = self.source / "manifest.jsonl"
        self.manifest.write_text(json.dumps(self.record))
        self.cfg = self.root / "cfg.json"
        self.cfg.write_text(json.dumps({"paths": {"output_dir": str(self.source.parent),
                                                  "raw_dir": str(self.root)}}))

    def run_miner(self, *flags):
        argv = ["miner", "--config", str(self.cfg), "--device", "cpu", *flags]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            miner.main()

    def test_overlapping_export_rejected_even_with_overwrite(self):
        for dest in (self.source, self.source.parent, self.source / "slices"):
            with self.assertRaises(ValueError):
                export_sbv2(self.source, dest, overwrite=True)
        self.assertEqual(compute_file_sha256(self.wav), self.sha)

    def test_failed_export_preserves_previous_files_and_zip(self):
        export_sbv2(self.source, self.out, make_zip=True)
        with self.assertRaises(FileExistsError):
            export_sbv2(self.source, self.out)
        sf.write(self.wav, -self.wave, 44100)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            export_sbv2(self.source, self.out, overwrite=True, make_zip=True)
        exported = self.out / "raw" / self.wav.name
        self.assertEqual(compute_file_sha256(exported), self.sha)
        with ZipFile(self.out.with_suffix(".zip")) as archive:
            self.assertEqual(archive.read("raw/" + self.wav.name), exported.read_bytes())

    def test_zip_publish_failure_rolls_back_directory(self):
        export_sbv2(self.source, self.out, make_zip=True)
        old_list = (self.out / "esd.list").read_bytes()
        self.record["asr_diagnostics"]["canonical_text"] = "new text"
        self.manifest.write_text(json.dumps(self.record))
        with mock.patch.object(Path, "replace", side_effect=OSError("zip publish failed")):
            with self.assertRaisesRegex(OSError, "zip publish failed"):
                export_sbv2(self.source, self.out, overwrite=True, make_zip=True)
        self.assertEqual((self.out / "esd.list").read_bytes(), old_list)
        export_sbv2(self.source, self.out, overwrite=True, make_zip=True)
        self.assertIn("new text", (self.out / "esd.list").read_text())

    def test_hardlinked_export_survives_slice_replacement(self):
        export_sbv2(self.source, self.out, hardlink=True)
        exported = self.out / "raw" / self.wav.name
        self.assertTrue(exported.samefile(self.wav))
        miner._atomic_write_wav(self.wav, -self.wave, 44100)
        self.assertNotEqual(compute_file_sha256(self.wav), self.sha)
        self.assertEqual(compute_file_sha256(exported), self.sha)

    def test_preview_preserves_full_run(self):
        sf.write(self.root / "raw.wav", self.wave, 44100)
        self.run_miner("--sample-seconds", "3", "--skip-transcribe")
        preview = self.source.parent / ".preview" / "energy"
        self.assertEqual(len(json.loads((preview / "metadata.json").read_text())), 1)
        self.assertEqual(sf.info(preview / "slices" / self.wav.name).duration, 3.0)
        self.assertEqual(compute_file_sha256(self.wav), self.sha)
        self.assertEqual(json.loads(self.manifest.read_text()), self.record)

    def test_retag_refreshes_cached_normalization(self):
        meta = self.source / "metadata.json"
        meta.write_text(json.dumps([self.record]))
        self.run_miner("--retag-only")
        diag = json.loads(meta.read_text())[0]["asr_diagnostics"]
        self.assertEqual(diag["canonical_text"], "ねー")
        self.assertNotEqual(diag["effective_cps"], 999)

    def test_missing_profile_fails(self):
        with self.assertRaises(FileNotFoundError):
            miner.resolve_config(str(self.cfg), "missing", self.root)
