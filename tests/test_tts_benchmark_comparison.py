import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from modules.evaluation.tts.listening import summarize_ratings
from modules.evaluation.tts.paired import compare_models
from modules.evaluation.tts.report import generate_blind_ab_html
from modules.evaluation.tts.suite import build_eval_suite_from_processed


class BenchmarkComparisonTests(unittest.TestCase):
    def test_suite_does_not_fallback_to_training_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slices = root / "slices"
            slices.mkdir()
            sf.write(slices / "train.wav", np.zeros(16000), 16000)
            record = {"filename": "train.wav", "text": "今日は帰ろう。", "language": "ja"}
            (root / "metadata.json").write_text(json.dumps([record]))
            summary = build_eval_suite_from_processed(root, root / "suite", n_in_domain=30)
            self.assertEqual(summary["in_domain_count"], 0)

    def test_heldout_excludes_training_audio_even_with_different_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in ("train/raw", "test/slices"):
                (root / directory).mkdir(parents=True)
            train_wav = root / "train/raw/a.wav"
            sf.write(train_wav, np.zeros(16000), 16000)
            (root / "test/slices/b.wav").write_bytes(train_wav.read_bytes())
            rows = [dict(filename="b.wav", text="別の文", qc={"tier": "GOLD"})]
            (root / "test/metadata.json").write_text(json.dumps(rows))
            train_list = root / "train/esd.list"
            train_list.write_text("a.wav|speaker|JP|最初の文\n")
            (root / "train/metadata.json").write_text(
                json.dumps([dict(filename="a.wav", absolute_path=str(train_wav), text="最初の文")])
            )
            with self.assertRaisesRegex(ValueError, "Only 0 held-out clips"):
                build_eval_suite_from_processed(
                    root / "train", root / "suite", heldout_dir=root / "test",
                    train_lists=(train_list,), n_in_domain=1,
                )

    def test_paired_metrics_and_missing_coverage(self):
        def item(uid, edits=None):
            return dict(utt_id=uid, bucket="ja", wav_found=edits is not None,
                        cer_edits=edits, cer_ref_len=5 if edits is not None else None)

        comparison = compare_models([
            {"model": "A", "utterances": [item("1", 3), item("2", 3), item("3", 3)]},
            {"model": "B", "utterances": [item("3"), item("2", 2), item("1", 2)]},
        ])[0]["groups"]["overall"]
        self.assertEqual(comparison["both_generated"], 2)
        self.assertEqual(comparison["metrics"]["cer_surface_micro"]["n_pairs"], 2)
        self.assertAlmostEqual(comparison["metrics"]["cer_surface_micro"]["delta_b_minus_a"], -.2)
        self.assertAlmostEqual(comparison["metrics"]["missing_rate"]["delta_b_minus_a"], 1 / 3)

    def test_ab_hides_original_paths_and_decodes_character_vote(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def source(name):
                wav = root / f"{name}.wav"
                sf.write(wav, np.ones(1600) * 0.05, 16000)
                return dict(model=name, utterances=[
                    dict(utt_id="test", bucket="ja", wav_found=True, wav_path=str(wav)),
                ])

            html, key = generate_blind_ab_html(
                {"ground_truth": source("original"), "models": [source("model_a"), source("model_b")]}, root
            )
            self.assertNotIn("model_a.wav", html.read_text())
            self.assertIn("Original voice", html.read_text())
            item = json.loads(key.read_text())[0]
            self.assertEqual({item["model_a"], item["model_b"]}, {"model_a", "model_b"})
            votes = root / "votes.json"
            votes.write_text(json.dumps([dict(pair_id=1, utt_id="test", character="A", naturalness="tie")]))
            result = summarize_ratings(key, [votes])["votes"]["model_a vs model_b"]
            self.assertEqual(result["character"][item["model_a"]], 1)
            self.assertEqual(result["naturalness"]["tie"], 1)
