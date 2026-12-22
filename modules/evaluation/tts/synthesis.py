"""Generate benchmark WAVs from a Style-Bert-VITS2 checkpoint."""
from __future__ import annotations

import importlib.metadata
import json
import platform
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from modules.enrichment.schema import compute_file_sha256
from .suite import load_eval_suite


def synthesize_sbv2(
    suite_path: Path, checkpoint: Path, output_dir: Path, *,
    config: Path | None = None, style_vectors: Path | None = None,
    device: str = "cuda", seed: int = 42, style: str = "Neutral",
    use_reference: bool = False, length: float = 1.0,
) -> dict:
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Length must be positive and finite")
    import torch
    from style_bert_vits2.constants import Languages
    from style_bert_vits2.tts_model import TTSModel
    from style_bert_vits2.nlp import bert_models

    config = config or checkpoint.parent / "config.json"
    style_vectors = style_vectors or checkpoint.parent / "style_vectors.npy"
    inputs = {name: {"path": str(path.resolve()), "sha256": compute_file_sha256(path)}
              for name, path in (("checkpoint", checkpoint), ("config", config), ("style_vectors", style_vectors))}
    suite = load_eval_suite(suite_path)
    ids = [item["utt_id"] for item in suite]
    if not ids or len(ids) != len(set(ids)) or any(not re.fullmatch(r"[\w-]+", uid) for uid in ids):
        raise ValueError("Suite requires unique, valid utterance IDs")
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    cuda = device == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Pass --device cpu to use CPU")

    model = TTSModel(checkpoint, config, style_vectors, device)
    model.load()
    languages = {"ja": Languages.JP, "en": Languages.EN, "zh": Languages.ZH}
    bert_ids = {"ja": "ku-nlp/deberta-v2-large-japanese-char-wwm",
                "en": "microsoft/deberta-v3-large", "zh": "hfl/chinese-roberta-wwm-ext-large"}
    used_languages = sorted({item["language"] for item in suite})
    for code in used_languages:
        bert_models.load_tokenizer(languages[code], bert_ids[code])
        bert_models.load_model(languages[code], bert_ids[code])

    def infer(item):
        language = languages[item["language"]]
        reference = item.get("ref_wav") if use_reference else None
        if use_reference and (not reference or not Path(reference).is_file()):
            raise ValueError("Reference audio is missing")
        if reference and item.get("gt_wav") and Path(reference).samefile(item["gt_wav"]):
            raise ValueError("Synthesis reference overlaps target audio")
        return model.infer(text=item["text"], language=language, style=style, length=length, reference_audio_path=reference)

    with torch.inference_mode():
        torch.manual_seed(seed)
        infer(suite[0])
        if cuda:
            torch.cuda.synchronize()
        rows = []
        with tempfile.TemporaryDirectory(dir=output_dir.parent) as temp:
            stage = Path(temp) / "synthesis"
            stage.mkdir()
            for index, item in enumerate(suite):
                uid = item["utt_id"]
                torch.manual_seed(seed + index)
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                try:
                    sample_rate, samples = infer(item)
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    if not len(samples) or not np.isfinite(samples).all():
                        raise ValueError("Synthesis returned invalid audio")
                    sf.write(stage / f"{uid}.wav", samples, sample_rate, subtype="PCM_16")
                    rows.append({
                        "utt_id": uid, "wav_path": f"{uid}.wav", "synth_sec": elapsed,
                        "rtf": elapsed / (len(samples) / sample_rate),
                        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
                    })
                except Exception as exc:
                    rows.append({"utt_id": uid, "error": f"{type(exc).__name__}: {exc}"})
            (stage / "outputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            summary = {
                "suite_sha256": compute_file_sha256(suite_path), "inputs": inputs,
                "checkpoint_mb": checkpoint.stat().st_size / 2**20,
                "device": torch.cuda.get_device_name() if cuda else platform.processor() or "cpu",
                "sbv2_version": importlib.metadata.version("style-bert-vits2"),
                "torch_version": torch.__version__, "seed": seed, "style": style, "length": length,
                "bert_models": {code: bert_ids[code] for code in used_languages},
                "uses_reference": use_reference, "n_failed": sum("error" in row for row in rows),
                "n_expected": len(suite),
            }
            (stage / "synthesis.json").write_text(json.dumps(summary, indent=2) + "\n")
            stage.rename(output_dir)
    return summary
