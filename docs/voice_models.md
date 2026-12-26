# Trained Voice Models & TTS Benchmark Results

Catalog of the fine-tuned **Style-BERT-VITS2 (`JP-Extra`)** character voice models produced with this pipeline, their training datasets, and observed 5-axis benchmark metrics.

> [!NOTE]
> Raw audio, processed datasets, and private character profiles are gitignored. Trained checkpoint bundles (`.safetensors`, `config.json`, `style_vectors.npy`) are hosted on Hugging Face Hub (linked below).

---

## 1. Model Inventory

All checkpoints use **[Style-BERT-VITS2 (`JP-Extra`)](https://github.com/litagin02/Style-Bert-VITS2)** (`44.1 kHz` mono, single default `Neutral` style) with [`ku-nlp/deberta-v2-large-japanese-char-wwm`](https://huggingface.co/ku-nlp/deberta-v2-large-japanese-char-wwm), trained on Kaggle NVIDIA Tesla T4 (`batch_size=4`).

| Model ID | Character | Hugging Face Hub | Checkpoint | Epochs / Steps | Training Set (Exported `esd.list`) | Audio Prep | Prompt Suite |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **`kurisu`** | Makise Kurisu | [vincentlalo/amadeus-kurisu-sbv2](https://huggingface.co/vincentlalo/amadeus-kurisu-sbv2) | `kurisu_e20_s8340.safetensors` | 20 / 8,340 | `GOLD` — 1,657 utterances (`126.4 min`) | `energy` slicer, 5 ms fade, Peak `-1.0 dBFS`, 44.1 kHz mono | [kurisu.jsonl](../configs/tts_benchmark/kurisu.jsonl) + 40 held-out clips |
| **`mikoto`** | Misaka Mikoto | [vincentlalo/amadeus-mikoto-sbv2](https://huggingface.co/vincentlalo/amadeus-mikoto-sbv2) | `mikoto_e60_s4440.safetensors` | 60 / 4,440 | `GOLD+SILVER` — 288 utterances (`18.4 min`) | `energy` slicer, 5 ms fade, Peak `-1.0 dBFS`, 44.1 kHz mono | [mikoto.jsonl](../configs/tts_benchmark/mikoto.jsonl) (100 authored) |
| **`haruhi`** | Suzumiya Haruhi | [vincentlalo/amadeus-haruhi-sbv2](https://huggingface.co/vincentlalo/amadeus-haruhi-sbv2) | `haruhi_e30_s7650.safetensors` | 30 / 7,650 | `GOLD` — 1,009 utterances (`87.1 min`) | `energy` slicer, polyphase `22.05→44.1 kHz`, 5 ms fade, Peak `-1.0 dBFS` | [haruhi.jsonl](../configs/tts_benchmark/haruhi.jsonl) (100 authored) |

Each checkpoint bundle consists of:
- `<character>_e<epoch>_s<step>.safetensors` — model weights (~240 MB)
- `config.json` — model and text configuration
- `style_vectors.npy` — extracted style embedding(s)

---

## 2. Observed 5-Axis TTS Benchmark Summary

Measured on an **NVIDIA RTX 4060 Laptop GPU (8 GB VRAM)** using `scripts/run_tts_benchmark.py` with:
- **ASR:** [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (`large-v3`) + `pyopenjtalk` Japanese reading normalization
- **Speaker Similarity:** [`microsoft/wavlm-base-plus-sv`](https://huggingface.co/microsoft/wavlm-base-plus-sv) (cosine similarity against 30-clip target centroid; `Spk Margin` = target centroid SIM minus max rival centroid SIM)
- **Naturalness:** [`UTMOSv2`](https://github.com/sarulab-speech/UTMOSv2) + [`audiobox-aesthetics`](https://github.com/facebookresearch/audiobox-aesthetics) (`PQ` / `CE`) on matched per-bucket subset (2 prompts/bucket)

| Suite / Candidate | Eval | CER Surf ↓ | CER Read ↓ | Fail >50% ↓ | SIM-cent ↑ | Spk Margin ↑ | UTMOSv2 ↑ | ABX PQ ↑ | F0 Med (Hz) | F0 IQR (st) | Clip % ↓ | RTF Med ↓ | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kurisu_v2` **Original** | 40/40 | 0.00% | 0.00% | 0.00% | 0.945 | +0.040 | 2.572 | 7.84 | 289.2 | 6.07 | 0.0% | — | — |
| `kurisu_v2` `e20_neutral` | 140/140 | 6.08% | 3.04% | 0.71% | 0.950 | +0.041 | 2.603 | 7.67 | 276.8 | 5.41 | 0.0% | 0.037 | 1931 MB |
| `kurisu_v2` `e20_length_0.9` | 140/140 | 6.05% | 3.12% | 0.00% | 0.947 | +0.041 | 2.649 | 7.62 | 276.7 | 5.34 | 0.0% | 0.041 | 1898 MB |
| `mikoto_v2` `e60_neutral` | 100/100 | 4.49% | 2.12% | 0.00% | 0.934 | -0.005 | 2.550 | 7.67 | 288.2 | 5.80 | 3.0% | 0.032 | 1954 MB |
| `haruhi_v2` `e30_neutral` | 100/100 | 5.33% | 2.99% | 0.00% | 0.908 | -0.024 | 1.871 | 7.53 | 354.0 | 6.61 | 2.0% | 0.042 | 1866 MB |

### Key Observations & Caveats
- **Intelligibility (`CER Read`):** All three models achieve `2.1%–3.1%` Japanese reading CER on authored and held-out Japanese prompts. The main error bucket across all models is English–Japanese `code_switch` (`18%–22%` surface CER), expected for a `JP-Extra` checkpoint.
- **Kurisu (`e20`):** Strongest overall balance — matches original recording naturalness (`UTMOSv2 ~2.60–2.65`), positive speaker margin (`+0.041`), `0%` hard clipping. `length=0.9` eliminates the single catastrophic failure (`0.71% → 0.00%`) at the cost of faster pacing (`Dur Ratio 0.78` vs `0.86`).
- **Mikoto (`e60`):** Lowest reading CER (`2.12%`, `0%` failures) despite only 288 training utterances. Slightly negative `Spk Margin` (`-0.005`) warrants listening verification because `wavlm-base-plus-sv` is English-pretrained and compresses separation between similar high-pitched Japanese female voices.
- **Haruhi (`e30`):** Noticeably lower `UTMOSv2` (`1.871`) and high median pitch (`354.0 Hz`, likely from upsampled `22.05 kHz` source audio and/or over-training at epoch 30). Candidate for earlier-epoch check or re-training with `group_ebu_r128`.
- **Pending human checks:** The 40 real held-out `kurisu_v2` rows still carry `transcript_source: "unreviewed_asr"`, and Blind A/B human listening ratings have not yet been logged.

---

## 3. Minimal SBV2 Inference Usage

Place `<weights>.safetensors`, `config.json`, and `style_vectors.npy` in a character folder and load via [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2):

```python
from pathlib import Path
from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp import bert_models
from style_bert_vits2.tts_model import TTSModel

bert_models.load_model(Languages.JP, "ku-nlp/deberta-v2-large-japanese-char-wwm")
bert_models.load_tokenizer(Languages.JP, "ku-nlp/deberta-v2-large-japanese-char-wwm")

model_dir = Path("model_assets/<character_id>")
model = TTSModel(
    model_path=model_dir / "<checkpoint>.safetensors",
    config_path=model_dir / "config.json",
    style_vec_path=model_dir / "style_vectors.npy",
    device="cuda",
)
sr, audio = model.infer(text="おはよう。実験の準備はもうできているの？", language=Languages.JP)
```

For full benchmark commands, suite creation, and Blind A/B workflows, see [docs/tts_benchmark.md](tts_benchmark.md).
