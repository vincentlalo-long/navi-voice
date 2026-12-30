# Trained Voice Models & TTS Benchmark Results

Catalog of the fine-tuned **Style-BERT-VITS2 (`JP-Extra`)** character voice models produced with this pipeline, their training datasets, and observed 5-axis benchmark metrics.

> [!NOTE]
> Raw audio, processed datasets, and private character profiles are gitignored. Trained checkpoint bundles (`.safetensors`, `config.json`, `style_vectors.npy`) are hosted on Hugging Face Hub (linked below).

---

## 1. Model Inventory

All checkpoints use **[Style-BERT-VITS2 (`JP-Extra`)](https://github.com/litagin02/Style-Bert-VITS2)** (`44.1 kHz` mono, single default `Neutral` style) with [`ku-nlp/deberta-v2-large-japanese-char-wwm`](https://huggingface.co/ku-nlp/deberta-v2-large-japanese-char-wwm), trained on Kaggle NVIDIA Tesla T4 (`batch_size=4`).

| Model ID | Character | Hugging Face Hub | Checkpoint | Epochs / Steps | Training Set (Exported `esd.list`) | Audio Prep | Prompt Suite |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **`kurisu`** | Makise Kurisu | [vincentlalo/makise-kurisu-sbv2](https://huggingface.co/vincentlalo/makise-kurisu-sbv2) | `kurisu_e20_s8340.safetensors` | 20 / 8,340 | `GOLD` — 1,657 utterances (`126.4 min`) | `energy` slicer, 5 ms fade, Peak `-1.0 dBFS`, 44.1 kHz mono | [kurisu.jsonl](../configs/tts_benchmark/kurisu.jsonl) + 40 held-out clips |
| **`mikoto`** | Misaka Mikoto | [vincentlalo/misaka-mikoto-sbv2](https://huggingface.co/vincentlalo/misaka-mikoto-sbv2) | `mikoto_e60_s4440.safetensors` | 60 / 4,440 | `GOLD+SILVER` — 288 utterances (`18.4 min`) | `energy` slicer, 5 ms fade, Peak `-1.0 dBFS`, 44.1 kHz mono | [mikoto.jsonl](../configs/tts_benchmark/mikoto.jsonl) (100 authored) |
| **`haruhi`** | Suzumiya Haruhi | [vincentlalo/suzumiya-haruhi-sbv2](https://huggingface.co/vincentlalo/suzumiya-haruhi-sbv2) | `haruhi_e30_s7650.safetensors` | 30 / 7,650 | `GOLD` — 1,009 utterances (`87.1 min`) | `energy` slicer, polyphase `22.05→44.1 kHz`, 5 ms fade, Peak `-1.0 dBFS` | [haruhi.jsonl](../configs/tts_benchmark/haruhi.jsonl) (100 authored) |
| **`misaki`** | Shokuhou Misaki | [vincentlalo/shokuhou-misaki-sbv2](https://huggingface.co/vincentlalo/shokuhou-misaki-sbv2) | `misaki_e50_s5700.safetensors` | 50 / 5,700 | `GOLD+SILVER` — 449 utterances (`31.5 min`) | `energy` slicer, `group_ebu_r128` (`-23 LUFS`), 5 ms fade, 44.1 kHz mono | [misaki.jsonl](../configs/tts_benchmark/misaki.jsonl) (100 authored) |

Each checkpoint bundle consists of:
- `<character>_e<epoch>_s<step>.safetensors` — model weights (~240 MB)
- `config.json` — model and text configuration
- `style_vectors.npy` — extracted style embedding(s)

---

## 2. Observed 5-Axis TTS Benchmark Summary

Measured on an **NVIDIA RTX 4060 Laptop GPU (8 GB VRAM)** using `scripts/run_tts_benchmark.py` (`eval_v2_redimnet`) with:
- **ASR:** [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (`large-v3`) + independent CPU secondary ASR (`reazonspeech-k2`) with `pyopenjtalk` Japanese reading normalization
- **Speaker Similarity:** IDRnD **ReDimNet** (`M:ft_mix:vb2+vox2+cnc`) cosine similarity against 30-clip target centroid (`Spk Margin` = target centroid SIM minus max rival centroid SIM across the other two characters)
- **Naturalness:** [`UTMOSv2`](https://github.com/sarulab-speech/UTMOSv2) (with `UTMOSv2 Δ` anchored against 10 real recordings per character: held-out ground truth for Kurisu, centroid clips for Mikoto/Haruhi) + [`audiobox-aesthetics`](https://github.com/facebookresearch/audiobox-aesthetics) (`PQ` / `CE`) on matched per-bucket subset (2 prompts/bucket)

| Suite / Candidate | Eval | CER Surf ↓ | CER Read ↓ | CER 2nd ↓ | Fail >50% ↓ | SIM-cent ↑ | Spk Margin ↑ | UTMOSv2 ↑ | UTMOSv2 Δ | ABX PQ ↑ | F0 Med (Hz) | F0 IQR (st) | Clip % ↓ | RTF Med ↓ | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kurisu_v2` **Original** | 40/40 | 0.00% | 0.00% | 8.83% | 0.00% | 0.785 | +0.280 | 2.586 | ref | 7.84 | 289.2 | 6.07 | 0.0% | — | — |
| `kurisu_v2` `e20_neutral` | 140/140 | 6.08% | 3.04% | 4.37% | 0.71% | 0.714 | +0.139 | 2.645 | +0.616 | 7.67 | 276.8 | 5.41 | 0.0% | 0.037 | 1931 MB |
| `kurisu_v2` `e20_length_0.9` | 140/140 | 6.05% | 3.12% | 4.47% | 0.00% | 0.721 | +0.145 | 2.573 | +0.544 | 7.62 | 276.7 | 5.34 | 0.0% | 0.041 | 1898 MB |
| `mikoto_v2` `e60_neutral` | 100/100 | 4.49% | 2.12% | 2.80% | 0.00% | 0.842 | +0.245 | 2.443 | +0.384 | 7.67 | 288.2 | 5.80 | 3.0% | 0.032 | 1954 MB |
| `haruhi_v2` `e30_neutral` | 100/100 | 5.33% | 2.99% | 2.43% | 0.00% | 0.851 | +0.238 | 2.084 | -0.005 | 7.53 | 354.0 | 6.61 | 2.0% | 0.042 | 1866 MB |
| `misaki_v2` `e50_neutral` | 100/100 | 5.54% | 2.68% | 2.34% | 0.00% | 0.828 | +0.207 | 2.668 | +0.399 | 7.60 | 323.5 | 5.30 | 1.0% | 0.030 | 1965 MB |

### Key Observations & Caveats
- **Intelligibility (`CER Read` / `CER 2nd`):** All four models achieve `2.1%–3.1%` Japanese reading CER on Faster-Whisper and `2.3%–4.5%` on independent `reazonspeech-k2`. The main error bucket across all models is English–Japanese `code_switch` (`18%–22%` surface CER), expected for a `JP-Extra` checkpoint.
- **Speaker Separation (`ReDimNet`):** All four models achieve clear positive speaker margins (`+0.139` to `+0.245`), resolving the earlier negative-margin artifact seen with English-pretrained `wavlm-base-plus-sv`.
- **Kurisu (`e20`):** Strongest overall balance — `UTMOSv2 Δ = +0.616 / +0.544` vs 10-clip held-out GT baseline (`2.029`), `F0 DTW r = 0.721 / 0.742` (`RMSE 4.18 / 4.11 st`), `0%` hard clipping. `length=0.9` eliminates the single catastrophic failure (`0.71% → 0.00%`) at the cost of faster pacing (`Dur Ratio 0.78` vs `0.86`). Also ships **5 supervised emotion styles** (`Neutral`, `Gentle`, `Flustered`, `Agitated`, `Playful`) in `style_vectors.npy` (`(5, 256)`) derived from Phase 3 GOLD enrichment (`style_weight=2.5` preserves `ReDimNet SIM 0.700–0.715`, `0%` clipping, and `UTMOSv2 2.525–2.685` across styles).
- **Mikoto (`e60`):** Lowest Faster-Whisper reading CER (`2.12%`, `0%` failures), strong ReDimNet margin (`+0.245`), and positive `UTMOSv2 Δ` (`+0.384` vs centroid baseline `2.058`) despite only 288 training utterances.
- **Haruhi (`e30`):** Strong ReDimNet margin (`+0.238`) and low `reazonspeech-k2` reading CER (`2.43%`). Lower raw `UTMOSv2` (`2.084`) matches its 10-clip real centroid baseline (`2.089`, `UTMOSv2 Δ = -0.005`, `ABX PQ 7.53 vs 7.54`), indicating the quality ceiling is set by the upsampled `22.05 kHz` source audio rather than checkpoint over-training.
- **Misaki (`e50`):** Highest raw `UTMOSv2` (`2.668`, `UTMOSv2 Δ = +0.399` vs centroid baseline `2.269`), lowest `reazonspeech-k2` reading CER (`2.34%`, `0%` failures), strong ReDimNet margin (`+0.207` vs `kurisu`/`mikoto`/`haruhi`), and low hard clipping (`1.0%`) with `group_ebu_r128`.
- **Pending human checks:** The 40 real held-out `kurisu_v2` rows still carry `transcript_source: "unreviewed_asr"`, and Blind A/B human listening ratings have not yet been logged.

---

## 2.5 Controlled Multi-Architecture Comparison (`kurisu` GOLD: SBV2 vs GPT-SoVITS v2)

Trained on the exact same `kurisu` GOLD corpus (`1,657` utterances, `126.4 min`) and evaluated across **3 seeds (`42, 43, 44`)** at **matched `32 kHz`** (`40` shared naturalness prompts/model, `text_split_method="cut0"`, held-out reference clip `kurisu_00055.wav` for GPT-SoVITS v2, checkpoint `kurisu-e10.ckpt + kurisu_e8_s1672.pth` selected on a disjoint 15-prompt dev grid):

| Model (3-seed mean ± std, 32 kHz) | HF Hub | CER Read (Whisper) ↓ | CER Read (Reazon-k2) ↓ | Fail >50% ↓ | ReDimNet SIM ↑ | Spk Margin ↑ | UTMOSv2 ↑ | ABX PQ ↑ | ABX CE ↑ | RTF ↓ | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original recordings** (40) | — | 0.00% | 8.83% | 0.00% | 0.785 | +0.273 | 2.539 | 7.64 | 5.58 | — | — |
| **SBV2 `JP-Extra`** (`e20_neutral`) | [makise-kurisu-sbv2](https://huggingface.co/vincentlalo/makise-kurisu-sbv2) | **2.82 ± 0.14%** | **4.15 ± 0.31%** | **0.48%** | 0.715 ± 0.001 | +0.140 ± 0.002 | **2.615 ± 0.043** | 7.66 ± 0.01 | 5.59 ± 0.01 | **0.038** | 1,940 MB |
| **GPT-SoVITS v2** (`e10_e8`, `cut0`) | [makise-kurisu-gsv2](https://huggingface.co/vincentlalo/makise-kurisu-gsv2) | 4.70 ± 0.22% | 6.24 ± 0.05% | 2.14% | **0.751 ± 0.001** | **+0.272 ± 0.002** | 2.478 ± 0.041 | **7.85 ± 0.01** | **5.75 ± 0.01** | 0.229 | **1,777 MB** |

- **Takeaway:** GPT-SoVITS v2 (`e10_e8`, `cut0`) leads decisively in speaker identity (`+0.272` margin, matching ground truth), Audiobox aesthetics (`PQ 7.85`, `CE 5.75`), and pure-Japanese authored buckets (`character 0.70%`, `dialogue 1.03%`, `expressive 2.71%`, `long 0.28%`). Style-BERT-VITS2 (`JP-Extra`) leads in overall CER (`2.82%`), `code_switch` (`9.83%` vs `39.33%`), `UTMOSv2` (`2.615` vs `2.478`), and inference speed (`~6×` faster).
- **Caveats:** Compares full *"architecture + pretrained base"* stacks (SBV2 uses Japanese DeBERTa-v2; GPT-SoVITS v2 uses zero BERT features for Japanese); GPT-SoVITS v2 pitch (`245 Hz` median) depends on the single held-out reference clip; `code_switch` has only 5 prompts; Blind A/B human listening is still pending.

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
