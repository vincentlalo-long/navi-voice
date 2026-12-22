# New Character Onboarding Guide (End-to-End -> Kaggle GPU)

This guide describes the generic workflow to add any new character (`<character_id>`) to the pipeline, export a clean **Style-BERT-VITS2 (`JP-Extra`)** dataset, and fine-tune it on a **Kaggle GPU**.

---

## 0. Naming Convention & Directory Isolation

Assign each character a lowercase ASCII identifier `<character_id>` (e.g., `char_a`, matching `[a-z0-9_]+`) and a display name `<SpeakerName>` (e.g., `CharA`). All stages are isolated by `<character_id>` so multiple characters never overwrite each other:

| Artifact | Path |
| :--- | :--- |
| Raw source audio | `datasets/raw_<character_id>/` |
| Character profile config | `configs/profiles/<character_id>.json` *(ignored by `.gitignore`)* |
| Pipeline output (auto-isolated) | `datasets/processed/energy/<character_id>/` |
| SBV2 export directory | `datasets/exports/sbv2_<character_id>/` |
| Dedicated Kaggle kernel folder | `datasets/exports/kaggle_kernel_<character_id>/` |
| Downloaded weights | `datasets/exports/<character_id>_weights/` |

---

## 1. Environment & Raw Audio Preparation

### Environment Check
```bash
source .venv/bin/activate
# Required: Python 3.11, faster-whisper, soundfile, scipy, numpy, torch
```
Install the Kaggle CLI if needed and place your API token at `~/.kaggle/kaggle.json` (`chmod 600`).

### Raw Audio Guidelines
Place `.wav`, `.mp3`, or `.flac` files in `datasets/raw_<character_id>/`.

- The pipeline automatically downmixes to **mono** and polyphase-resamples to **44.1 kHz** during slicing.
- **Input quality:** avoid heavy BGM, SFX, or overlapping multi-speaker dialogue. If a source contains back-and-forth conversations between two speakers, pre-trim or diarize first — the pipeline does not currently perform automatic speaker verification.
- **Recommended corpus size:** at least `>= 100` utterances (`>= 15–20 min`) for stable voice cloning; `30–120 min` of clean speech is ideal.

---

## 2. Create a Character Profile

Copy the minimal template [sbv2_character.example.json](../configs/profiles/sbv2_character.example.json):

```bash
cp configs/profiles/sbv2_character.example.json configs/profiles/<character_id>.json
```

Update the speaker and path fields:

```json
{
  "speaker": {
    "name": "<SpeakerName>",
    "language": "JA",
    "file_prefix": "<character_id>"
  },
  "paths": {
    "raw_dir": "datasets/raw_<character_id>",
    "output_dir": "datasets/processed",
    "dataset_list": "dataset.list"
  },
  "audio": {
    "slicer_method": "energy",
    "sample_rate": 44100,
    "target_peak_db": -1.0,
    "normalization_method": "peak"
  },
  "asr": {
    "model_size": "large-v3",
    "device": "cuda",
    "compute_type": "float16",
    "beam_size": 5,
    "language": "ja"
  }
}
```

> **Note:** `emotion_rules` is not needed for Style-BERT-VITS2 — training only consumes clean 44.1 kHz audio and transcripts from `esd.list`.

---

## 3. Run the Dataset Mining Pipeline

### 3.1. 60-second dry run (verify config, ASR, and VRAM)
```bash
.venv/bin/python scripts/voice_dataset_miner.py \
  --profile <character_id> \
  --slicer energy \
  --sample-seconds 60
```

Preview files go to `datasets/processed/.preview/energy/<character_id>/`. Use a positive duration with slicing enabled.

### 3.2. Full run
```bash
.venv/bin/python scripts/voice_dataset_miner.py \
  --profile <character_id> \
  --slicer energy
```

- Outputs are written to `datasets/processed/energy/<character_id>/`: `slices/`, `metadata.json`, `metadata.csv`, `manifest.jsonl`, and `dataset.list`.
- After tweaking QC thresholds, rerun on CPU using the SHA-256 ASR cache (no re-transcription required):
  ```bash
  .venv/bin/python scripts/voice_dataset_miner.py \
    --profile <character_id> \
    --slicer energy \
    --retag-only
  ```

---

## 4. Quality Checks Before Export

### 4.1. Boundary check (detect phoneme clipping / clicks)
```bash
.venv/bin/python scripts/verify_boundaries.py \
  --slices-dir datasets/processed/energy/<character_id>/slices
```
Target: high `CLEAN + SAFE` ratio (typically `> 95%`) and low `WARN`.

### 4.2. Style-BERT-VITS2 compatibility check
```bash
.venv/bin/python scripts/check_sbv2_compat.py \
  --dataset-dir datasets/processed/energy \
  --profile <character_id>
```
Confirm `RESULT: PASS` (`errors=0`). Spot-check 10–20 random WAV slices against `metadata.csv` to catch multi-speaker bleed or BGM early.

---

## 5. Export to Style-BERT-VITS2 Layout (`raw/` + `esd.list`)

### Choose `--tier` based on clean corpus size
- Sufficient `GOLD` data (e.g., `>= 30–40 min` / `>= 500` utterances): use `--tier gold`.
- Small corpus (`< 30 min`): use `--tier all` (`GOLD + SILVER`).

### Run export (deduplication and `dataset-metadata.json` included)
```bash
.venv/bin/python notebook/export_sbv2_dataset.py \
  --dataset-dir datasets/processed/energy/<character_id> \
  --output-dir datasets/exports/sbv2_<character_id> \
  --speaker <SpeakerName> \
  --tier gold \
  --kaggle-dataset-id <kaggle_username>/<character_id>-sbv2-gold \
  --zip
```

To replace an existing SBV2 export, add `--overwrite`. This replaces the entire export directory and, with `--zip`, its ZIP archive. Keep unrelated files outside that directory. Audio that differs from its recorded SHA-256 stops the export. Legacy records without a hash produce a warning and are counted in `unverified_count`.

### Validate the exported `esd.list`
```bash
.venv/bin/python scripts/check_sbv2_compat.py \
  --dataset-dir datasets/exports/sbv2_<character_id>
```
Verify `errors=0` and watch for `ESD_DUPLICATE_TEXT` warnings (if `--no-dedup` was used).

---

## 6. Upload to Kaggle & Fine-Tune on GPU

### 6.1. Create a private Kaggle Dataset
```bash
kaggle datasets create -p datasets/exports/sbv2_<character_id> --dir-mode zip
```
*(To push an updated version of an existing dataset:)*
```bash
kaggle datasets version -p datasets/exports/sbv2_<character_id> -m "update dataset" --dir-mode zip
```

### 6.2. Create a dedicated kernel directory
Never edit the template files in `notebook/` for individual runs — copy them into a character-specific folder to keep each run reproducible:

```bash
mkdir -p datasets/exports/kaggle_kernel_<character_id>
cp notebook/train_style_bert_vits2_kaggle.ipynb datasets/exports/kaggle_kernel_<character_id>/
cp notebook/kernel-metadata.example.json datasets/exports/kaggle_kernel_<character_id>/kernel-metadata.json
```

### 6.3. Edit `kernel-metadata.json`
Replace all placeholders:
- `"id"`: `"<kaggle_username>/<character_id>-sbv2-finetune"`
- `"title"`: `"<SpeakerName> Style-BERT-VITS2 Finetune"`
- `"dataset_sources"`: `["<kaggle_username>/<character_id>-sbv2-gold"]` *(must match `--kaggle-dataset-id` from step 5)*

### 6.4. Edit Cell 1 of the copied `train_style_bert_vits2_kaggle.ipynb`
- `MODEL_NAME = "<character_id>"`
- `SAMPLE_TEXTS = [...]` *(2–3 neutral test lines for post-training listening check)*
- `SMOKE_TEST = True` for a quick 2-epoch pipeline check; set `False` for the real run.
- **Recommended `EPOCHS` on Kaggle T4 (`BATCH_SIZE = 4`):**

| Filtered dataset duration | Suggested `EPOCHS` | `SAVE_EVERY_STEPS` |
| :--- | :---: | :---: |
| `< 30 min` | `50 – 60` | `500` |
| `30 – 90 min` | `30 – 40` | `500` |
| `> 90 min` | `20 – 25` | `500` |

- *(Optional)* Hugging Face Hub auto-upload: add a Kaggle Secret named `HF_TOKEN` (Write permission) and set `HF_REPO_ID = "<hf_username>/<character_id>-sbv2"`.

### 6.5. Push the kernel to Kaggle GPU
```bash
kaggle kernels push -p datasets/exports/kaggle_kernel_<character_id> --accelerator NvidiaTeslaT4
```

Check run status:
```bash
kaggle kernels status <kaggle_username>/<character_id>-sbv2-finetune
```

---

## 7. Download & Verify Outputs

```bash
mkdir -p datasets/exports/<character_id>_weights
kaggle kernels output <kaggle_username>/<character_id>-sbv2-finetune \
  -p datasets/exports/<character_id>_weights
```

Confirm all three required artifacts exist under `export_<character_id>/`:
- `<character_id>_e<E>_s<S>.safetensors`
- `config.json`
- `style_vectors.npy`

Listen to `samples/sample_*.wav` before deploying the checkpoint.

---

## 8. Troubleshooting

| Symptom | Common Cause | Fix |
| :--- | :--- | :--- |
| Many clear utterances rejected with `no_speech_prob_above_silver` | Old gate rejected on `no_speech_prob` alone without checking `avg_logprob` | Fixed in `modules/enrichment/quality_control.py`. Run `--retag-only` to recover cached records without re-running ASR. |
| Model blends two voices or repeats phrases | Overlapping dialogue or duplicate lines in raw audio | Spot-check slices early; keep export deduplication enabled; pre-filter or diarize multi-speaker segments before rerunning. |
| `pyopenjtalk` / `pyworld` install failure on Kaggle | Kaggle default container uses Python 3.13 | The notebook builds an isolated Python 3.11 venv in `/tmp/sbv2_venv` via `uv`. Make sure **Internet** is enabled. |
| GPU OOM on Kaggle T4 | `BATCH_SIZE` too large or overly long clips | Lower `BATCH_SIZE = 2` and keep `--max-duration 12.0` during export. |
| Over-compressed / unusually quiet output | Double normalization | The notebook invokes `preprocess_all.py` without `--normalize` or `--trim` because audio is already conditioned by this repo. Do not add those flags. |
| `kaggle kernels push` overwrites a previous kernel | Pushing directly from `notebook/` with old metadata | Always copy into a dedicated `datasets/exports/kaggle_kernel_<character_id>/` directory per character. |

---

## 9. Onboarding Checklist

- [ ] Raw audio placed in `datasets/raw_<character_id>/` (BGM/overlapping speakers minimized).
- [ ] Profile `configs/profiles/<character_id>.json` created from template.
- [ ] 60s dry run and full mining run completed cleanly.
- [ ] `verify_boundaries.py` and `check_sbv2_compat.py` passed.
- [ ] Spot-checked 10–20 random slices against their transcripts.
- [ ] Exported `sbv2_<character_id>` (dedup + `dataset-metadata.json`), validated `esd.list` with zero errors.
- [ ] Uploaded private Kaggle Dataset.
- [ ] Dedicated Kaggle kernel configured (`id`, `dataset_sources`, `MODEL_NAME`, `EPOCHS`, `SAMPLE_TEXTS`).
- [ ] Downloaded `.safetensors`, `config.json`, `style_vectors.npy` and listened to `samples/*.wav`.
