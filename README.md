# Voice Dataset Engine & Style-BERT-VITS2 Workflow

A modular toolkit for preparing clean, multi-character speech datasets from long-form raw dialogue audio — covering multi-algorithm slicing, loudness normalization, hardened Whisper ASR, acoustic/ASR quality control, and **Style-BERT-VITS2 (`JP-Extra`)** export and Kaggle GPU fine-tuning.

---

## 1. Overview & Core Objectives

Preparing high-quality speech datasets for Text-to-Speech (TTS) fine-tuning from long-form raw dialogue presents recurring acoustic challenges:
- **Phoneme Clipping**: Truncating low-energy unvoiced consonants (such as `/s/`, `/sh/`, `/h/`, `/k/`) at utterance onset or offset.
- **Gibbs Transient Clicking**: Abrupt non-zero cuts causing step jumps $|x[0]| > 0.05$, generating high-frequency clicks $O(1/f)$.
- **Mid-sentence Over-segmentation**: Fragmenting natural sentences into incomplete sub-2s phrases during micro-pauses.
- **Run-on Utterances**: Long monologues exceeding 10–12 seconds, causing alignment instability or OOM errors during training.

The operational workflow is decoupled into two layers:
1. **Character-agnostic data engine:** raw audio → slicing (5 Strategy Pattern algorithms) → zero-crossing snapping, Peak or EBU R128 normalization, raised-cosine fading → hardened Faster-Whisper ASR → 3-tier QC (`GOLD` / `SILVER` / `REJECT`) → Schema v2.0 `manifest.jsonl` (reusable across TTS backends).
2. **Style-BERT-VITS2 (`JP-Extra`) export & training:** `raw/` + `esd.list` export with exact-text deduplication → compatibility validation → isolated per-character Kaggle GPU fine-tuning.

---

## 2. Documentation

| Document | Scope |
| :--- | :--- |
| [New Character Onboarding Guide](docs/new_character_guide.md) | End-to-end guide: raw audio → profile → mining → validation → SBV2 export → Kaggle GPU training → checkpoint verification. |
| [TTS Benchmark](docs/tts_benchmark.md) | Held-out and authored test suites, checkpoint inference, paired A/B, and benchmark history. |
| [Notebook Quick Reference](notebook/README.md) | 3-step summary for SBV2 dataset export and Kaggle kernel setup. |
| [Introduction](docs/introduction.pdf) | Problem statement, four-stage corpus pipeline, design principles, and related work. |
| [Phase 2 Slicing Whitepaper](docs/slice.pdf) | Constrained interval formulation, five segmentation strategies, signal conditioning, evaluation methodology, and the full 3.42-hour benchmark. |
| [Phase 2 Benchmark Report](reports/benchmarks/benchmark_report.md) | Full empirical multi-algorithm comparison tables, charts, CBR boundary metrics, and duration distributions. |

---

## 3. Architecture & Modular Layout

```text
voice/
├── configs/
│   ├── default_config.json              # Base pipeline config (thresholds, ASR, QC gates)
│   └── profiles/
│       ├── sbv2_character.example.json  # Minimal template for new SBV2 characters (no emotion_rules)
│       ├── profile.example.json         # Legacy template including optional emotion_rules
│       └── *.json                       # Local private character profiles (gitignored)
├── datasets/
│   ├── raw_<character_id>/              # Source raw audio files (.wav, .mp3, .flac)
│   ├── processed/<slicer>/<id>/         # Isolated per-character slices, manifest, metadata
│   └── exports/                         # SBV2 exports, per-character Kaggle kernels, weights
├── docs/
│   ├── new_character_guide.md           # Generic end-to-end onboarding guide
│   ├── introduction.pdf                 # Problem statement, pipeline, and related work
│   └── slice.pdf                        # Phase 2: slicing, conditioning, and benchmark
├── modules/
│   ├── audio/                           # DSP normalization (Peak, cached EBU R128), fade, edge metrics
│   ├── slicers/                         # Strategy Pattern slicers (energy, silero, webrtc, whisper, hybrid)
│   ├── enrichment/                      # Hardened Whisper ASR, language profiles, text norm, QC, packager
│   ├── tagging/                         # Pure-DSP prosody extraction & optional legacy rule-based tagger
│   ├── evaluation/
│   │   ├── slicing/                     # Phase 2 boundary/segmentation metrics, benchmark runner, plots
│   │   ├── enrichment/                  # Enrichment audit metrics, report & visualization helpers
│   │   └── tts/                         # TTS evaluation, paired comparisons, and listening tests
│   └── cuda_utils.py                    # Dynamic CUDA/cuBLAS/cuDNN preloader
├── notebook/
│   ├── export_sbv2_dataset.py           # Export clean dataset to SBV2 raw/ + esd.list (+ dedup/Kaggle metadata)
│   ├── train_style_bert_vits2_kaggle.ipynb # Generic Kaggle GPU training notebook (JP-Extra)
│   ├── kernel-metadata.example.json     # Generic Kaggle kernel metadata template
│   └── README.md                        # Quick export & Kaggle training reference
├── reports/
│   └── benchmarks/                      # Benchmark reports (.md, .json) & PNG charts
├── scripts/
│   ├── voice_dataset_miner.py           # Main slicing, ASR, prosody, QC, and manifest pipeline
│   ├── check_sbv2_compat.py             # Validate processed dataset or SBV2 esd.list export
│   ├── verify_boundaries.py             # Audit slice edges for phoneme clipping / TOO_SHORT / clicks
│   ├── run_benchmark.py                 # Multi-slicer benchmark runner & chart generator
│   └── run_enrichment_audit.py          # Enrichment/QC audit report generator
├── tests/                               # Unit test suite (unittest)
├── requirements.txt
└── README.md
```

---

## 4. Slicing Algorithms

| Method | Core Mechanism | Strengths | Trade-offs |
| :--- | :--- | :--- | :--- |
| **`energy`** | Zero-copy SIMD strided RMS energy thresholding (`-38 dB`) + midpoint silence split + raised-cosine fade | Deterministic, ultra-fast, zero GPU/model dependency | Relies on silence gaps; sensitive to high-energy background music |
| **`silero`** | Pre-trained recurrent neural network (LSTM) on 64-band Log-Mel filterbanks | Detects high-frequency spectral footprints of unvoiced consonants even at low dB | Requires PyTorch inference runtime |
| **`webrtc`** | Gaussian Mixture Model (GMM) evaluating sub-band speech probabilities (16kHz) | Industry standard, lightweight CPU real-time processing | Lower resolution on noisy/BGM audio compared to neural VAD |
| **`whisper`** | Word-level timestamp mapping from Faster-Whisper cross-attention + Japanese punctuation restore | Groups into natural semantic clauses by construction; avoids mid-sentence pause splitting | Heaviest computation; requires GPU for acceptable latency |
| **`hybrid`** | Two-Stage: Whisper semantic macro-grouping + DSP short-time energy dip and zero-crossing snapping | Combines semantic clause integrity with sub-millisecond acoustic zero-crossing precision | Requires Faster-Whisper ASR pass |

---

## 5. Quick Start (End-to-End Multi-Character Flow)

### Environment Setup
```bash
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

*(Note: NVIDIA CUDA runtime libraries such as `cublas` and `cudnn` are dynamically preloaded on Linux, avoiding manual `LD_LIBRARY_PATH` setup.)*

### 1. Create a character profile
```bash
cp configs/profiles/sbv2_character.example.json configs/profiles/<character_id>.json
```
Place raw audio files (`.wav`, `.mp3`, `.flac`) in `datasets/raw_<character_id>/` and update `speaker.name`, `speaker.file_prefix`, and `paths.raw_dir`.

### 2. Run the mining pipeline
```bash
# Dry run (first 60 seconds)
.venv/bin/python scripts/voice_dataset_miner.py --profile <character_id> --slicer energy --sample-seconds 60

# Full run
.venv/bin/python scripts/voice_dataset_miner.py --profile <character_id> --slicer energy
```
Dry runs write to `datasets/processed/.preview/energy/<character_id>/`. Full runs write to `datasets/processed/energy/<character_id>/`. A missing profile stops the run.

Useful alternate modes:
```bash
# Slicing only (skip Whisper ASR)
.venv/bin/python scripts/voice_dataset_miner.py --profile <character_id> --slicer energy --skip-transcribe

# EBU R128 loudness normalization (-20 LUFS) instead of Peak
.venv/bin/python scripts/voice_dataset_miner.py --profile <character_id> --slicer energy --norm-method ebu_r128

# Recompute QC/tags/exports on CPU from SHA-256 cached ASR (no GPU/Whisper needed)
.venv/bin/python scripts/voice_dataset_miner.py --profile <character_id> --slicer energy --retag-only
```

### 3. Validate boundaries & SBV2 compatibility
```bash
.venv/bin/python scripts/verify_boundaries.py \
  --slices-dir datasets/processed/energy/<character_id>/slices

.venv/bin/python scripts/check_sbv2_compat.py \
  --dataset-dir datasets/processed/energy \
  --profile <character_id>
```

### 4. Export to Style-BERT-VITS2 layout (`raw/` + `esd.list`)
```bash
.venv/bin/python notebook/export_sbv2_dataset.py \
  --dataset-dir datasets/processed/energy/<character_id> \
  --output-dir datasets/exports/sbv2_<character_id> \
  --speaker <SpeakerName> \
  --tier gold \
  --kaggle-dataset-id <kaggle_username>/<character_id>-sbv2-gold \
  --zip

.venv/bin/python scripts/check_sbv2_compat.py \
  --dataset-dir datasets/exports/sbv2_<character_id>
```

To replace an existing SBV2 export, add `--overwrite`. This replaces the entire export directory and, with `--zip`, its ZIP archive. Keep unrelated files outside that directory. Audio that differs from its recorded SHA-256 stops the export. Legacy records without a hash produce a warning and are counted in `unverified_count`.

### 5. Fine-tune on Kaggle GPU
Follow [docs/new_character_guide.md](docs/new_character_guide.md#6-upload-to-kaggle--fine-tune-on-gpu) to upload the private Kaggle Dataset, copy `notebook/kernel-metadata.example.json` and `notebook/train_style_bert_vits2_kaggle.ipynb` into a dedicated folder per character, run training, and retrieve `.safetensors`, `config.json`, and `style_vectors.npy`.

---

## 6. Current Status & Scope

| Stage | Status | Notes / Primary Deliverables |
| :--- | :---: | :--- |
| **Ingest & Slicing (Phase 1–2)** | **Complete** | 5 slicer algorithms (`energy` default), zero-crossing snapping, raised-cosine fade, Peak / cached EBU R128 normalization, 3.42 h benchmark, [slice.pdf](docs/slice.pdf). |
| **ASR, Enrichment & QC (Phase 3)** | **Complete** | Hardened Faster-Whisper ASR, SHA-256 cache (`--retag-only`), confidence-gated `no_speech_prob` QC (`GOLD` / `SILVER` / `REJECT`), `verify_boundaries.py`, `check_sbv2_compat.py`. `emotion_rules` is optional/legacy and not required for SBV2. |
| **SBV2 Export & Kaggle Fine-Tuning** | **Ready** | Generic `notebook/export_sbv2_dataset.py` (reads `asr_diagnostics`, exact-text dedup, generates `dataset-metadata.json`), generic notebook/metadata templates, [new_character_guide.md](docs/new_character_guide.md). |
| **Speaker Verification & TTS Evaluation** | *Planned* | Automatic speaker-purity filtering / diarization and downstream TTS evaluation (`modules/evaluation/tts/`) are not yet implemented. |

---

## 7. Phase 2 Benchmarking & Recommendations Summary

The 5 slicing algorithms were benchmarked across 3.42 hours (12,301s) of continuous dialogue audio:

| Slicer Algorithm | CBR % (Clean+Safe) | Audio Coverage % (incl. silence) | Golden Range [2s–10s] % | Slicing RTF | Processing Speedup | Primary Recommendation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`energy`** | **99.3%** | **96.6%** | **95.6%** | **0.00138** | **725× faster** | 🏆 **Primary for TTS Training** (Clean silent cuts, best duration suitability) |
| **`hybrid`** | 88.1% | 92.1% | 92.9% | 0.02592 | 39× faster | Semantic option (Clause alignment, but lower coverage/CBR than Energy) |
| **`silero`** | 97.5% | 96.9% | 89.8% | 0.01966 | 51× faster | Strong neural VAD (High CBR, 9.3% run-on > 10s) |
| **`whisper`** | 78.4% | 94.2% | 94.6% | 0.02970 | 34× faster | Semantic baseline (Good durations, edges require DSP refinement) |
| **`webrtc`** | 88.8% | 98.3% | 88.0% | 0.00107 | 935× faster | ⚡ **Fastest CPU baseline** (11.2% WARN, use with downstream QC) |

> [!NOTE]
> These numbers are from the hardened Phase 2.1 run (2026-11-09). Earlier Silero/WebRTC run-on rates were inflated because VAD intervals were merged *after* padding (~1.2s effective pause); the fix merges raw intervals first, then pads. Hybrid drops long inter-sentence silences instead of retaining them as dead clips, so coverage no longer overstates speech preservation.

> [!TIP]
> **Detailed Benchmark Report & Visual Charts:**
> - **Benchmark Report:** [reports/benchmarks/benchmark_report.md](reports/benchmarks/benchmark_report.md)
> - **Charts:** [benchmark_comparison.png](reports/benchmarks/benchmark_comparison.png), [boundary_acoustic_detail.png](reports/benchmarks/boundary_acoustic_detail.png), [duration_distribution.png](reports/benchmarks/duration_distribution.png)
> - **Academic Whitepaper:** [docs/slice.pdf](docs/slice.pdf)

---

## 8. Verification, Tests & Benchmarking Commands

```bash
# Run unit test suite
.venv/bin/python -m unittest discover -s tests -p "test_*.py"

# Run multi-algorithm slicing benchmark suite
.venv/bin/python scripts/run_benchmark.py --slicers energy silero webrtc whisper hybrid

# Audit extracted slice boundaries
.venv/bin/python scripts/verify_boundaries.py --slices-dir datasets/processed/energy/<character_id>/slices

# Validate SBV2 readiness (processed dir) or export (esd.list + raw/)
.venv/bin/python scripts/check_sbv2_compat.py --dataset-dir datasets/processed/energy --profile <character_id>
.venv/bin/python scripts/check_sbv2_compat.py --dataset-dir datasets/exports/sbv2_<character_id>
```
