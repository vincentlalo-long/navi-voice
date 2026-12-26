# Voice Dataset Engine, SBV2 Training & TTS Benchmark

A modular pipeline for turning long-form raw dialogue audio into clean, leakage-safe TTS datasets, fine-tuning **Style-BERT-VITS2 (`JP-Extra`)** character models, and benchmarking synthesized speech quantitatively across 5 axes.

```text
Raw Audio (.wav/.mp3/.flac)
  └─► Slicing (5 algorithms) + DSP Conditioning (Peak / EBU R128 / group_ebu_r128, SNR/BGM, 5 ms fade)
        └─► Optional Speaker Purity (WavLM-SV / ECAPA, SHA-256 cached)
              └─► Hardened Faster-Whisper ASR + 3-Tier QC (GOLD / SILVER / REJECT) + Schema v2.0 Manifest
                    ├─► SBV2 Export (raw/ + esd.list + dedup + yomi check) ─► Kaggle GPU Fine-Tuning
                    └─► 5-Axis TTS Benchmark (CER, WavLM SIM, UTMOSv2/Audiobox, Prosody/DSP, RTF + Blind A/B)
```

---

## Documentation

| Document | Scope |
| :--- | :--- |
| [Voice Models & Benchmark Summary](docs/voice_models.md) | Catalog of trained character models (`kurisu`, `mikoto`, `haruhi`), dataset specs, 5-axis TTS metrics, and inference snippet. |
| [New Character Onboarding Guide](docs/new_character_guide.md) | Step-by-step guide: raw audio → profile → mining → validation → SBV2 export → Kaggle GPU training. |
| [TTS Benchmark Guide](docs/tts_benchmark.md) | Building held-out/authored suites, synthesizing checkpoints, paired bootstrap comparison, Blind A/B, and history dashboard. |
| [Notebook Quick Reference](notebook/README.md) | 3-step SBV2 export and Kaggle kernel reference. |
| [Phase 2 Slicing Report](reports/benchmarks/benchmark_report.md) | Full 3.42-hour slicing benchmark tables and charts ([slice.pdf](docs/slice.pdf), [introduction.pdf](docs/introduction.pdf)). |

---

## Project Layout

```text
voice/
├── configs/
│   ├── default_config.json                 # Base thresholds, loudness, ASR, QC, and speaker-verify defaults
│   ├── profiles/                           # Character profile templates (*.json private profiles gitignored)
│   └── tts_benchmark/                      # 100-prompt authored Japanese evaluation suites per character
├── docs/                                   # Guides, voice model catalog, and Phase 1–2 PDF papers
├── modules/
│   ├── audio/                              # Peak, EBU R128, group_ebu_r128, raised-cosine fade, edge & SNR/BGM DSP
│   ├── slicers/                            # Strategy Pattern slicers (energy, silero, webrtc, whisper, hybrid)
│   ├── enrichment/                         # Hardened Whisper ASR, speaker purity, text norm, 3-tier QC, packager
│   ├── tagging/                            # Pure-DSP prosody extraction & optional legacy emotion tagger
│   └── evaluation/                         # Phase 2 slicing benchmark, enrichment audit, and 5-axis TTS benchmark
├── notebook/                               # Generic SBV2 exporter, Kaggle GPU training notebook & metadata template
├── reports/benchmarks/                     # Phase 2 slicing benchmark summary & charts
├── scripts/
│   ├── voice_dataset_miner.py              # End-to-end slicing, SNR, speaker purity, ASR, QC, and manifest pipeline
│   ├── check_sbv2_compat.py                # Dataset & SBV2 export validator (incl. optional Japanese yomi check)
│   ├── verify_boundaries.py                # Slice edge audit (phoneme clipping / TOO_SHORT / clicks)
│   ├── run_tts_benchmark.py                # TTS suite builder, SBV2 synthesis, 5-axis eval, Blind A/B, history
│   ├── run_benchmark.py                    # Multi-slicer Phase 2 benchmark runner
│   └── run_enrichment_audit.py             # Enrichment & QC audit report generator
└── tests/                                  # Unit & integration test suite (unittest)
```

---

## Quick Start

### 1. Environment Setup
```bash
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt

# Optional: TTS benchmark dependencies
uv pip install -r requirements-tts-benchmark.txt
# Optional: UTMOSv2 & Audiobox naturalness scorers (install matching torch/torchaudio/torchvision first)
uv pip install -r requirements-tts-naturalness.txt
```
*(NVIDIA CUDA runtime libraries are dynamically preloaded on Linux via `modules/cuda_utils.py`.)*

### 2. Create a Profile & Mine Dataset
```bash
cp configs/profiles/sbv2_character.example.json configs/profiles/<character_id>.json
# Place raw audio in datasets/raw_<character_id>/ and update speaker/paths fields.

# 60-second dry run (writes to datasets/processed/.preview/energy/<character_id>/)
.venv/bin/python scripts/voice_dataset_miner.py --profile <character_id> --slicer energy --sample-seconds 60

# Full run (writes to datasets/processed/energy/<character_id>/)
.venv/bin/python scripts/voice_dataset_miner.py --profile <character_id> --slicer energy
```

Common pipeline options:
```bash
# Source-level group EBU R128 (-23 LUFS, preserves whisper-to-shout dynamic range)
.venv/bin/python scripts/voice_dataset_miner.py --profile <character_id> --norm-method group_ebu_r128

# Neural speaker purity check before Whisper ASR (skips mismatched speakers; embeddings SHA-256 cached)
.venv/bin/python scripts/voice_dataset_miner.py --profile <character_id> --speaker-verify --speaker-ref path/to/ref.wav

# Recompute prosody/QC/exports on CPU from SHA-256 cached ASR (no GPU/Whisper needed)
.venv/bin/python scripts/voice_dataset_miner.py --profile <character_id> --retag-only
```

### 3. Validate, Export to SBV2 & Train
```bash
.venv/bin/python scripts/verify_boundaries.py --slices-dir datasets/processed/energy/<character_id>/slices
.venv/bin/python scripts/check_sbv2_compat.py --dataset-dir datasets/processed/energy --profile <character_id> --check-yomi

.venv/bin/python notebook/export_sbv2_dataset.py \
  --dataset-dir datasets/processed/energy/<character_id> \
  --output-dir datasets/exports/sbv2_<character_id> \
  --speaker <SpeakerName> --tier gold --zip

.venv/bin/python scripts/check_sbv2_compat.py --dataset-dir datasets/exports/sbv2_<character_id> --check-yomi
```
Add `--overwrite` to replace an existing export directory/ZIP (SHA-256 integrity checks abort on modified audio). For Kaggle GPU fine-tuning, follow [docs/new_character_guide.md](docs/new_character_guide.md).

### 4. Benchmark TTS Checkpoints
```bash
.venv/bin/python scripts/run_tts_benchmark.py synthesize \
  --suite reports/tts_suites/<character_id>/eval_suite.jsonl \
  --checkpoint datasets/exports/kaggle_model_<character_id>/<checkpoint>.safetensors \
  --output-dir reports/tts_benchmarks/<character_id>/run_1

.venv/bin/python scripts/run_tts_benchmark.py evaluate \
  --suite reports/tts_suites/<character_id>/eval_suite.jsonl \
  --centroid-manifest reports/tts_suites/<character_id>/centroid_manifest.json \
  --model run_1=reports/tts_benchmarks/<character_id>/run_1 \
  --enable-utmosv2 --enable-audiobox --naturalness-per-bucket 2 \
  --output-dir reports/tts_benchmarks/<character_id>/evaluation
```
See [docs/tts_benchmark.md](docs/tts_benchmark.md) for paired comparisons, Blind A/B sheets, and history dashboards, and [docs/voice_models.md](docs/voice_models.md) for current character results.

---

## Pipeline Status

| Layer | Status | Capabilities |
| :--- | :---: | :--- |
| **Data Engine (Phases 1–3)** | **Complete** | 5 slicers (`energy` default), Peak / EBU R128 / `group_ebu_r128`, pure-DSP SNR & BGM telemetry, SHA-256-cached speaker purity (`--speaker-verify`), hardened Faster-Whisper ASR (`--retag-only`), confidence-gated 3-tier QC (`GOLD` / `SILVER` / `REJECT`). |
| **SBV2 Export & Fine-Tuning** | **Complete** | Deduplicated `raw/` + `esd.list` export with SHA-256 verification, `check_sbv2_compat.py --check-yomi`, generic Kaggle T4 training notebook, 3 trained character models ([docs/voice_models.md](docs/voice_models.md)). |
| **TTS Evaluation Harness** | **Complete** | 5-axis benchmark (surface/reading CER, WavLM-SV centroid & margin, UTMOSv2/Audiobox, F0/prosody/clipping DSP, RTF/VRAM), paired bootstrap CIs, Blind A/B HTML, and history index. |

---

## Slicer Selection Summary (Phase 2)

Benchmarked on 3.42 hours (12,301 s) of continuous dialogue ([full report & charts](reports/benchmarks/benchmark_report.md), [whitepaper](docs/slice.pdf)):

| Slicer | Mechanism | CBR (Clean+Safe) | Golden [2–10 s] | RTF | Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`energy`** | RMS hysteresis (`-38 dB`) + zero-crossing + 5 ms fade | **99.3%** | **95.6%** | 0.00138 | **Default** for clean dialogue TTS |
| **`silero`** | Neural LSTM VAD | 97.5% | 89.8% | 0.01966 | Unvoiced-consonant / low-SNR fallback |
| **`webrtc`** | Sub-band GMM VAD (16 kHz) | 88.8% | 88.0% | **0.00107** | Fastest CPU baseline |
| **`hybrid`** | Whisper macro-clauses + DSP energy-dip snap | 88.1% | 92.9% | 0.02592 | Semantic clause option |
| **`whisper`** | Faster-Whisper word timestamps | 78.4% | 94.6% | 0.02970 | Semantic baseline |

---

## Verification & Tests

```bash
# Full unit & integration test suite
.venv/bin/python -m unittest discover -s tests -p "test_*.py"

# Multi-slicer Phase 2 benchmark
.venv/bin/python scripts/run_benchmark.py --slicers energy silero webrtc whisper hybrid
```
