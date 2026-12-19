# Kaggle Fine-tuning — Style-BERT-VITS2 (JP-Extra)

This directory keeps dataset export and Kaggle GPU fine-tuning decoupled from the core data engine.

For the full end-to-end onboarding guide (raw audio to downloaded weights), see [docs/new_character_guide.md](../docs/new_character_guide.md).

## Quick Start (3 Steps)

1. **Export a clean dataset to `raw/` + `esd.list` (with exact-text deduplication and `dataset-metadata.json`):**
   ```bash
   .venv/bin/python notebook/export_sbv2_dataset.py \
     --dataset-dir datasets/processed/energy/<character_id> \
     --output-dir datasets/exports/sbv2_<character_id> \
     --speaker <SpeakerName> \
     --tier gold \
     --kaggle-dataset-id <kaggle_username>/<character_id>-sbv2-gold \
     --zip
   ```
2. **Upload the dataset to Kaggle (private):**
   ```bash
   kaggle datasets create -p datasets/exports/sbv2_<character_id> --dir-mode zip
   ```
3. **Copy [kernel-metadata.example.json](kernel-metadata.example.json) and [train_style_bert_vits2_kaggle.ipynb](train_style_bert_vits2_kaggle.ipynb) into a dedicated directory (e.g., `datasets/exports/kaggle_kernel_<character_id>/`), update `MODEL_NAME` and dataset metadata, then push to Kaggle GPU:**
   ```bash
   kaggle kernels push -p datasets/exports/kaggle_kernel_<character_id> --accelerator NvidiaTeslaT4
   ```

Final weights (`*.safetensors`, `config.json`, `style_vectors.npy`) and smoke-test WAVs are saved to `/kaggle/working/`. To auto-upload to Hugging Face Hub, add a Kaggle Secret named `HF_TOKEN` (Write token) and set `HF_REPO_ID` in Cell 1.
