# TTS voice benchmark

The benchmark evaluates saved WAVs from any TTS backend and can generate WAVs directly from Style-Bert-VITS2 checkpoints. The authored sets in [configs/tts_benchmark](../configs/tts_benchmark) contain 100 Japanese prompts per character, with 90 shared prompts and 10 character-specific prompts. The Kurisu suite also uses recordings from the held-out `datasets/test_raw/kurisu_raw_2.wav`.

## Install

Use the project's virtual environment with PyTorch and Faster-Whisper installed. Install the benchmark extras with `uv pip install --python .venv/bin/python -r requirements-tts-benchmark.txt`. UTMOSv2 and Audiobox are optional. Install matching PyTorch, torchaudio and torchvision builds for your device before installing `requirements-tts-naturalness.txt`. The scorers and Japanese BERT download their model weights on first use.

## Build the suite

Mine recordings held out from all candidates into a separate processed directory using a separate miner profile. For the initial Kurisu suite, 16 windows of 70 seconds were centered evenly across the file. Window filenames encode their starting sample at 44.1 kHz. The current 40 real utterances use ASR transcripts. Listen to the clips, correct their transcripts and mark each checked row's `transcript_source` as `reviewed` before using the results as a release gate.

```bash
.venv/bin/python scripts/run_tts_benchmark.py build-suite \
  --processed-dir datasets/processed/energy/kurisu \
  --heldout-dir datasets/benchmark_holdout/kurisu/processed/energy/kurisu_holdout \
  --train-list datasets/exports/sbv2_kurisu/esd.list \
  --prompts configs/tts_benchmark/kurisu.jsonl --n-in-domain 40 \
  --output-dir reports/tts_suites/kurisu_v2
```

Repeat `--train-list` for every candidate's training export. The builder excludes matches by normalized text and WAV file hash. Re-recordings, re-encoded audio, and paraphrased duplicates require review. Without a dedicated holdout, the builder uses explicitly declared validation rows where present. Without either, it can generate an authored-only suite. Save the final suite and re-use it across models. The real test clips, synthesis reference and centroid clips use distinct WAVs.

## Generate and compare

Run `synthesize` once for each candidate. Use the same suite and device. The checkpoint directory should contain `config.json` and `style_vectors.npy`, or supply their paths explicitly.

```bash
.venv/bin/python scripts/run_tts_benchmark.py synthesize \
  --suite reports/tts_suites/kurisu_v2/eval_suite.jsonl \
  --checkpoint datasets/exports/kaggle_model_kurisu/kurisu_e20_s8340.safetensors \
  --output-dir reports/tts_benchmarks/kurisu_v2/neutral
```

For other backends supply a directory containing `<utt_id>.wav` or an `outputs.jsonl` with `utt_id` and `wav_path`. The SBV2 runner records checkpoint hashes, inference settings, failures, RTF and allocated GPU memory. Its latency covers full-utterance generation after warm-up. TTFA applies when an external streaming backend supplies it.

```bash
.venv/bin/python scripts/run_tts_benchmark.py evaluate \
  --suite reports/tts_suites/kurisu_v2/eval_suite.jsonl \
  --centroid-manifest reports/tts_suites/kurisu_v2/centroid_manifest.json \
  --other-centroid mikoto=reports/tts_suites/mikoto_v2/centroid_manifest.json \
  --other-centroid haruhi=reports/tts_suites/haruhi_v2/centroid_manifest.json \
  --model baseline=reports/tts_benchmarks/kurisu_v2/neutral \
  --model candidate=reports/tts_benchmarks/kurisu_v2/faster \
  --output-dir reports/tts_benchmarks/kurisu_v2/comparison
```

Use `--enable-utmosv2` and `--enable-audiobox` for additional naturalness estimates. Check each backend's status in the report. For a quicker run, `--naturalness-per-bucket 2` picks the same two prompts per bucket for all candidates and records the sampled IDs. `UTMOSv2 Δ` anchors each model against up to 10 real recordings (held-out ground truth when present, else sampled centroid clips).

Optional evaluator upgrades: `--speaker-backend redimnet` selects IDRnD ReDimNet speaker embeddings (with `--cohort-manifest` enabling cohort mean-centering and AS-Norm), `--secondary-asr reazonspeech-k2` adds a CPU-only Japanese ASR cross-check alongside Faster-Whisper, and held-out suites automatically report band-constrained `F0 DTW` pitch contour correlation and semitone RMSE against reference clips. Speaker margin measures similarity to the target centroid minus the highest similarity to the specified comparison characters. Paired deltas and 95% bootstrap intervals report the prompts scored by both models. Missing audio is scored separately across all expected prompts.

## Listening tests and history

With two or more candidates, the default A/B sheet uses model pairs and optionally plays the original clip as a reference. With one candidate, it uses model-versus-original pairs. Select either mode explicitly with `--blind-ab-mode`. Distribute the HTML with its audio folder and keep the answer key private. Each listener can export their ratings as JSON.

```bash
.venv/bin/python scripts/run_tts_benchmark.py listening-scores \
  --key reports/tts_benchmarks/kurisu_v2/comparison/blind_ab_key.json \
  --ratings listener_01.json

.venv/bin/python scripts/run_tts_benchmark.py history \
  --root reports/tts_benchmarks \
  --output reports/tts_benchmarks/index.html
```
