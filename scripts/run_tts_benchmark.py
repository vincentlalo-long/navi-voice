#!/usr/bin/env python3
"""CLI for building leakage-safe TTS eval suites and running 5-axis voice model benchmarks.

Examples:
  # 1. Build a held-out or authored eval suite + speaker centroid manifest from a mined character dataset
  .venv/bin/python scripts/run_tts_benchmark.py build-suite \
      --processed-dir datasets/processed/energy/kurisu \
      --output-dir reports/tts_suites/kurisu \
      --n-in-domain 30 --n-centroid 30

  # 2. Evaluate 1+ TTS models against the suite (and automatically compute Ground-Truth ceiling)
  .venv/bin/python scripts/run_tts_benchmark.py evaluate \
      --suite reports/tts_suites/kurisu/eval_suite.jsonl \
      --centroid-manifest reports/tts_suites/kurisu/centroid_manifest.json \
      --model sbv2_kurisu=outputs/sbv2_kurisu \
      --model qwen3_zeroshot=outputs/qwen3_kurisu \
      --output-dir reports/tts_benchmarks/kurisu
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
VOICE_ROOT = SCRIPT_DIR.parent
if str(VOICE_ROOT) not in sys.path:
    sys.path.insert(0, str(VOICE_ROOT))

from modules.evaluation.tts import (
    ModelEvalSpec,
    build_eval_suite_from_processed,
    run_tts_benchmark,
    write_tts_benchmark_report,
)


def _parse_model_arg(spec_str: str) -> ModelEvalSpec:
    """Parse ``name=path`` (and optional ``,timing=file,ckpt_mb=123``)."""
    if "=" not in spec_str:
        raise argparse.ArgumentTypeError(
            f"Invalid --model '{spec_str}'. Expected 'name=/path/to/wav_dir_or_jsonl'."
        )
    parts = spec_str.split(",")
    name, raw_target = parts[0].split("=", 1)
    name = name.strip()
    target = Path(raw_target.strip()).expanduser()
    if not name:
        raise argparse.ArgumentTypeError(f"Empty model name in '{spec_str}'.")

    timing_jsonl: Optional[Path] = None
    checkpoint_mb: Optional[float] = None
    for extra in parts[1:]:
        if "=" not in extra:
            continue
        k, v = extra.split("=", 1)
        k = k.strip().lower()
        v = v.strip()
        if k == "timing":
            timing_jsonl = Path(v).expanduser()
        elif k == "ckpt_mb":
            checkpoint_mb = float(v)

    if target.suffix.lower() in (".jsonl", ".json") and target.is_file():
        return ModelEvalSpec(
            name=name,
            outputs_jsonl=target,
            timing_jsonl=timing_jsonl,
            checkpoint_mb=checkpoint_mb,
        )

    auto_timing = timing_jsonl
    if auto_timing is None and (target / "timing.jsonl").is_file():
        auto_timing = target / "timing.jsonl"
    auto_outputs = target / "outputs.jsonl" if (target / "outputs.jsonl").is_file() else None
    return ModelEvalSpec(
        name=name,
        output_dir=target,
        outputs_jsonl=auto_outputs,
        timing_jsonl=auto_timing,
        checkpoint_mb=checkpoint_mb,
    )


def _cmd_build_suite(args: argparse.Namespace) -> int:
    summary = build_eval_suite_from_processed(
        processed_dir=Path(args.processed_dir),
        output_dir=Path(args.output_dir),
        character_id=args.character_id,
        n_in_domain=args.n_in_domain,
        n_centroid=args.n_centroid,
        include_jp_stress=not args.no_jp_stress,
        seed=args.seed,
        default_language=args.language,
        heldout_dir=Path(args.heldout_dir) if args.heldout_dir else None,
        train_lists=tuple(map(Path, args.train_list)),
        prompts_path=Path(args.prompts) if args.prompts else None,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _load_wav_manifest(manifest_path: Path) -> List[Path]:
    """Load WAV paths from centroid_manifest.json or cohort_manifest.json."""
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_items: List[object] = []
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict):
        for key in ("wavs", "centroid_wavs", "clips"):
            val = payload.get(key)
            if isinstance(val, list):
                raw_items = val
                break

    paths: List[Path] = []
    for entry in raw_items:
        raw_p: Optional[str] = None
        if isinstance(entry, str):
            raw_p = entry
        elif isinstance(entry, dict):
            for field in ("wav_path", "path", "audio_path", "audio"):
                if isinstance(entry.get(field), str) and entry[field].strip():
                    raw_p = entry[field]
                    break
        if not raw_p:
            continue
        p = Path(raw_p).expanduser()
        if not p.is_absolute():
            rel = (manifest_path.parent / p).resolve()
            if rel.is_file():
                p = rel
        paths.append(p)
    return paths


def _cmd_evaluate(args: argparse.Namespace) -> int:
    centroid_wavs: List[Path] = []
    if args.centroid_manifest:
        centroid_wavs = _load_wav_manifest(Path(args.centroid_manifest))

    cohort_wavs: List[Path] = []
    if args.cohort_manifest:
        cohort_manifest_path = Path(args.cohort_manifest)
        if not cohort_manifest_path.is_file():
            raise ValueError(f"--cohort-manifest file not found: {cohort_manifest_path}")
        cohort_wavs = [p for p in _load_wav_manifest(cohort_manifest_path) if p.is_file()]
        if not cohort_wavs:
            raise ValueError(
                f"--cohort-manifest '{cohort_manifest_path}' resolved 0 existing WAV files "
                "(expected a JSON list or object with 'wavs', 'centroid_wavs', or 'clips')."
            )

    model_specs = [_parse_model_arg(m) for m in (args.model or [])]
    output_dir = Path(args.output_dir)
    cache_path = (
        Path(args.asr_cache)
        if args.asr_cache
        else output_dir / "asr_eval_cache.json"
    )

    other_centroids = {}
    for entry in args.other_centroid:
        name, manifest = entry.split("=", 1)
        if not name or name in other_centroids:
            raise ValueError("Competitor centroids need unique names")
        other_centroids[name] = _load_wav_manifest(Path(manifest))

    result = run_tts_benchmark(
        suite_path=Path(args.suite),
        model_specs=model_specs,
        centroid_wavs=centroid_wavs,
        other_centroid_wavs=other_centroids,
        cohort_wavs=cohort_wavs if cohort_wavs else None,
        seed=args.seed,
        skip_asr=args.skip_asr,
        asr_model_size=args.asr_model,
        asr_device=args.device,
        asr_compute_type=args.compute_type,
        asr_cache_path=cache_path,
        secondary_asr=args.secondary_asr,
        secondary_asr_model_dir=(
            Path(args.secondary_asr_model_dir)
            if args.secondary_asr_model_dir
            else None
        ),
        sim_backend=args.sim_backend,
        sim_model_id=args.sim_model_id,
        enable_utmosv2=args.enable_utmosv2,
        enable_audiobox=args.enable_audiobox,
        naturalness_per_bucket=args.naturalness_per_bucket,
    )
    artifacts = write_tts_benchmark_report(
        result,
        output_dir=output_dir,
        generate_plots=not args.no_plots,
        generate_blind_ab=not args.no_blind_ab,
        blind_ab_max_pairs=args.blind_ab_pairs,
        blind_ab_seed=args.seed,
        blind_ab_mode=args.blind_ab_mode,
    )
    print(json.dumps({"artifacts": artifacts, "backends": result["backends"]}, indent=2, ensure_ascii=False))
    return 0


def _cmd_synthesize(args: argparse.Namespace) -> int:
    from modules.evaluation.tts.synthesis import synthesize_sbv2

    result = synthesize_sbv2(
        Path(args.suite), Path(args.checkpoint), Path(args.output_dir),
        config=args.config, style_vectors=args.style_vectors, device=args.device,
        seed=args.seed, style=args.style, use_reference=args.use_reference, length=args.length,
    )
    print(json.dumps(result, indent=2))
    return int(result["n_failed"] > 0)


def _cmd_history(args: argparse.Namespace) -> int:
    from modules.evaluation.tts.history import write_history

    print(json.dumps({"model_runs": write_history(Path(args.root), Path(args.output)),
                      "dashboard": args.output}))
    return 0


def _cmd_listening_scores(args: argparse.Namespace) -> int:
    from modules.evaluation.tts.listening import summarize_ratings

    print(json.dumps(summarize_ratings(args.key, args.ratings), indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="5-Axis TTS Benchmark Suite Builder & Evaluator"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-suite", help="Build eval_suite.jsonl and centroid_manifest.json")
    p_build.add_argument("--processed-dir", required=True, help="Processed character dataset dir")
    p_build.add_argument("--output-dir", required=True, help="Output dir for eval suite artifacts")
    p_build.add_argument("--character-id", default=None, help="Character ID prefix (default: folder name)")
    p_build.add_argument("--n-in-domain", type=int, default=30, help="Number of held-out in-domain utterances")
    p_build.add_argument("--n-centroid", type=int, default=30, help="Number of disjoint real clips for speaker centroid")
    p_build.add_argument("--language", default="ja", help="Fallback language code")
    p_build.add_argument("--no-jp-stress", action="store_true", help="Do not append Japanese stress-test buckets")
    p_build.add_argument("--seed", type=int, default=42, help="Random seed")
    p_build.add_argument("--heldout-dir", help="Separately processed real recordings")
    p_build.add_argument("--train-list", action="append", default=[], help="SBV2 esd.list to exclude. Repeat for each training corpus")
    p_build.add_argument("--prompts", help="Authored prompt JSONL, e.g. configs/tts_benchmark/kurisu.jsonl")
    p_build.set_defaults(func=_cmd_build_suite)

    synth = sub.add_parser("synthesize", help="Generate benchmark outputs from an SBV2 checkpoint")
    synth.add_argument("--suite", required=True)
    synth.add_argument("--checkpoint", required=True)
    synth.add_argument("--config", type=Path)
    synth.add_argument("--style-vectors", type=Path)
    synth.add_argument("--output-dir", required=True)
    synth.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    synth.add_argument("--seed", type=int, default=42)
    synth.add_argument("--style", default="Neutral")
    synth.add_argument("--length", type=float, default=1.0)
    synth.add_argument("--use-reference", action="store_true")
    synth.set_defaults(func=_cmd_synthesize)

    p_eval = sub.add_parser("evaluate", help="Run 5-axis evaluation across 0+ models + Ground Truth ceiling")
    p_eval.add_argument("--suite", required=True, help="Path to eval_suite.jsonl")
    p_eval.add_argument("--centroid-manifest", default=None, help="Optional centroid_manifest.json for SIM-centroid")
    p_eval.add_argument(
        "--model",
        action="append",
        default=[],
        help="Model spec: 'name=/path/to/wav_dir[,timing=timing.jsonl,ckpt_mb=150]' (repeatable)",
    )
    p_eval.add_argument("--output-dir", required=True, help="Output directory for report, JSON, PNG, Blind A/B HTML")
    p_eval.add_argument("--skip-asr", action="store_true", help="Skip ASR intelligibility scoring")
    p_eval.add_argument("--asr-model", default="large-v3", help="Faster-Whisper model size for ASR eval")
    p_eval.add_argument("--asr-cache", default=None, help="Path to SHA-256 ASR cache JSON")
    p_eval.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Execution device")
    p_eval.add_argument("--compute-type", default="float16", help="Faster-Whisper compute_type")
    p_eval.add_argument(
        "--speaker-backend",
        "--sim-backend",
        dest="sim_backend",
        default="auto",
        choices=["auto", "wavlm_sv", "redimnet", "speechbrain", "none"],
        help="Speaker similarity backend (degrades gracefully if unavailable)",
    )
    p_eval.add_argument(
        "--speaker-model-id",
        "--sim-model-id",
        dest="sim_model_id",
        default=None,
        help="Override speaker SV model repo/checkpoint (e.g. 'M:ft_mix:vb2+vox2+cnc' for redimnet)",
    )
    p_eval.add_argument(
        "--cohort-manifest",
        default=None,
        help="Optional external cohort manifest JSON (wavs/centroid_wavs/clips) for mean-centering & AS-Norm",
    )
    p_eval.add_argument(
        "--secondary-asr",
        default="none",
        choices=["none", "reazonspeech-k2"],
        help="Optional independent CPU secondary Japanese ASR backend",
    )
    p_eval.add_argument(
        "--secondary-asr-model-dir",
        default=None,
        help="Optional local model directory for --secondary-asr reazonspeech-k2",
    )
    p_eval.add_argument("--enable-utmosv2", action="store_true", help="Enable UTMOSv2 naturalness scoring")
    p_eval.add_argument("--enable-audiobox", action="store_true", help="Enable Meta Audiobox Aesthetics scoring")
    p_eval.add_argument("--naturalness-per-bucket", type=int, help="Use a fixed sample per bucket for optional naturalness scores")
    p_eval.add_argument("--no-plots", action="store_true", help="Skip PNG chart generation")
    p_eval.add_argument("--no-blind-ab", action="store_true", help="Skip Blind A/B HTML generation")
    p_eval.add_argument("--blind-ab-pairs", type=int, default=25, help="Max pairs in blind_ab_test.html")
    p_eval.add_argument("--seed", type=int, default=42, help="Random seed for Blind A/B shuffling")
    p_eval.add_argument("--other-centroid", action="append", default=[], help="Competitor name=centroid_manifest.json")
    p_eval.add_argument("--blind-ab-mode", choices=["auto", "model_vs_model", "model_vs_reference"], default="auto")
    p_eval.set_defaults(func=_cmd_evaluate)

    history = sub.add_parser("history", help="Build a dashboard from saved benchmark runs")
    history.add_argument("--root", required=True)
    history.add_argument("--output", required=True)
    history.set_defaults(func=_cmd_history)

    listening = sub.add_parser("listening-scores", help="Decode and count blind listening votes")
    listening.add_argument("--key", type=Path, required=True)
    listening.add_argument("--ratings", type=Path, action="append", required=True)
    listening.set_defaults(func=_cmd_listening_scores)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
