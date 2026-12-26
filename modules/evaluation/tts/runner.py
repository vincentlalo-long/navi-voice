"""5-Axis TTS Benchmark Runner: Intelligibility, Speaker SIM, Naturalness, Prosody/DSP, and Efficiency."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .audio_metrics import (
    NaturalnessScorer,
    SpeakerSimilarityScorer,
    compute_prosody_alignment,
    cosine_similarity,
    evaluate_audio_dsp,
)
from .suite import load_eval_suite
from .paired import compare_models
from modules.enrichment.schema import compute_file_sha256
from .text_metrics import (
    CachedEvalTranscriber,
    compute_intelligibility_metrics,
    is_pyopenjtalk_available,
)


@dataclass
class ModelEvalSpec:
    """Descriptor for one TTS model's generated outputs on an eval suite."""

    name: str
    output_dir: Optional[Path] = None
    outputs_jsonl: Optional[Path] = None
    timing_jsonl: Optional[Path] = None
    checkpoint_mb: Optional[float] = None


def _safe_mean(values: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]
    return round(float(np.mean(clean)), 6) if clean else None


def _safe_median(values: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]
    return round(float(np.median(clean)), 6) if clean else None


def _safe_percentile(values: Sequence[Optional[float]], q: float) -> Optional[float]:
    clean = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]
    return round(float(np.percentile(clean, q)), 6) if clean else None


def _load_jsonl_by_utt_id(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if path is None or not path.is_file():
        return {}
    mapping: Dict[str, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if isinstance(row, dict) and row.get("utt_id"):
            mapping[str(row["utt_id"])] = row
    return mapping


def _resolve_model_utterance(
    spec: ModelEvalSpec,
    utt_id: str,
    outputs_map: Dict[str, Dict[str, Any]],
    timing_map: Dict[str, Dict[str, Any]],
) -> Tuple[Optional[Path], Dict[str, Any]]:
    meta: Dict[str, Any] = {}
    if utt_id in timing_map:
        meta.update(timing_map[utt_id])
    if utt_id in outputs_map:
        meta.update(outputs_map[utt_id])

    wav_field = meta.get("wav_path") or meta.get("audio_path") or meta.get("audio")
    if isinstance(wav_field, str) and wav_field.strip():
        cand = Path(wav_field)
        if not cand.is_absolute() and spec.outputs_jsonl is not None:
            cand = (spec.outputs_jsonl.parent / cand).resolve()
        if cand.is_file():
            return cand, meta

    if spec.output_dir is not None and spec.output_dir.is_dir():
        for ext in (".wav", ".flac"):
            cand = spec.output_dir / f"{utt_id}{ext}"
            if cand.is_file():
                return cand, meta
    return None, meta


def _row_has_clipping(row: Dict[str, Any]) -> bool:
    """Return True when a benchmark row exhibits true digital clipping (with legacy fallback)."""
    has_clipping = row.get("has_clipping")
    if isinstance(has_clipping, bool):
        return has_clipping
    rate = row.get("clipping_rate")
    return isinstance(rate, (int, float)) and not isinstance(rate, bool) and rate >= 0.001


def _aggregate_item_rows(
    rows: List[Dict[str, Any]],
    *,
    checkpoint_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """Aggregate per-utterance benchmark telemetry into corpus-level summary metrics."""
    present = [r for r in rows if r.get("wav_found")]
    total_expected = len(rows)
    n_present = len(present)

    cer_edits = sum(int(r["cer_edits"]) for r in present if r.get("cer_edits") is not None)
    cer_ref_len = sum(int(r["cer_ref_len"]) for r in present if r.get("cer_ref_len") is not None)
    cer_surface_micro = round(cer_edits / cer_ref_len, 6) if cer_ref_len > 0 else None

    read_edits = sum(int(r["reading_edits"]) for r in present if r.get("reading_edits") is not None)
    read_ref_len = sum(
        int(r["reading_ref_len"]) for r in present if r.get("reading_ref_len") is not None
    )
    cer_reading_micro = round(read_edits / read_ref_len, 6) if read_ref_len > 0 else None

    wer_edits = sum(int(r["wer_edits"]) for r in present if r.get("wer_edits") is not None)
    wer_ref_len = sum(int(r["wer_ref_len"]) for r in present if r.get("wer_ref_len") is not None)
    wer_micro = round(wer_edits / wer_ref_len, 6) if wer_ref_len > 0 else None

    asr_scored = [r for r in present if r.get("cer_surface") is not None or r.get("wer") is not None]
    fail_count = sum(1 for r in asr_scored if r.get("catastrophic_failure") is True)
    fail_rate = round(fail_count / len(asr_scored), 6) if asr_scored else None

    clean_boundary_count = sum(1 for r in present if r.get("clean_boundary") is True)
    clean_boundary_pct = round(100.0 * clean_boundary_count / n_present, 2) if n_present else None
    clipping_count = sum(1 for r in present if _row_has_clipping(r))
    clipping_pct = round(100.0 * clipping_count / n_present, 2) if n_present else None

    rtfs: List[Optional[float]] = []
    ttfas: List[Optional[float]] = []
    vrams: List[Optional[float]] = []
    for r in present:
        dur = r.get("duration_sec")
        synth_sec = r.get("synth_sec")
        if r.get("rtf") is not None:
            rtfs.append(float(r["rtf"]))
        elif (
            isinstance(synth_sec, (int, float))
            and isinstance(dur, (int, float))
            and dur > 1e-4
        ):
            rtfs.append(float(synth_sec) / float(dur))
        if isinstance(r.get("ttfa_ms"), (int, float)):
            ttfas.append(float(r["ttfa_ms"]))
        if isinstance(r.get("peak_vram_mb"), (int, float)):
            vrams.append(float(r["peak_vram_mb"]))

    return {
        "n_expected": total_expected,
        "n_evaluated": n_present,
        "missing_count": total_expected - n_present,
        "missing_rate": (total_expected - n_present) / total_expected if total_expected else None,
        "speaker_margin_mean": _safe_mean([r.get("speaker_margin") for r in present]),
        "cer_surface_micro": cer_surface_micro,
        "cer_surface_macro": _safe_mean([r.get("cer_surface") for r in present]),
        "cer_reading_micro": cer_reading_micro,
        "cer_reading_macro": _safe_mean([r.get("cer_reading") for r in present]),
        "wer_micro": wer_micro,
        "fail_rate_gt50": fail_rate,
        "sim_ref_mean": _safe_mean([r.get("sim_ref") for r in present]),
        "sim_centroid_mean": _safe_mean([r.get("sim_centroid") for r in present]),
        "utmosv2_mean": _safe_mean([r.get("utmosv2") for r in present]),
        "audiobox_pq_mean": _safe_mean([r.get("audiobox_pq") for r in present]),
        "audiobox_pc_mean": _safe_mean([r.get("audiobox_pc") for r in present]),
        "audiobox_ce_mean": _safe_mean([r.get("audiobox_ce") for r in present]),
        "audiobox_cu_mean": _safe_mean([r.get("audiobox_cu") for r in present]),
        "f0_median_hz_mean": _safe_mean([r.get("f0_median_hz") for r in present]),
        "f0_iqr_st_mean": _safe_mean([r.get("f0_iqr_st") for r in present]),
        "delta_f0_st_abs_mean": _safe_mean(
            [abs(r["delta_f0_st"]) for r in present if isinstance(r.get("delta_f0_st"), (int, float))]
        ),
        "f0_iqr_ratio_mean": _safe_mean([r.get("f0_iqr_ratio") for r in present]),
        "duration_ratio_mean": _safe_mean([r.get("duration_ratio") for r in present]),
        "energy_std_db_mean": _safe_mean([r.get("energy_std_db") for r in present]),
        "internal_pause_fraction_mean": _safe_mean([r.get("internal_pause_fraction") for r in present]),
        "clean_boundary_pct": clean_boundary_pct,
        "clipping_pct": clipping_pct,
        "rtf_median": _safe_median(rtfs),
        "rtf_p95": _safe_percentile(rtfs, 95.0),
        "ttfa_ms_median": _safe_median(ttfas),
        "ttfa_ms_p95": _safe_percentile(ttfas, 95.0),
        "peak_vram_mb_max": round(max(vrams), 2) if vrams else None,
        "checkpoint_mb": checkpoint_mb,
    }


def _evaluate_wav_batch(
    model_name: str,
    suite: List[Dict[str, Any]],
    wav_resolver: Any,
    *,
    gt_dsp_by_utt: Dict[str, Dict[str, Any]],
    centroid_embedding: Optional[np.ndarray],
    transcriber: Optional[CachedEvalTranscriber],
    sim_scorer: SpeakerSimilarityScorer,
    nat_scorer: NaturalnessScorer,
    f0_min_hz: float,
    f0_max_hz: float,
    checkpoint_mb: Optional[float] = None,
    other_centroids: Optional[Dict[str, np.ndarray]] = None,
    naturalness_ids: Optional[set[str]] = None,
) -> Dict[str, Any]:
    per_utt: List[Dict[str, Any]] = []
    ref_emb_cache: Dict[str, Optional[np.ndarray]] = {}

    for item in suite:
        utt_id = str(item["utt_id"])
        bucket = str(item.get("bucket") or "default")
        text = str(item.get("text") or "")
        lang = str(item.get("language") or "ja")
        wav_path, timing_meta = wav_resolver(item)

        row: Dict[str, Any] = {
            "utt_id": utt_id,
            "bucket": bucket,
            "transcript_source": item.get("transcript_source"),
            "synthesis_error": timing_meta.get("error"),
            "expected_delivery": item.get("expected_delivery"),
            "language": lang,
            "ref_text_target": text,
            "wav_path": str(wav_path) if wav_path is not None else None,
            "wav_found": wav_path is not None and wav_path.is_file(),
        }
        if not row["wav_found"]:
            per_utt.append(row)
            continue

        assert wav_path is not None
        try:
            dsp = evaluate_audio_dsp(wav_path, f0_min_hz=f0_min_hz, f0_max_hz=f0_max_hz)
            if dsp["duration_sec"] <= 0:
                raise ValueError("Empty audio")
        except (OSError, RuntimeError, ValueError) as exc:
            row.update(wav_found=False, synthesis_error=str(exc))
            per_utt.append(row)
            continue
        row.update(dsp)
        row.update(compute_prosody_alignment(dsp, gt_dsp_by_utt.get(utt_id)))

        # System telemetry if provided
        for k in ("synth_sec", "rtf", "ttfa_ms", "peak_vram_mb"):
            if k in timing_meta and timing_meta[k] is not None:
                row[k] = float(timing_meta[k])

        # Axis 1: Intelligibility via cached ASR
        if transcriber is not None:
            asr_diag = transcriber.transcribe(
                wav_path,
                duration_sec=float(dsp["duration_sec"]),
                language=lang,
            )
            hyp_text = str(asr_diag.get("canonical_text") or asr_diag.get("raw_text") or "")
            intel = compute_intelligibility_metrics(text, hyp_text, language=lang)
            row["asr_hypothesis"] = hyp_text
            row["asr_avg_logprob"] = asr_diag.get("avg_logprob")
            row.update(intel)

        # Axis 2: Speaker Similarity
        if sim_scorer.available:
            gen_emb = sim_scorer.extract_embedding(wav_path)
            row["sim_centroid"] = cosine_similarity(gen_emb, centroid_embedding)
            rivals = {name: cosine_similarity(gen_emb, vector)
                      for name, vector in (other_centroids or {}).items()}
            rivals = {name: score for name, score in rivals.items() if score is not None}
            if rivals and row["sim_centroid"] is not None:
                row["sim_other_characters"] = rivals
                row["speaker_margin"] = row["sim_centroid"] - max(rivals.values())
            ref_wav_str = item.get("ref_wav")
            if isinstance(ref_wav_str, str) and ref_wav_str.strip():
                if ref_wav_str not in ref_emb_cache:
                    rp = Path(ref_wav_str)
                    ref_emb_cache[ref_wav_str] = (
                        sim_scorer.extract_embedding(rp) if rp.is_file() else None
                    )
                row["sim_ref"] = cosine_similarity(gen_emb, ref_emb_cache[ref_wav_str])
            else:
                row["sim_ref"] = None

        # Axis 3: Naturalness & Aesthetics
        if naturalness_ids is None or utt_id in naturalness_ids:
            row.update(nat_scorer.score_file(wav_path))
        per_utt.append(row)

    # Group per-bucket summaries
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for row in per_utt:
        buckets.setdefault(str(row["bucket"]), []).append(row)

    return {
        "model": model_name,
        "overall": _aggregate_item_rows(per_utt, checkpoint_mb=checkpoint_mb),
        "by_bucket": {
            b_name: _aggregate_item_rows(b_rows, checkpoint_mb=checkpoint_mb)
            for b_name, b_rows in sorted(buckets.items())
        },
        "utterances": per_utt,
    }


def run_tts_benchmark(
    suite_path: Path,
    model_specs: Sequence[ModelEvalSpec],
    *,
    centroid_wavs: Optional[Sequence[Path]] = None,
    other_centroid_wavs: Optional[Dict[str, Sequence[Path]]] = None,
    seed: int = 42,
    skip_asr: bool = False,
    asr_model_size: str = "large-v3",
    asr_device: str = "cuda",
    asr_compute_type: str = "float16",
    asr_cache_path: Optional[Path] = None,
    sim_backend: str = "auto",
    sim_model_id: Optional[str] = None,
    enable_utmosv2: bool = False,
    enable_audiobox: bool = False,
    naturalness_per_bucket: Optional[int] = None,
    f0_min_hz: float = 75.0,
    f0_max_hz: float = 550.0,
    transcriber: Optional[CachedEvalTranscriber] = None,
    sim_scorer: Optional[SpeakerSimilarityScorer] = None,
    nat_scorer: Optional[NaturalnessScorer] = None,
) -> Dict[str, Any]:
    """Run the 5-axis TTS evaluation benchmark across ground-truth + candidate models."""
    suite = load_eval_suite(suite_path)
    if not suite:
        raise ValueError(f"Eval suite at {suite_path} is empty.")

    ids = [row["utt_id"] for row in suite]
    if len(ids) != len(set(ids)) or len({spec.name for spec in model_specs}) != len(model_specs):
        raise ValueError("Suite IDs and model names must be unique")
    suite_digest = compute_file_sha256(suite_path)
    naturalness_ids = None
    if naturalness_per_bucket is not None:
        if naturalness_per_bucket < 1:
            raise ValueError("Naturalness sample size must be positive")
        buckets: Dict[str, list[str]] = {}
        for item in suite:
            buckets.setdefault(str(item.get("bucket") or "default"), []).append(item["utt_id"])
        rng = np.random.default_rng(seed)
        naturalness_ids = {
            str(uid) for ids_in_bucket in buckets.values()
            for uid in rng.choice(sorted(ids_in_bucket), min(naturalness_per_bucket, len(ids_in_bucket)), replace=False)
        }

    owns_transcriber = False
    if transcriber is None and not skip_asr:
        transcriber = CachedEvalTranscriber(
            model_size=asr_model_size,
            device=asr_device,
            compute_type=asr_compute_type,
            cache_path=asr_cache_path,
        )
        owns_transcriber = True

    owns_sim = False
    if sim_scorer is None:
        sim_scorer = SpeakerSimilarityScorer(
            backend=sim_backend,
            model_id=sim_model_id,
            device=asr_device,
        )
        owns_sim = True

    owns_nat = False
    if nat_scorer is None:
        nat_scorer = NaturalnessScorer(
            enable_utmosv2=enable_utmosv2,
            enable_audiobox=enable_audiobox,
            device=asr_device,
        )
        owns_nat = True

    try:
        # 1. Precompute Ground-Truth DSP for prosody alignment
        gt_dsp_by_utt: Dict[str, Dict[str, Any]] = {}
        gt_wav_paths: List[Path] = []
        for item in suite:
            gt_raw = item.get("gt_wav")
            if isinstance(gt_raw, str) and gt_raw.strip():
                p = Path(gt_raw)
                if p.is_file():
                    gt_dsp_by_utt[str(item["utt_id"])] = evaluate_audio_dsp(
                        p, f0_min_hz=f0_min_hz, f0_max_hz=f0_max_hz
                    )
                    gt_wav_paths.append(p)

        # 2. Compute speaker centroid & leave-one-out Human Ceiling
        resolved_centroid_wavs = [Path(p) for p in (centroid_wavs or []) if Path(p).is_file()]
        centroid_emb = sim_scorer.compute_centroid(resolved_centroid_wavs)
        human_sim_ceiling = sim_scorer.compute_leave_one_out_ceiling(resolved_centroid_wavs)
        other_centroids = {}
        for name, paths in (other_centroid_wavs or {}).items():
            embedding = sim_scorer.compute_centroid(paths)
            if embedding is not None:
                other_centroids[name] = embedding

        # 3. Evaluate Ground-Truth baseline (Human Ceiling on CER / Naturalness / DSP)
        ground_truth_result: Optional[Dict[str, Any]] = None
        if gt_wav_paths:
            gt_suite = [item for item in suite if str(item["utt_id"]) in gt_dsp_by_utt]
            ground_truth_result = _evaluate_wav_batch(
                "__ground_truth__",
                gt_suite,
                lambda item: (Path(str(item["gt_wav"])), {}),
                gt_dsp_by_utt=gt_dsp_by_utt,
                centroid_embedding=centroid_emb,
                transcriber=transcriber,
                sim_scorer=sim_scorer,
                nat_scorer=nat_scorer,
                f0_min_hz=f0_min_hz,
                f0_max_hz=f0_max_hz,
                other_centroids=other_centroids,
                naturalness_ids=naturalness_ids,
            )

        # 4. Evaluate each candidate model
        model_results: List[Dict[str, Any]] = []
        for spec in model_specs:
            model_dir = spec.output_dir or (spec.outputs_jsonl.parent if spec.outputs_jsonl else None)
            metadata_path = model_dir / "synthesis.json" if model_dir is not None else None
            synthesis = json.loads(metadata_path.read_text()) if metadata_path and metadata_path.is_file() else {}
            if synthesis and synthesis.get("suite_sha256") != suite_digest:
                raise ValueError(f"{spec.name}: generated against a different suite")
            outputs_map = _load_jsonl_by_utt_id(spec.outputs_jsonl)
            timing_map = _load_jsonl_by_utt_id(spec.timing_jsonl)
            res = _evaluate_wav_batch(
                spec.name,
                suite,
                lambda item, s=spec, om=outputs_map, tm=timing_map: _resolve_model_utterance(
                    s, str(item["utt_id"]), om, tm
                ),
                gt_dsp_by_utt=gt_dsp_by_utt,
                centroid_embedding=centroid_emb,
                transcriber=transcriber,
                sim_scorer=sim_scorer,
                nat_scorer=nat_scorer,
                f0_min_hz=f0_min_hz,
                f0_max_hz=f0_max_hz,
                checkpoint_mb=spec.checkpoint_mb if spec.checkpoint_mb is not None else synthesis.get("checkpoint_mb"),
                other_centroids=other_centroids,
                naturalness_ids=naturalness_ids,
            )
            # Attach gap vs Human Ceiling when both exist
            if (
                human_sim_ceiling is not None
                and isinstance(res["overall"].get("sim_centroid_mean"), (int, float))
            ):
                res["overall"]["sim_gap_vs_human"] = round(
                    float(res["overall"]["sim_centroid_mean"]) - float(human_sim_ceiling),
                    6,
                )
            else:
                res["overall"]["sim_gap_vs_human"] = None
            res["synthesis"] = synthesis
            model_results.append(res)

        if transcriber is not None:
            transcriber.save_cache()

        return {
            "suite_path": str(suite_path),
            "suite_size": len(suite),
            "suite_sha256": suite_digest,
            "unreviewed_transcripts": sum(row.get("transcript_source") == "unreviewed_asr" for row in suite),
            "other_centroids": list(other_centroids),
            "naturalness_sample_ids": sorted(naturalness_ids) if naturalness_ids is not None else None,
            "paired_comparisons": compare_models(model_results, seed),
            "centroid_wav_count": len(resolved_centroid_wavs),
            "centroid_leave_one_out_similarity": human_sim_ceiling,
            "human_sim_ceiling": human_sim_ceiling,
            "backends": {
                "asr": {
                    "enabled": transcriber is not None,
                    "model_size": asr_model_size if transcriber is not None else None,
                    "compute_type": asr_compute_type if transcriber is not None else None,
                    "device": asr_device if transcriber is not None else None,
                    "reading_backend": (
                        "pyopenjtalk" if is_pyopenjtalk_available() else "hiragana_to_katakana_fallback"
                    ),
                },
                "speaker_sim": {
                    "available": sim_scorer.available,
                    "backend": sim_scorer.backend_name,
                    "model_id": sim_scorer.model_id,
                    "reason": sim_scorer.unavailable_reason,
                },
                "utmosv2": {
                    "available": nat_scorer.utmos_available,
                    "n_scored": sum(u.get("utmosv2") is not None for m in model_results for u in m["utterances"]),
                    "reason": nat_scorer.utmos_reason,
                },
                "audiobox_aesthetics": {
                    "available": nat_scorer.audiobox_available,
                    "n_scored": sum(u.get("audiobox_pq") is not None for m in model_results for u in m["utterances"]),
                    "reason": nat_scorer.audiobox_reason,
                },
            },
            "ground_truth": ground_truth_result,
            "models": model_results,
        }
    finally:
        if owns_transcriber and transcriber is not None:
            try:
                transcriber.save_cache()
            finally:
                transcriber.release()
        if owns_sim and sim_scorer is not None:
            sim_scorer.release()
        if owns_nat and nat_scorer is not None:
            nat_scorer.release()
