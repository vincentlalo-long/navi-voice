"""TTS Benchmark Report Generator: JSON summary, Markdown tables, PNG chart, and Blind A/B HTML."""

from __future__ import annotations

import html
import json
import platform
import random
import sys
import numpy as np
import soundfile as sf

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100.0:.2f}%" if isinstance(val, (int, float)) else "N/A"


def _fmt_num(val: Optional[float], digits: int = 3) -> str:
    return f"{val:.{digits}f}" if isinstance(val, (int, float)) else "N/A"


def _fmt_delta(val: Optional[float], digits: int = 3) -> str:
    return f"{val:+.{digits}f}" if isinstance(val, (int, float)) else "N/A"


def _fmt_plain_pct(val: Optional[float]) -> str:
    return f"{val:.1f}%" if isinstance(val, (int, float)) else "N/A"


def render_markdown_report(result: Dict[str, Any], meta: Dict[str, Any]) -> str:
    """Render a 5-axis TTS benchmark result dict into Markdown tables."""
    backends = result.get("backends", {})
    asr_info = backends.get("asr", {})
    sec_asr_info = backends.get("secondary_asr", {})
    sim_info = backends.get("speaker_sim", {})
    utmos_info = backends.get("utmosv2", {})
    aes_info = backends.get("audiobox_aesthetics", {})
    ref_baseline = result.get("reference_quality_baseline")

    lines: List[str] = [
        "# TTS Voice Model Benchmark Report",
        "",
        "## Provenance & Active Backends",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| `generated_at_utc` | `{meta['generated_at_utc']}` |",
        f"| `suite_path` | `{result.get('suite_path')}` |",
        f"| `suite_size` | `{result.get('suite_size')}` utterances |",
        f"| `centroid_wav_count` | `{result.get('centroid_wav_count')}` clips |",
    ]
    if result.get("cohort_wav_count"):
        lines.append(f"| `cohort_wav_count` | `{result.get('cohort_wav_count')}` clips |")
    lines.append(
        f"| `asr_backend` | `{'enabled (' + str(asr_info.get('model_size')) + ')' if asr_info.get('enabled') else 'skipped'}` (JP reading: `{asr_info.get('reading_backend')}`) |"
    )
    if sec_asr_info:
        sec_status = (
            f"enabled ({sec_asr_info.get('backend')})"
            if sec_asr_info.get("available")
            else f"unavailable ({sec_asr_info.get('reason')})"
        )
        lines.append(f"| `secondary_asr` | `{sec_status}` |")
    lines.extend([
        f"| `speaker_sim_backend` | `{sim_info.get('backend')}` ({sim_info.get('model_id') or sim_info.get('reason')}) |",
        f"| `utmosv2` | `{'enabled' if utmos_info.get('available') else 'unavailable'}` ({utmos_info.get('reason') or 'ready'}) |",
        f"| `audiobox_aesthetics` | `{'enabled' if aes_info.get('available') else 'unavailable'}` ({aes_info.get('reason') or 'ready'}) |",
    ])
    if isinstance(ref_baseline, dict):
        lines.append(
            f"| `reference_quality_baseline` | `source={ref_baseline.get('source')}` "
            f"(n={ref_baseline.get('n_scored')}, UTMOSv2={_fmt_num(ref_baseline.get('utmosv2_mean'), 3)}, "
            f"PQ={_fmt_num(ref_baseline.get('audiobox_pq_mean'), 2)}, "
            f"CE={_fmt_num(ref_baseline.get('audiobox_ce_mean'), 2)}) |"
        )
    lines.append(f"| `python` | `{meta['python']}` on `{meta['platform']}` |")

    entries: List[Tuple[str, Dict[str, Any]]] = []
    if isinstance(result.get("ground_truth"), dict):
        entries.append(("**Original recordings**", result["ground_truth"]))
    for m in result.get("models", []):
        entries.append((str(m["model"]), m))

    has_sec_asr = any(
        entry["overall"].get("cer_reading_secondary_micro") is not None
        or entry["overall"].get("cer_reading_max_micro") is not None
        for _, entry in entries
    )
    has_asnorm = any(
        entry["overall"].get("sim_centroid_asnorm_mean") is not None
        for _, entry in entries
    )

    sec1_headers = [
        "Model",
        "Eval / Exp",
        "CER Surface ↓",
        "CER Reading (JP) ↓",
    ]
    if has_sec_asr:
        sec1_headers.extend(["CER Read (2nd) ↓", "CER Read (Max) ↓", "ASR Disagree ↓"])
    sec1_headers.extend([
        "Fail >50% ↓",
        "SIM-ref ↑",
        "SIM-centroid ↑",
        "Speaker margin ↑",
    ])
    if has_asnorm:
        sec1_headers.extend(["SIM AS-Norm ↑", "Margin AS-Norm ↑"])
    sec1_headers.extend([
        "UTMOSv2 ↑",
        "UTMOSv2 Δ",
        "Audiobox PQ ↑",
        "Audiobox CE ↑",
    ])

    lines.extend([
        "",
        "---",
        "",
        "## 1. Overall Leaderboard (Axes 1–3)",
        "",
        "| " + " | ".join(sec1_headers) + " |",
        "| :--- | " + " | ".join([":---:"] * (len(sec1_headers) - 1)) + " |",
    ])

    for label, entry in entries:
        ov = entry["overall"]
        row_cells = [
            label,
            f"{ov['n_evaluated']}/{ov['n_expected']}",
            _fmt_pct(ov.get("cer_surface_micro")),
            _fmt_pct(ov.get("cer_reading_micro")),
        ]
        if has_sec_asr:
            row_cells.extend([
                _fmt_pct(ov.get("cer_reading_secondary_micro")),
                _fmt_pct(ov.get("cer_reading_max_micro")),
                _fmt_pct(ov.get("asr_disagreement_rate")),
            ])
        row_cells.extend([
            _fmt_pct(ov.get("fail_rate_gt50")),
            _fmt_num(ov.get("sim_ref_mean"), 3),
            _fmt_num(ov.get("sim_centroid_mean"), 3),
            _fmt_num(ov.get("speaker_margin_mean"), 3),
        ])
        if has_asnorm:
            row_cells.extend([
                _fmt_num(ov.get("sim_centroid_asnorm_mean"), 3),
                _fmt_num(ov.get("speaker_margin_asnorm_mean"), 3),
            ])
        utmos_delta_cell = (
            "ref"
            if label == "**Original recordings**" and ov.get("utmosv2_mean") is not None
            else _fmt_delta(ov.get("utmosv2_delta"), 3)
        )
        row_cells.extend([
            _fmt_num(ov.get("utmosv2_mean"), 3),
            utmos_delta_cell,
            _fmt_num(ov.get("audiobox_pq_mean"), 2),
            _fmt_num(ov.get("audiobox_ce_mean"), 2),
        ])
        lines.append("| " + " | ".join(row_cells) + " |")

    has_dtw = any(
        entry["overall"].get("f0_corr_dtw_mean") is not None
        or entry["overall"].get("f0_rmse_dtw_st_mean") is not None
        for _, entry in entries
    )
    sec2_headers = [
        "Model",
        "F0 Median (Hz)",
        "F0 IQR (st)",
        "|ΔF0| vs GT (st) ↓",
        "F0 IQR Ratio (~1.0)",
    ]
    if has_dtw:
        sec2_headers.extend(["F0 DTW r ↑", "F0 DTW RMSE (st) ↓"])
    sec2_headers.extend(["Dur Ratio (~1.0)", "Boundary Clean % ↑", "Clipping % ↓"])

    lines.extend([
        "",
        "---",
        "",
        "## 2. Prosody & DSP Fidelity (Axis 4)",
        "",
        "| " + " | ".join(sec2_headers) + " |",
        "| :--- | " + " | ".join([":---:"] * (len(sec2_headers) - 1)) + " |",
    ])
    for label, entry in entries:
        ov = entry["overall"]
        row_cells = [
            label,
            _fmt_num(ov.get("f0_median_hz_mean"), 1),
            _fmt_num(ov.get("f0_iqr_st_mean"), 2),
            _fmt_num(ov.get("delta_f0_st_abs_mean"), 2),
            _fmt_num(ov.get("f0_iqr_ratio_mean"), 2),
        ]
        if has_dtw:
            row_cells.extend([
                _fmt_num(ov.get("f0_corr_dtw_mean"), 3),
                _fmt_num(ov.get("f0_rmse_dtw_st_mean"), 2),
            ])
        row_cells.extend([
            _fmt_num(ov.get("duration_ratio_mean"), 2),
            _fmt_plain_pct(ov.get("clean_boundary_pct")),
            _fmt_plain_pct(ov.get("clipping_pct")),
        ])
        lines.append("| " + " | ".join(row_cells) + " |")

    lines.extend([
        "",
        "---",
        "",
        "## 3. System Efficiency (Axis 5)",
        "",
        "| Model | RTF Median ↓ | RTF P95 ↓ | TTFA Median (ms) ↓ | TTFA P95 (ms) ↓ | Peak VRAM (MB) ↓ | Checkpoint (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for m in result.get("models", []):
        ov = m["overall"]
        lines.append(
            f"| {m['model']} | {_fmt_num(ov.get('rtf_median'), 3)} | "
            f"{_fmt_num(ov.get('rtf_p95'), 3)} | "
            f"{_fmt_num(ov.get('ttfa_ms_median'), 1)} | "
            f"{_fmt_num(ov.get('ttfa_ms_p95'), 1)} | "
            f"{_fmt_num(ov.get('peak_vram_mb_max'), 1)} | "
            f"{_fmt_num(ov.get('checkpoint_mb'), 1)} |"
        )

    # Per-bucket breakdown
    all_buckets = sorted({
        b_name
        for _, entry in entries
        for b_name in entry.get("by_bucket", {}).keys()
    })
    if all_buckets:
        lines.extend([
            "",
            "---",
            "",
            "## 4. Per-Bucket Breakdown",
            "",
            "| Bucket | Model | N | CER Surface ↓ | CER Reading ↓ | SIM-centroid ↑ | F0 IQR (st) | Clean % ↑ |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for bucket in all_buckets:
            for label, entry in entries:
                b_ov = entry.get("by_bucket", {}).get(bucket)
                if not b_ov:
                    continue
                lines.append(
                    f"| `{bucket}` | {label} | {b_ov['n_evaluated']}/{b_ov['n_expected']} | "
                    f"{_fmt_pct(b_ov.get('cer_surface_micro'))} | "
                    f"{_fmt_pct(b_ov.get('cer_reading_micro'))} | "
                    f"{_fmt_num(b_ov.get('sim_centroid_mean'), 3)} | "
                    f"{_fmt_num(b_ov.get('f0_iqr_st_mean'), 2)} | "
                    f"{_fmt_plain_pct(b_ov.get('clean_boundary_pct'))} |"
                )

    return "\n".join(lines) + "\n"


def plot_tts_benchmark_png(result: Dict[str, Any], output_path: Path) -> Optional[Path]:
    """Generate a summary comparison PNG chart across evaluated models."""
    models = result.get("models", [])
    if not models:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    labels: List[str] = []
    ovs: List[Dict[str, Any]] = []
    if isinstance(result.get("ground_truth"), dict):
        labels.append("GroundTruth")
        ovs.append(result["ground_truth"]["overall"])
    for m in models:
        labels.append(str(m["model"]))
        ovs.append(m["overall"])

    panels: List[Tuple[str, List[float], str]] = []
    if any(ov.get("cer_surface_micro") is not None for ov in ovs):
        panels.append((
            "CER Surface % (Lower is better)",
            [float(ov.get("cer_surface_micro") or 0.0) * 100.0 for ov in ovs],
            "#d9534f",
        ))
    if any(ov.get("sim_centroid_mean") is not None for ov in ovs):
        panels.append((
            "Speaker SIM-centroid (Higher is better)",
            [float(ov.get("sim_centroid_mean") or 0.0) for ov in ovs],
            "#0275d8",
        ))
    if any(ov.get("utmosv2_mean") is not None for ov in ovs):
        panels.append((
            "UTMOSv2 Naturalness (Higher is better)",
            [float(ov.get("utmosv2_mean") or 0.0) for ov in ovs],
            "#5cb85c",
        ))
    panels.append((
        "F0 IQR Semitones (Expressiveness)",
        [float(ov.get("f0_iqr_st_mean") or 0.0) for ov in ovs],
        "#f0ad4e",
    ))
    panels.append((
        "Boundary Clean % (Higher is better)",
        [float(ov.get("clean_boundary_pct") or 0.0) for ov in ovs],
        "#5bc0de",
    ))

    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 * n_panels, 4.2))
    if n_panels == 1:
        axes = [axes]

    x = list(range(len(labels)))
    for ax, (title, vals, color) in zip(axes, panels):
        bars = ax.bar(x, vals, color=color, alpha=0.88)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _write_listening_audio(directory: Path, index: int, wavs: dict) -> dict:
    """Match active-region RMS while using a shared peak-safe target."""
    clips = {}
    for label, path in wavs.items():
        samples, sr = sf.read(path, dtype="float32", always_2d=True)
        amplitude = np.max(np.abs(samples), axis=1)
        peak = float(amplitude.max())
        active = samples[amplitude > peak * 0.03]
        rms = float(np.sqrt(np.mean(active ** 2))) if len(active) else 0.0
        clips[label] = (samples, sr, rms, peak)
    target = min([0.08] + [0.98 * rms / peak for _, _, rms, peak in clips.values() if peak and rms])
    urls = {}
    for label, (samples, sr, rms, _) in clips.items():
        name = f"{index:03d}_{label}.wav"
        sf.write(directory / name, samples * (target / rms if rms else 1.0), sr, subtype="PCM_16")
        urls[label] = f"{directory.name}/{name}"
    return urls


def generate_blind_ab_html(
    result: Dict[str, Any],
    output_dir: Path,
    *,
    max_pairs: int = 25,
    seed: int = 42,
    mode: str = "auto",
) -> Optional[Tuple[Path, Path]]:
    """Build a self-contained Blind A/B + CMOS local HTML listening sheet + hidden answer key.

    Requires at least 2 evaluated audio sources (e.g. 2 models, or 1 model + Ground Truth).
    """
    sources: List[Tuple[str, Dict[str, Dict[str, Any]]]] = []
    if isinstance(result.get("ground_truth"), dict):
        sources.append((
            "__ground_truth__",
            {
                str(u["utt_id"]): u
                for u in result["ground_truth"].get("utterances", [])
                if u.get("wav_found")
            },
        ))
    for m in result.get("models", []):
        sources.append((
            str(m["model"]),
            {
                str(u["utt_id"]): u
                for u in m.get("utterances", [])
                if u.get("wav_found")
            },
        ))

    if mode == "auto":
        mode = "model_vs_model" if len(result.get("models", [])) > 1 else "model_vs_reference"
    if mode not in {"model_vs_model", "model_vs_reference"}:
        raise ValueError(f"Unknown A/B mode: {mode}")
    gt_rows = sources[0][1] if sources and sources[0][0] == "__ground_truth__" else {}
    if len(sources) < 2:
        return None

    rng = random.Random(seed)
    # Build all valid unordered pairs across shared utterances
    candidate_pairs: List[Tuple[str, str, str, Dict[str, Any], Dict[str, Any]]] = []
    for i in range(len(sources)):
        for j in range(i + 1, len(sources)):
            name_i, map_i = sources[i]
            name_j, map_j = sources[j]
            has_gt = "__ground_truth__" in (name_i, name_j)
            if has_gt != (mode == "model_vs_reference"):
                continue
            shared = sorted(set(map_i.keys()) & set(map_j.keys()))
            for utt_id in shared:
                candidate_pairs.append((utt_id, name_i, name_j, map_i[utt_id], map_j[utt_id]))

    if not candidate_pairs:
        return None

    rng.shuffle(candidate_pairs)
    groups: Dict[tuple, list] = {}
    for pair in candidate_pairs:
        groups.setdefault((pair[1], pair[2], pair[3].get("bucket")), []).append(pair)
    selected = [
        group[i] for i in range(max(map(len, groups.values())))
        for group in groups.values() if i < len(group)
    ][:max(0, max_pairs)]
    if not selected:
        return None

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    media = output_dir / f"ab_audio_{mode}"
    media.mkdir(exist_ok=True)
    cards_html: List[str] = []
    key_entries: List[Dict[str, Any]] = []

    for idx, (utt_id, name_i, name_j, rec_i, rec_j) in enumerate(selected, start=1):
        flip = rng.choice([False, True])
        model_a, rec_a = (name_j, rec_j) if flip else (name_i, rec_i)
        model_b, rec_b = (name_i, rec_i) if flip else (name_j, rec_j)

        reference = gt_rows.get(utt_id) if mode == "model_vs_model" else None
        wavs = {"a": rec_a["wav_path"], "b": rec_b["wav_path"]}
        if reference:
            wavs["ref"] = reference["wav_path"]
        audio_urls = _write_listening_audio(media, idx, wavs)
        rel_a, rel_b = audio_urls["a"], audio_urls["b"]
        ref_url = audio_urls.get("ref")
        ref_html = f'<label>Original voice</label><audio controls preload="none" src="{ref_url}"></audio>' if ref_url else ""
        target_text = str(rec_a.get("ref_text_target") or "")
        bucket = str(rec_a.get("bucket") or "")

        key_entries.append({
            "pair_id": idx,
            "utt_id": utt_id,
            "bucket": bucket,
            "model_a": model_a,
            "model_b": model_b,
            "wav_a": str(rec_a["wav_path"]),
            "wav_b": str(rec_b["wav_path"]),
        })

        cards_html.append(
            f"""
        <div class="card" data-pair-id="{idx}" data-utt-id="{html.escape(utt_id)}">
          <div class="meta"><strong>Pair #{idx}</strong> · <code>{html.escape(utt_id)}</code> · <span class="badge">{html.escape(bucket)}</span></div>
          <p class="prompt">{html.escape(target_text)}</p>
          {ref_html}
          <div class="players">
            <div><label>Sample A</label><audio controls preload="none" src="{html.escape(rel_a)}"></audio></div>
            <div><label>Sample B</label><audio controls preload="none" src="{html.escape(rel_b)}"></audio></div>
          </div>
          <div class="controls">
            <label>Overall preference:
              <select class="pref">
                <option value="">-- choose --</option>
                <option value="A">A is better</option>
                <option value="tie">Tie / Equal</option>
                <option value="B">B is better</option>
              </select>
            </label>
            <label>Character resemblance
              <select class="character"><option value="">Unrated</option><option>A</option><option value="tie">Tie</option><option>B</option></select>
            </label>
            <label>Naturalness
              <select class="naturalness"><option value="">Unrated</option><option>A</option><option value="tie">Tie</option><option>B</option></select>
            </label>
            <label>Expressiveness
              <select class="expression"><option value="">Unrated</option><option>A</option><option value="tie">Tie</option><option>B</option></select>
            </label>
            <label>CMOS (A vs B, -3..+3):
              <input class="cmos" type="number" min="-3" max="3" step="1" value="0" />
            </label>
            <input class="note" type="text" placeholder="Accent / emotion / artifact notes..." />
          </div>
        </div>
            """
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>TTS Blind A/B Listening Test</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; background: #fafafa; color: #222; }}
    .card {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 1rem; margin-bottom: 1rem; }}
    .meta {{ font-size: 0.9rem; color: #555; margin-bottom: 0.4rem; }}
    .badge {{ background: #eef; color: #225; padding: 2px 6px; border-radius: 4px; font-size: 0.8rem; }}
    .prompt {{ font-size: 1.05rem; margin: 0.5rem 0 0.8rem; }}
    .players {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 0.8rem; }}
    .players label {{ display: block; font-weight: 600; margin-bottom: 0.3rem; }}
    audio {{ width: 100%; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 0.8rem; align-items: center; }}
    .note {{ flex: 1; min-width: 220px; padding: 4px 8px; }}
    button {{ padding: 0.6rem 1.2rem; font-size: 1rem; cursor: pointer; }}
  </style>
</head>
<body>
  <h1>TTS Blind A/B &amp; CMOS Listening Test</h1>
  <p>Model identities are hidden in <code>blind_ab_key.json</code>. Rate each pair (CMOS &gt; 0 favors A, &lt; 0 favors B) and click Export Ratings JSON.</p>
  {"".join(cards_html)}
  <button id="exportBtn">Export Ratings JSON</button>
  <script>
    document.getElementById('exportBtn').addEventListener('click', () => {{
      const rows = Array.from(document.querySelectorAll('.card')).map(card => ({{
        pair_id: Number(card.dataset.pairId),
        utt_id: card.dataset.uttId,
        preference: card.querySelector('.pref').value,
        cmos: Number(card.querySelector('.cmos').value),
        character: card.querySelector('.character').value,
        naturalness: card.querySelector('.naturalness').value,
        expression: card.querySelector('.expression').value,
        note: card.querySelector('.note').value
      }}));
      const blob = new Blob([JSON.stringify(rows, null, 2)], {{type: 'application/json'}});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'blind_ab_ratings.json';
      a.click();
    }});
  </script>
</body>
</html>
"""

    html_path = output_dir / "blind_ab_test.html"
    key_path = output_dir / "blind_ab_key.json"
    html_path.write_text(html_doc, encoding="utf-8")
    key_path.write_text(json.dumps(key_entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return html_path, key_path


def write_tts_benchmark_report(
    result: Dict[str, Any],
    output_dir: Path,
    *,
    generate_plots: bool = True,
    generate_blind_ab: bool = True,
    blind_ab_max_pairs: int = 25,
    blind_ab_seed: int = 42,
    blind_ab_mode: str = "auto",
) -> Dict[str, Optional[str]]:
    """Persist benchmark JSON summary, Markdown report, PNG chart, and optional Blind A/B HTML."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }
    full_payload = {"provenance": meta, **result}

    summary_path = output_dir / "tts_benchmark_summary.json"
    summary_path.write_text(
        json.dumps(full_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    md_path = output_dir / "tts_benchmark_report.md"
    body = render_markdown_report(result, meta)
    body += f"\nUnreviewed ASR target transcripts: {result.get('unreviewed_transcripts', 0)}.\n"
    if result.get("other_centroids"):
        body += "\nSpeaker margin contrasts the target centroid with the closest of "
        body += ", ".join(result["other_centroids"]) + ".\n"
    if result.get("naturalness_sample_ids") is not None:
        body += f"\nNaturalness subset: {len(result['naturalness_sample_ids'])} shared prompt IDs. See JSON for IDs and scoring coverage.\n"
    if result.get("paired_comparisons"):
        body += "\n## Paired comparisons\n\nDeltas are B minus A on matched utterances. Confidence intervals use percentile bootstrap over utterances.\n"
        for pair in result["paired_comparisons"]:
            overall = pair["groups"]["overall"]
            body += f"\n### {pair['model_a']} vs {pair['model_b']}\n\n"
            body += f"Both generated {overall['both_generated']}/{overall['expected_pairs']} prompts.\n\n"
            body += "| Metric | Pairs | Delta | 95% CI |\n|---|---:|---:|---|\n"
            for name, metric in overall["metrics"].items():
                ci = metric["ci95"]
                bounds = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "N/A"
                body += f"| {name} | {metric['n_pairs']} | {metric['delta_b_minus_a']:.4f} | {bounds} |\n"
    md_path.write_text(body, encoding="utf-8")

    chart_path: Optional[Path] = None
    if generate_plots:
        chart_path = plot_tts_benchmark_png(result, output_dir / "tts_benchmark_comparison.png")

    ab_html_path: Optional[Path] = None
    ab_key_path: Optional[Path] = None
    if generate_blind_ab:
        ab_out = generate_blind_ab_html(
            result,
            output_dir,
            max_pairs=blind_ab_max_pairs,
            seed=blind_ab_seed,
            mode=blind_ab_mode,
        )
        if ab_out is not None:
            ab_html_path, ab_key_path = ab_out

    return {
        "summary_json": str(summary_path),
        "report_md": str(md_path),
        "comparison_png": str(chart_path) if chart_path else None,
        "blind_ab_html": str(ab_html_path) if ab_html_path else None,
        "blind_ab_key": str(ab_key_path) if ab_key_path else None,
    }
