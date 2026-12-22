#!/usr/bin/env python3
"""Export a mined voice dataset into Style-BERT-VITS2 layout (raw/ + esd.list).

Usage:
    .venv/bin/python notebook/export_sbv2_dataset.py \
        --dataset-dir datasets/processed/energy/<character_id> \
        --output-dir datasets/exports/sbv2_<character_id> \
        --speaker <Speaker> \
        --tier gold \
        --kaggle-dataset-id <kaggle_username>/<character_id>-sbv2-gold \
        --zip
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import warnings
from uuid import uuid4
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

VOICE_ROOT = Path(__file__).resolve().parent.parent
if str(VOICE_ROOT) not in sys.path:
    sys.path.insert(0, str(VOICE_ROOT))

from modules.enrichment.lang_profiles import normalize_language_code
from modules.enrichment.packager import sanitize_list_field
from modules.enrichment.schema import compute_file_sha256

_LANG_TO_SBV2 = {"ja": "JP", "en": "EN", "zh": "ZH"}


def _load_records(dataset_dir: Path) -> List[Dict[str, Any]]:
    manifest_path = dataset_dir / "manifest.jsonl"
    if manifest_path.is_file():
        records: List[Dict[str, Any]] = []
        with manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    metadata_path = dataset_dir / "metadata.json"
    if metadata_path.is_file():
        with metadata_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and isinstance(payload.get("records"), list):
            return payload["records"]

    raise FileNotFoundError(
        f"Neither manifest.jsonl nor metadata.json found in {dataset_dir}"
    )


def _extract_text(rec: Dict[str, Any]) -> str:
    asr_diag = rec.get("asr_diagnostics")
    if isinstance(asr_diag, dict):
        text = asr_diag.get("canonical_text") or asr_diag.get("raw_text")
        if text:
            return str(text)
    asr = rec.get("asr")
    if isinstance(asr, dict):
        text = asr.get("canonical_text") or asr.get("text")
        if text:
            return str(text)
    return str(rec.get("canonical_text") or rec.get("text") or "")


def _extract_lang(rec: Dict[str, Any], fallback_lang: str) -> str:
    asr_diag = rec.get("asr_diagnostics") if isinstance(rec.get("asr_diagnostics"), dict) else {}
    asr = rec.get("asr") if isinstance(rec.get("asr"), dict) else {}
    raw = (
        rec.get("language")
        or asr_diag.get("language")
        or asr_diag.get("detected_language")
        or asr.get("language")
        or fallback_lang
    )
    return normalize_language_code(str(raw))


def _resolve_default_language(records: List[Dict[str, Any]], explicit: Optional[str]) -> str:
    if explicit and explicit.strip():
        return normalize_language_code(explicit)
    counts: Counter[str] = Counter()
    for rec in records:
        asr_diag = rec.get("asr_diagnostics") if isinstance(rec.get("asr_diagnostics"), dict) else {}
        for cand in (rec.get("language"), asr_diag.get("language"), asr_diag.get("detected_language")):
            if isinstance(cand, str) and cand.strip():
                code = normalize_language_code(cand)
                if code != "generic":
                    counts[code] += 1
                break
    return counts.most_common(1)[0][0] if counts else "ja"


def _resolve_wav(rec: Dict[str, Any], dataset_dir: Path) -> Optional[Path]:
    slices_dir = dataset_dir / "slices"
    filename = rec.get("filename")
    if filename:
        candidate = slices_dir / str(filename)
        if candidate.is_file():
            return candidate
    rel = rec.get("relative_path")
    if rel:
        for base in (dataset_dir, dataset_dir.parent):
            candidate = base / str(rel)
            if candidate.is_file():
                return candidate
    return None


def export_sbv2(
    dataset_dir: Path,
    output_dir: Path,
    *,
    tier: str = "gold",
    min_duration: float = 2.0,
    max_duration: float = 12.0,
    styles: str = "none",
    min_style_count: int = 30,
    default_speaker: str = "Speaker",
    default_language: Optional[str] = None,
    dedup: bool = True,
    kaggle_dataset_id: Optional[str] = None,
    kaggle_title: Optional[str] = None,
    hardlink: bool = False,
    make_zip: bool = False,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Export filtered slices from a processed dataset dir into SBV2 raw/ + esd.list."""
    dataset_dir = dataset_dir.resolve()
    if output_dir.is_symlink():
        raise ValueError("Export destination cannot be a symlink")
    output_dir = output_dir.resolve()
    if dataset_dir.is_relative_to(output_dir) or output_dir.is_relative_to(dataset_dir):
        raise ValueError("Dataset and export directories must be separate")
    archive = Path(f"{output_dir}.zip")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        if not overwrite:
            raise FileExistsError(f"{output_dir} exists. Use --overwrite to replace an export")
        if not ((output_dir / "esd.list").is_file() and (output_dir / "raw").is_dir()):
            raise ValueError("Refusing to replace a directory without an SBV2 export")
    if make_zip and archive.exists() and not overwrite:
        raise FileExistsError(f"{archive} exists. Use --overwrite to replace it")
    records = _load_records(dataset_dir)
    resolved_default_lang = _resolve_default_language(records, default_language)
    allowed_tiers = {"GOLD"} if tier == "gold" else {"GOLD", "SILVER"}

    # First pass: collect eligible records so style counts are known before writing.
    eligible: List[Dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    seen_texts: set[str] = set()

    for rec in records:
        qc = rec.get("qc") if isinstance(rec.get("qc"), dict) else {}
        if qc.get("usable_for_training") is not True:
            skipped["not_usable"] += 1
            continue
        rec_tier = str(qc.get("tier") or "").upper()
        if rec_tier not in allowed_tiers:
            skipped["tier_filtered"] += 1
            continue

        dur = rec.get("duration_sec")
        if dur is not None:
            dur_val = float(dur)
            if dur_val < min_duration or dur_val > max_duration:
                skipped["duration_out_of_range"] += 1
                continue

        text = sanitize_list_field(_extract_text(rec))
        if not text:
            skipped["empty_text"] += 1
            continue

        if dedup:
            norm_text = text.strip()
            if norm_text in seen_texts:
                skipped["duplicate_text"] += 1
                continue
            seen_texts.add(norm_text)

        lang = _extract_lang(rec, resolved_default_lang)
        sbv2_lang = _LANG_TO_SBV2.get(lang)
        if not sbv2_lang:
            skipped["unsupported_language"] += 1
            continue

        wav_path = _resolve_wav(rec, dataset_dir)
        if wav_path is None:
            skipped["missing_wav"] += 1
            continue

        speaker = sanitize_list_field(str(rec.get("speaker") or default_speaker)) or default_speaker
        vocal = rec.get("vocal_expression") if isinstance(rec.get("vocal_expression"), dict) else {}
        delivery = str(vocal.get("delivery_mode") or "Neutral").strip() or "Neutral"

        eligible.append(
            {
                "wav_path": wav_path,
                "sha256": (rec.get("provenance") or {}).get("audio_sha256"),
                "filename": wav_path.name,
                "speaker": speaker,
                "sbv2_lang": sbv2_lang,
                "text": text,
                "delivery": delivery,
                "duration_sec": float(dur or 0.0),
            }
        )

    if not eligible:
        raise RuntimeError("No eligible records matched the export filters.")

    # Determine valid style subfolders if requested.
    active_styles: set[str] = set()
    if styles == "delivery":
        counts = Counter(item["delivery"] for item in eligible)
        active_styles = {s for s, c in counts.items() if c >= min_style_count}

    # Stage on the same filesystem. Keep any previous export until all WAVs
    # and the optional archive have been written and checked.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged = Path(tmp) / "export"
        summary = _write_export(staged, eligible, active_styles, hardlink, kaggle_dataset_id, kaggle_title)
        staged_zip = None
        if make_zip:
            staged_zip = Path(shutil.make_archive(str(staged), "zip", root_dir=staged))
        backup = output_dir.with_name(f".{output_dir.name}.{uuid4().hex}.bak")
        if output_dir.exists():
            output_dir.rename(backup)
        try:
            staged.rename(output_dir)
            if staged_zip:
                staged_zip.replace(archive)
        except BaseException:
            if not staged.exists():
                output_dir.rename(staged)
            if backup.exists():
                backup.rename(output_dir)
            raise
        if backup.exists():
            shutil.rmtree(backup)

    return {
        **summary,
        "skipped": dict(skipped),
        "output_dir": str(output_dir),
        "esd_list": str(output_dir / "esd.list"),
        "dataset_metadata": str(output_dir / "dataset-metadata.json") if kaggle_dataset_id else None,
        "zip_path": str(archive) if make_zip else None,
    }


def _write_export(
    output_dir: Path,
    eligible: List[Dict[str, Any]],
    active_styles: set[str],
    hardlink: bool,
    kaggle_dataset_id: Optional[str],
    kaggle_title: Optional[str],
) -> Dict[str, Any]:
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True)
    unverified = 0
    esd_lines: List[str] = []
    style_counts: Counter[str] = Counter()
    total_duration = 0.0

    for item in eligible:
        style_folder = item["delivery"] if item["delivery"] in active_styles else ""
        if style_folder:
            if Path(style_folder).name != style_folder or style_folder == "..":
                raise ValueError(f"Invalid style folder: {style_folder!r}")
            dest_dir = raw_dir / style_folder
            dest_dir.mkdir(parents=True, exist_ok=True)
            rel_wav = f"{style_folder}/{item['filename']}"
            style_counts[style_folder] += 1
        else:
            dest_dir = raw_dir
            rel_wav = item["filename"]
            style_counts["Neutral"] += 1

        dest_wav = dest_dir / item["filename"]
        if dest_wav.exists():
            raise ValueError(f"Duplicate WAV destination: {rel_wav}")
        if hardlink:
            os.link(item["wav_path"], dest_wav)
        else:
            shutil.copy2(item["wav_path"], dest_wav)

        if item["sha256"]:
            if compute_file_sha256(dest_wav) != item["sha256"]:
                raise ValueError(f"Audio SHA-256 mismatch: {item['filename']}")
        else:
            unverified += 1

        esd_lines.append(f"{rel_wav}|{item['speaker']}|{item['sbv2_lang']}|{item['text']}")
        total_duration += item["duration_sec"]

    esd_path = output_dir / "esd.list"
    esd_path.write_text("\n".join(esd_lines) + "\n", encoding="utf-8")

    metadata_path: Optional[Path] = None
    if kaggle_dataset_id:
        slug = kaggle_dataset_id.split("/")[-1]
        title = kaggle_title or slug.replace("-", " ").title()
        meta = {
            "title": title,
            "id": kaggle_dataset_id,
            "licenses": [{"name": "other"}],
        }
        metadata_path = output_dir / "dataset-metadata.json"
        metadata_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if unverified:
        warnings.warn(f"{unverified} legacy WAV(s) without audio_sha256 could not be verified")

    return {
        "exported_count": len(esd_lines),
        "total_duration_sec": round(total_duration, 2),
        "total_duration_min": round(total_duration / 60.0, 2),
        "style_counts": dict(style_counts),
        "unverified_count": unverified,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export mined dataset to Style-BERT-VITS2 layout.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Processed dataset directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination SBV2 export directory")
    parser.add_argument("--tier", choices=["gold", "all"], default="gold", help="Which QC tiers to export")
    parser.add_argument("--min-duration", type=float, default=2.0, help="Minimum slice duration (sec)")
    parser.add_argument("--max-duration", type=float, default=12.0, help="Maximum slice duration (sec)")
    parser.add_argument("--styles", choices=["none", "delivery"], default="none", help="Optional style subfolders")
    parser.add_argument("--min-style-count", type=int, default=30, help="Minimum slices per style folder")
    parser.add_argument("--speaker", default="Speaker", help="Fallback speaker name when record lacks 'speaker'")
    parser.add_argument("--language", default=None, help="Fallback language code (default: auto-detect from records)")
    parser.add_argument("--no-dedup", action="store_true", help="Disable exact-text deduplication")
    parser.add_argument(
        "--kaggle-dataset-id",
        default=None,
        help="Optional Kaggle dataset id (<username>/<slug>) to write dataset-metadata.json",
    )
    parser.add_argument("--kaggle-title", default=None, help="Optional Kaggle dataset title")
    parser.add_argument("--hardlink", action="store_true", help="Hardlink WAVs instead of copying")
    parser.add_argument("--zip", action="store_true", help="Create a .zip archive for Kaggle upload")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing SBV2 export and requested ZIP")
    args = parser.parse_args()

    summary = export_sbv2(
        args.dataset_dir.resolve(),
        args.output_dir,
        tier=args.tier,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        styles=args.styles,
        min_style_count=args.min_style_count,
        default_speaker=args.speaker,
        default_language=args.language,
        dedup=not args.no_dedup,
        kaggle_dataset_id=args.kaggle_dataset_id,
        kaggle_title=args.kaggle_title,
        hardlink=args.hardlink,
        make_zip=args.zip,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
