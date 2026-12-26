#!/usr/bin/env python3
"""Check whether a mined dataset is ready for Style-BERT-VITS2 (SBV2).

Two layouts are inspected when present:

1. navi-voice processed dir (``metadata.json`` or ``manifest.jsonl`` + ``slices/``):
   readiness report for the records that would be exported (usable_for_training),
   WAV format, text, language codes, dataset size and optional delivery styles.
2. Style-BERT-VITS2 export dir (``esd.list`` + ``raw/``):
   strict validation of the 4-column ``wav_path|speaker|JP/EN/ZH|text`` format,
   relative paths under ``raw/``, referenced WAV files and style subfolders.

Exit code: 0 when no error is found, 1 when at least one error is found.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
VOICE_ROOT = SCRIPT_DIR.parent
if str(VOICE_ROOT) not in sys.path:
    sys.path.insert(0, str(VOICE_ROOT))

from modules.enrichment.lang_profiles import normalize_language_code

SBV2_SAMPLE_RATE = 44100
SBV2_MIN_DURATION_SEC = 2.0
SBV2_MAX_DURATION_SEC = 12.0
SBV2_MIN_UTTERANCES = 100
SBV2_MIN_TOTAL_SEC = 1800.0
SBV2_DEFAULT_MIN_STYLE_UTTERANCES = 30
SBV2_VALID_LIST_LANGS = frozenset({"JP", "EN", "ZH"})
_LANG_TO_SBV2 = {"ja": "JP", "en": "EN", "zh": "ZH"}

_LEVEL_ORDER = {"error": 0, "warning": 1, "info": 2}
_JP_PHONETIC_RE = re.compile(
    r"[\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF66-\uFF9F\U00020000-\U0002A6DF]"
)
_CJK_IDEOGRAPH_RE = re.compile(
    r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\U00020000-\U0002A6DF]"
)


def sbv2_language_code(language: Optional[str]) -> Optional[str]:
    """Map a language tag to the SBV2 esd.list code (JP/EN/ZH), or None if unsupported."""
    return _LANG_TO_SBV2.get(normalize_language_code(language))


class _Issues:
    """Aggregate issues by (level, code) so reports stay concise but countable."""

    def __init__(self) -> None:
        self._entries: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._order: List[Tuple[str, str]] = []

    def add(
        self,
        level: str,
        code: str,
        message: str,
        example: Optional[str] = None,
        count: int = 1,
    ) -> None:
        key = (level, code)
        if key not in self._entries:
            self._entries[key] = {
                "level": level,
                "code": code,
                "count": 0,
                "message": message,
                "examples": [],
            }
            self._order.append(key)
        entry = self._entries[key]
        entry["count"] += max(1, int(count))
        if example and example not in entry["examples"] and len(entry["examples"]) < 10:
            entry["examples"].append(example)

    def count(self, level: str) -> int:
        return sum(e["count"] for e in self._entries.values() if e["level"] == level)

    def as_list(self) -> List[Dict[str, Any]]:
        return [
            self._entries[key]
            for key in sorted(self._order, key=lambda k: (_LEVEL_ORDER.get(k[0], 9), k[1]))
        ]


def _extract_canonical_text(record: Dict[str, Any]) -> str:
    asr_diag = record.get("asr_diagnostics")
    if isinstance(asr_diag, dict) and asr_diag.get("canonical_text") is not None:
        return str(asr_diag["canonical_text"])
    return str(record.get("text") or "")


def _resolve_record_wav(
    record: Dict[str, Any],
    dataset_dir: Path,
    slices_dir: Path,
) -> Optional[Path]:
    filename = str(record.get("filename") or "")
    candidates: List[Path] = []
    if filename:
        candidates.append(slices_dir / filename)
    absolute = record.get("absolute_path")
    if isinstance(absolute, str) and absolute.strip():
        candidates.append(Path(absolute))
    relative = record.get("relative_path")
    if isinstance(relative, str) and relative.strip():
        candidates.append(dataset_dir / relative)
        candidates.append(dataset_dir.parent / relative)
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0] if candidates else None


def _inspect_wav(
    path: Optional[Path],
    label: str,
    issues: _Issues,
) -> Optional[Tuple[int, int, float]]:
    """Validate one WAV file against SBV2 expectations; return (sr, channels, duration)."""
    if path is None or not path.is_file():
        issues.add("error", "WAV_MISSING", "WAV file referenced by a usable record is missing on disk.", label)
        return None
    try:
        info = sf.info(str(path))
    except Exception as exc:  # noqa: BLE001 - report unreadable audio without aborting
        issues.add("error", "WAV_UNREADABLE", "WAV file cannot be read as audio.", f"{label} ({exc})")
        return None

    sr, channels, duration = int(info.samplerate), int(info.channels), float(info.duration)
    if sr != SBV2_SAMPLE_RATE:
        issues.add(
            "warning",
            "SAMPLE_RATE_NOT_44100",
            "Sample rate differs from 44100 Hz; SBV2 resample.py converts to 44100, "
            "so it handles this, but pass normalize=False to avoid double normalization.",
            f"{label} ({sr} Hz)",
        )
    if channels != 1:
        issues.add(
            "warning",
            "NON_MONO",
            "Audio is not mono; SBV2 resample.py expects mono input.",
            f"{label} ({channels} ch)",
        )
    if duration < SBV2_MIN_DURATION_SEC or duration > SBV2_MAX_DURATION_SEC:
        issues.add(
            "warning",
            "DURATION_OUTSIDE_RECOMMENDED",
            f"Duration outside SBV2's recommended {SBV2_MIN_DURATION_SEC:g}-{SBV2_MAX_DURATION_SEC:g}s window.",
            f"{label} ({duration:.2f}s)",
        )
    if any(ch in label for ch in (" ", "\t")):
        issues.add(
            "warning",
            "FILENAME_WHITESPACE",
            "Filename contains whitespace; SBV2 prefers half-width names without spaces.",
            label,
        )
    if label.endswith(".WAV"):
        issues.add("warning", "FILENAME_UPPERCASE_EXT", "Use lowercase '.wav' extension.", label)
    return sr, channels, duration


def _load_records(dataset_dir: Path) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    meta_path = dataset_dir / "metadata.json"
    if meta_path.is_file():
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, list):
            return [rec for rec in payload if isinstance(rec, dict)], "metadata.json"
    manifest_path = dataset_dir / "manifest.jsonl"
    if manifest_path.is_file():
        records: List[Dict[str, Any]] = []
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)
        return records, "manifest.jsonl"
    return [], None


def _resolve_default_language(
    records: List[Dict[str, Any]],
    explicit_language: Optional[str],
) -> str:
    if isinstance(explicit_language, str) and explicit_language.strip():
        return normalize_language_code(explicit_language)
    counts: Counter[str] = Counter()
    for rec in records:
        diag = rec.get("asr_diagnostics") if isinstance(rec.get("asr_diagnostics"), dict) else {}
        for cand in (rec.get("language"), diag.get("language"), diag.get("detected_language")):
            if isinstance(cand, str) and cand.strip():
                code = normalize_language_code(cand)
                if code != "generic":
                    counts[code] += 1
                break
    if counts:
        return counts.most_common(1)[0][0]
    return "ja"


def _record_language(record: Dict[str, Any], default_language: str) -> str:
    diag = record.get("asr_diagnostics") if isinstance(record.get("asr_diagnostics"), dict) else {}
    for cand in (record.get("language"), diag.get("language"), diag.get("detected_language")):
        if isinstance(cand, str) and cand.strip():
            code = normalize_language_code(cand)
            if code != "generic":
                return code
    return normalize_language_code(default_language) or "generic"


def _check_existing_lists(dataset_dir: Path, issues: _Issues) -> Dict[str, int]:
    """Warn when existing dataset*.list files are not directly usable as esd.list."""
    stats: Dict[str, int] = {}
    for list_name in ("dataset.list", "dataset_gold.list"):
        list_path = dataset_dir / list_name
        if not list_path.is_file():
            continue
        lines = [ln for ln in list_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        stats[list_name] = len(lines)
        for ln in lines:
            parts = ln.split("|")
            if len(parts) != 4:
                issues.add(
                    "warning",
                    "LIST_BAD_COLUMNS",
                    f"{list_name}: expected 4 columns 'path|speaker|JP/EN/ZH|text' for esd.list.",
                    ln[:80],
                )
                continue
            raw_path, _, lang_col, _ = parts
            if Path(raw_path).is_absolute():
                issues.add(
                    "warning",
                    "LIST_ABSOLUTE_PATHS",
                    f"{list_name}: paths are absolute; SBV2 esd.list needs paths relative to raw/.",
                    raw_path,
                )
            if lang_col not in SBV2_VALID_LIST_LANGS:
                issues.add(
                    "warning",
                    "LIST_LANGUAGE_CODES",
                    f"{list_name}: SBV2 esd.list only accepts JP/EN/ZH (map ja->JP, en->EN, zh->ZH).",
                    lang_col,
                )
    return stats


def _check_japanese_yomi(
    texts_with_labels: Sequence[Tuple[str, str]],
    issues: _Issues,
) -> None:
    """Optionally validate Japanese kana conversion using pyopenjtalk."""
    if not texts_with_labels:
        return
    try:
        import pyopenjtalk  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001 - optional dependency
        issues.add(
            "info",
            "YOMI_CHECK_SKIPPED",
            f"pyopenjtalk is not installed ({type(exc).__name__}); skipped Japanese yomi check.",
        )
        return

    for text, label in texts_with_labels:
        stripped = str(text or "").strip()
        if not stripped:
            continue
        try:
            raw_kana = pyopenjtalk.g2p(stripped, kana=True)
        except Exception as exc:  # noqa: BLE001 - report conversion failure without aborting
            issues.add(
                "warning",
                "YOMI_CONVERSION_FAILED",
                "pyopenjtalk.g2p failed or returned an empty reading for Japanese text.",
                f"{label}: {stripped[:40]} ({type(exc).__name__}: {exc})",
            )
            continue

        kana = str(raw_kana or "").strip()
        if not kana and _JP_PHONETIC_RE.search(stripped):
            issues.add(
                "warning",
                "YOMI_CONVERSION_FAILED",
                "pyopenjtalk.g2p failed or returned an empty reading for Japanese text.",
                f"{label}: {stripped[:40]}",
            )
            continue

        if _CJK_IDEOGRAPH_RE.search(kana):
            issues.add(
                "warning",
                "YOMI_UNCONVERTED_KANJI",
                "pyopenjtalk.g2p output still contains CJK ideographs (unconverted kanji) "
                "that may break SBV2 preprocess_text.py.",
                f"{label}: {stripped[:30]} -> {kana[:30]}",
            )


def check_processed_dataset(
    dataset_dir: Path,
    language: Optional[str] = None,
    styles: str = "none",
    min_style_count: int = SBV2_DEFAULT_MIN_STYLE_UTTERANCES,
    slices_subfolder: str = "slices",
    check_yomi: bool = False,
) -> Dict[str, Any]:
    """Check a navi-voice processed dataset dir against SBV2 requirements."""
    dataset_dir = Path(dataset_dir)
    slices_dir = dataset_dir / slices_subfolder
    issues = _Issues()
    records, source = _load_records(dataset_dir)

    summary: Dict[str, Any] = {
        "source_manifest": source,
        "slices_dir": str(slices_dir),
        "total_records": len(records),
        "usable_records": 0,
        "gold_records": 0,
        "silver_records": 0,
        "reject_records": 0,
        "usable_duration_sec": 0.0,
        "sample_rates": {},
        "channels": {},
        "languages": {},
        "speakers": {},
        "delivery_styles": {},
        "existing_lists": {},
    }

    if records:
        has_qc = any(isinstance(rec.get("qc"), dict) for rec in records)
        if has_qc:
            usable = [
                rec
                for rec in records
                if isinstance(rec.get("qc"), dict) and rec["qc"].get("usable_for_training") is True
            ]
            tier_counts = Counter(
                str(rec["qc"].get("tier") or "UNKNOWN") if isinstance(rec.get("qc"), dict) else "UNKNOWN"
                for rec in records
            )
            summary["gold_records"] = int(tier_counts.get("GOLD", 0))
            summary["silver_records"] = int(tier_counts.get("SILVER", 0))
            summary["reject_records"] = int(tier_counts.get("REJECT", 0))
        else:
            usable = list(records)
            issues.add(
                "warning",
                "NO_QC_METADATA",
                "Records have no 'qc' field; every record is treated as usable (cannot verify training eligibility).",
            )
        check_text = True
    else:
        wav_files = sorted(slices_dir.glob("*.wav")) if slices_dir.is_dir() else []
        if not wav_files:
            issues.add(
                "error",
                "NO_DATASET_FOUND",
                "No metadata.json/manifest.jsonl and no WAV files in the slices folder.",
                str(dataset_dir),
            )
        usable = [{"filename": wav.name} for wav in wav_files]
        issues.add(
            "warning",
            "NO_METADATA",
            "No metadata.json/manifest.jsonl found; only WAV acoustic checks were run (no text/QC/language checks).",
        )
        check_text = False

    default_language = _resolve_default_language(records, language)
    summary["default_language"] = default_language

    sr_counts: Counter[str] = Counter()
    ch_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    speaker_counts: Counter[str] = Counter()
    style_counts: Counter[str] = Counter()
    jp_texts: List[Tuple[str, str]] = []
    total_duration = 0.0

    for rec in usable:
        filename = str(rec.get("filename") or "")
        if not filename:
            rel = str(rec.get("relative_path") or "")
            filename = Path(rel).name if rel else f"record_{summary['usable_records']}"
        label = filename
        wav_path = _resolve_record_wav(rec, dataset_dir, slices_dir)
        wav_info = _inspect_wav(wav_path, label, issues)
        if wav_info is not None:
            sr, channels, duration = wav_info
            sr_counts[str(sr)] += 1
            ch_counts[str(channels)] += 1
            total_duration += duration
            if rec.get("duration_sec") is None:
                rec = {**rec, "duration_sec": duration}

        if check_text:
            text = _extract_canonical_text(rec)
            if not text.strip():
                issues.add(
                    "error",
                    "EMPTY_TEXT",
                    "Usable record has empty text; the SBV2 export drops this line.",
                    label,
                )
            elif any(ch in text for ch in ("|", "\n", "\r", "\t")):
                issues.add(
                    "warning",
                    "TEXT_NEEDS_SANITIZE",
                    "Text contains '|' or control whitespace; must be sanitized to keep 4 esd.list columns.",
                    label,
                )

            lang = _record_language(rec, default_language)
            lang_counts[lang] += 1
            if lang not in _LANG_TO_SBV2:
                issues.add(
                    "warning",
                    "UNSUPPORTED_LANGUAGE",
                    "SBV2 esd.list language column only supports JP, EN, ZH.",
                    f"{label} ({lang})",
                )
            elif sbv2_language_code(lang) == "JP" and text.strip():
                jp_texts.append((text.strip(), label))

            speaker = str(rec.get("speaker") or "").strip() or "(missing)"
            speaker_counts[speaker] += 1
            vocal = rec.get("vocal_expression") if isinstance(rec.get("vocal_expression"), dict) else {}
            delivery = str(vocal.get("delivery_mode") or "unknown").strip() or "unknown"
            style_counts[delivery] += 1

    summary["usable_records"] = len(usable)
    summary["usable_duration_sec"] = round(total_duration, 2)
    summary["sample_rates"] = dict(sr_counts)
    summary["channels"] = dict(ch_counts)
    summary["languages"] = dict(lang_counts)
    summary["speakers"] = dict(speaker_counts)
    summary["delivery_styles"] = dict(style_counts)

    if len(usable) < SBV2_MIN_UTTERANCES:
        issues.add(
            "warning",
            "TOO_FEW_UTTERANCES",
            f"Fewer than {SBV2_MIN_UTTERANCES} usable utterances; SBV2 training usually needs more data.",
            f"{len(usable)} utterances",
        )
    if total_duration < SBV2_MIN_TOTAL_SEC:
        issues.add(
            "warning",
            "TOO_SHORT_TOTAL_DURATION",
            f"Total usable duration below {SBV2_MIN_TOTAL_SEC / 60:.0f} minutes.",
            f"{total_duration / 60:.1f} min",
        )
    if len(speaker_counts) > 1:
        issues.add(
            "info",
            "MULTI_SPEAKER",
            "Multiple speakers found; SBV2 supports multi-speaker, but a single-speaker dataset is simpler.",
            ", ".join(sorted(speaker_counts)),
        )

    summary["styles_mode"] = styles
    if styles == "delivery" and style_counts:
        eligible = {name: count for name, count in style_counts.items() if count >= min_style_count}
        summary["styles_eligible"] = eligible
        small_styles = {
            name: count for name, count in style_counts.items() if count < min_style_count
        }
        for name, count in sorted(small_styles.items()):
            issues.add(
                "warning",
                "STYLE_TOO_SMALL",
                f"Style below min_style_count={min_style_count}; should stay in the flat/Neutral folder.",
                f"{name}: {count}",
            )
        if len(eligible) >= 2:
            issues.add(
                "info",
                "STYLES_READY",
                "At least two delivery styles meet min_style_count; SBV2 can create style vectors from subfolders.",
                ", ".join(f"{k}={v}" for k, v in sorted(eligible.items())),
            )
        else:
            issues.add(
                "warning",
                "STYLE_FALLBACK_NEUTRAL",
                "Fewer than two delivery styles meet min_style_count; export flat so SBV2 creates only Neutral.",
            )
    elif styles == "delivery":
        issues.add(
            "warning",
            "STYLE_FALLBACK_NEUTRAL",
            "No delivery_mode values found; export flat so SBV2 creates only Neutral.",
        )

    summary["existing_lists"] = _check_existing_lists(dataset_dir, issues)
    if check_yomi:
        _check_japanese_yomi(jp_texts, issues)

    return {
        "summary": summary,
        "issues": issues.as_list(),
        "error_count": issues.count("error"),
        "warning_count": issues.count("warning"),
    }


def check_esd_export(
    dataset_dir: Path,
    check_yomi: bool = False,
) -> Optional[Dict[str, Any]]:
    """Strictly validate a Style-BERT-VITS2 export directory (esd.list + raw/)."""
    dataset_dir = Path(dataset_dir)
    esd_path = dataset_dir / "esd.list"
    if not esd_path.is_file():
        return None

    raw_dir = dataset_dir / "raw"
    issues = _Issues()
    summary: Dict[str, Any] = {
        "esd_list": str(esd_path),
        "raw_dir": str(raw_dir),
        "lines": 0,
        "valid_lines": 0,
        "referenced_wavs": 0,
        "unreferenced_wavs": 0,
        "style_folders": [],
        "duration_sec": 0.0,
        "sample_rates": {},
        "channels": {},
    }

    if not raw_dir.is_dir():
        issues.add(
            "error",
            "RAW_DIR_MISSING",
            "SBV2 expects audio files inside '<dataset_dir>/raw/'.",
            str(raw_dir),
        )

    referenced: set[Path] = set()
    seen_texts: Dict[str, int] = {}
    sr_counts: Counter[str] = Counter()
    ch_counts: Counter[str] = Counter()
    jp_texts: List[Tuple[str, str]] = []
    total_duration = 0.0

    for line_no, raw_line in enumerate(esd_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        summary["lines"] += 1
        parts = line.split("|")
        if len(parts) != 4:
            issues.add(
                "error",
                "ESD_BAD_COLUMNS",
                "esd.list line must have exactly 4 columns 'wav_path|speaker|JP/EN/ZH|text'.",
                f"line {line_no} ({len(parts)} columns)",
            )
            continue
        wav_rel, _speaker, lang_col, text = parts
        line_ok = True

        if Path(wav_rel).is_absolute():
            issues.add(
                "error",
                "ESD_ABSOLUTE_PATH",
                "esd.list path must be relative to raw/ (e.g. 'speaker_00000.wav').",
                f"line {line_no}: {wav_rel}",
            )
            line_ok = False
        if wav_rel.startswith("raw/"):
            issues.add(
                "error",
                "ESD_PATH_INCLUDES_RAW_PREFIX",
                "esd.list path must omit the leading 'raw/'.",
                f"line {line_no}: {wav_rel}",
            )
            line_ok = False
        if lang_col not in SBV2_VALID_LIST_LANGS:
            issues.add(
                "error",
                "ESD_BAD_LANGUAGE",
                "Language column must be exactly JP, EN, or ZH.",
                f"line {line_no}: {lang_col}",
            )
            line_ok = False
        if not text.strip():
            issues.add("error", "ESD_EMPTY_TEXT", "Text column is empty.", f"line {line_no}")
            line_ok = False
        else:
            norm_text = text.strip()
            if norm_text in seen_texts:
                issues.add(
                    "warning",
                    "ESD_DUPLICATE_TEXT",
                    "Duplicate transcript found in esd.list; consider deduplicating before training.",
                    f"line {line_no}: {norm_text[:50]}",
                )
            else:
                seen_texts[norm_text] = line_no
            if lang_col == "JP":
                jp_texts.append((norm_text, f"line {line_no} ({wav_rel})"))

        candidate = raw_dir / wav_rel
        if not candidate.is_file() and candidate.suffix.lower() != ".wav":
            alt = candidate.with_suffix(".wav")
            if alt.is_file():
                candidate = alt
        referenced.add(candidate.resolve())
        wav_info = _inspect_wav(candidate, wav_rel, issues)
        if wav_info is not None:
            summary["referenced_wavs"] += 1
            sr, channels, duration = wav_info
            sr_counts[str(sr)] += 1
            ch_counts[str(channels)] += 1
            total_duration += duration
        else:
            line_ok = False
        if line_ok:
            summary["valid_lines"] += 1

    if raw_dir.is_dir():
        all_wavs = [p for p in raw_dir.rglob("*.wav") if p.is_file()]
        unreferenced = [p for p in all_wavs if p.resolve() not in referenced]
        summary["unreferenced_wavs"] = len(unreferenced)
        if unreferenced:
            issues.add(
                "warning",
                "ESD_UNREFERENCED_AUDIO",
                "WAV files in raw/ are not listed in esd.list.",
                ", ".join(p.name for p in unreferenced[:5]),
            )
        style_dirs = sorted(p.name for p in raw_dir.iterdir() if p.is_dir())
        summary["style_folders"] = style_dirs
        if len(style_dirs) >= 2:
            issues.add(
                "info",
                "STYLE_FOLDERS_PRESENT",
                "2+ subfolders under raw/ become SBV2 styles; the global average is still 'Neutral'.",
                ", ".join(style_dirs),
            )
        else:
            issues.add(
                "info",
                "SINGLE_NEUTRAL_STYLE",
                "0-1 subfolder under raw/ means SBV2 trains only the default Neutral style.",
            )

    if check_yomi:
        _check_japanese_yomi(jp_texts, issues)

    summary["duration_sec"] = round(total_duration, 2)
    summary["sample_rates"] = dict(sr_counts)
    summary["channels"] = dict(ch_counts)
    return {
        "summary": summary,
        "issues": issues.as_list(),
        "error_count": issues.count("error"),
        "warning_count": issues.count("warning"),
    }


def run_checks(
    dataset_dir: Path,
    language: Optional[str] = None,
    styles: str = "none",
    min_style_count: int = SBV2_DEFAULT_MIN_STYLE_UTTERANCES,
    check_yomi: bool = False,
) -> Dict[str, Any]:
    """Run all applicable SBV2 compatibility checks on a dataset directory."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        return {
            "dataset_dir": str(dataset_dir),
            "processed": None,
            "esd_export": None,
            "error_count": 1,
            "warning_count": 0,
            "passed": False,
            "issues": [
                {
                    "level": "error",
                    "code": "DATASET_DIR_MISSING",
                    "count": 1,
                    "message": "Dataset directory does not exist.",
                    "examples": [str(dataset_dir)],
                }
            ],
        }

    esd_export = check_esd_export(dataset_dir, check_yomi=check_yomi)
    slices_dir = dataset_dir / "slices"
    has_processed_artifacts = (
        (dataset_dir / "metadata.json").is_file()
        or (dataset_dir / "manifest.jsonl").is_file()
        or (slices_dir.is_dir() and any(slices_dir.glob("*.wav")))
    )
    if esd_export is not None and not has_processed_artifacts:
        processed = None
    else:
        processed = check_processed_dataset(
            dataset_dir,
            language=language,
            styles=styles,
            min_style_count=min_style_count,
            check_yomi=check_yomi,
        )

    combined_issues: List[Dict[str, Any]] = []
    if processed is not None:
        combined_issues.extend(processed["issues"])
    if esd_export is not None:
        # Prefix export issues so both sections stay distinguishable in the flat list.
        for issue in esd_export["issues"]:
            combined_issues.append({**issue, "code": f"ESD_{issue['code']}"})

    error_count = (processed["error_count"] if processed is not None else 0) + (
        esd_export["error_count"] if esd_export else 0
    )
    warning_count = (processed["warning_count"] if processed is not None else 0) + (
        esd_export["warning_count"] if esd_export else 0
    )
    return {
        "dataset_dir": str(dataset_dir),
        "processed": processed,
        "esd_export": esd_export,
        "error_count": error_count,
        "warning_count": warning_count,
        "passed": error_count == 0,
        "issues": combined_issues,
    }


def _print_issue(issue: Dict[str, Any]) -> None:
    prefix = {"error": "[ERROR]", "warning": "[WARN] ", "info": "[INFO] "}.get(issue["level"], "[?]")
    count = issue.get("count", 1)
    suffix = f" (x{count})" if count > 1 else ""
    print(f"  {prefix} {issue['code']}{suffix}: {issue['message']}")
    for example in issue.get("examples", [])[:5]:
        print(f"          - {example}")


def print_report(report: Dict[str, Any]) -> None:
    """Print a human-readable summary of a run_checks() report."""
    print("=" * 78)
    print("STYLE-BERT-VITS2 COMPATIBILITY CHECK")
    print("=" * 78)
    print(f"Dataset dir: {report['dataset_dir']}")

    processed = report.get("processed")
    if processed:
        summary = processed["summary"]
        print("\n[Processed dataset]")
        print(f"  Manifest source : {summary.get('source_manifest')}")
        print(
            f"  Records         : total={summary['total_records']} "
            f"usable={summary['usable_records']} "
            f"(GOLD={summary['gold_records']}, SILVER={summary['silver_records']}, "
            f"REJECT={summary['reject_records']})"
        )
        print(
            f"  Usable duration : {summary['usable_duration_sec']:.1f}s "
            f"({summary['usable_duration_sec'] / 60:.1f} min)"
        )
        print(f"  Sample rates    : {summary['sample_rates']}")
        print(f"  Channels        : {summary['channels']}")
        print(f"  Languages       : {summary['languages']}")
        print(f"  Speakers        : {summary['speakers']}")
        print(f"  Delivery styles : {summary['delivery_styles']}")
        if summary.get("existing_lists"):
            print(f"  Existing lists  : {summary['existing_lists']}")
        for issue in processed["issues"]:
            _print_issue(issue)

    esd_export = report.get("esd_export")
    if esd_export:
        summary = esd_export["summary"]
        print("\n[SBV2 esd.list export]")
        print(f"  esd.list        : {summary['esd_list']}")
        print(
            f"  Lines           : {summary['lines']} "
            f"(valid={summary['valid_lines']}, referenced_wavs={summary['referenced_wavs']})"
        )
        print(f"  Duration        : {summary['duration_sec']:.1f}s")
        print(f"  Style folders   : {summary['style_folders']}")
        for issue in esd_export["issues"]:
            _print_issue(issue)

    print("\n" + "=" * 78)
    if report["passed"]:
        print(f"RESULT: PASS (errors={report['error_count']}, warnings={report['warning_count']})")
    else:
        print(f"RESULT: FAIL (errors={report['error_count']}, warnings={report['warning_count']})")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check an existing dataset against Style-BERT-VITS2 requirements"
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="datasets/processed/energy",
        help="Processed dataset dir (metadata.json + slices/) or SBV2 export dir (esd.list + raw/)",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional profile tag appended to --dataset-dir, e.g. 'speaker' for <dir>/speaker",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Default expected language for records without ASR language (default: majority detected or ja)",
    )
    parser.add_argument(
        "--styles",
        choices=("none", "delivery"),
        default="none",
        help="Preview delivery_mode subfolder styles ('delivery') instead of flat Neutral export",
    )
    parser.add_argument(
        "--min-style-count",
        type=int,
        default=SBV2_DEFAULT_MIN_STYLE_UTTERANCES,
        help="Minimum usable utterances for a delivery style to get its own SBV2 subfolder",
    )
    parser.add_argument(
        "--check-yomi",
        action="store_true",
        help="Optionally validate Japanese text readings with pyopenjtalk.g2p(text, kana=True)",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default=None,
        help="Optional path to save a JSON report",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_absolute():
        dataset_dir = VOICE_ROOT / dataset_dir
    if args.profile:
        tag = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in Path(args.profile).stem)
        dataset_dir = dataset_dir / tag

    report = run_checks(
        dataset_dir,
        language=args.language,
        styles=args.styles,
        min_style_count=args.min_style_count,
        check_yomi=args.check_yomi,
    )
    print_report(report)

    if args.output_report:
        out_path = Path(args.output_report)
        if not out_path.is_absolute():
            out_path = VOICE_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[+] Saved report to: {out_path}")

    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
