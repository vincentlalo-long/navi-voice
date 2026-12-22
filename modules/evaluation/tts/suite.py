"""Leakage-safe TTS evaluation suite builder and Japanese stress-test prompt presets."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from modules.enrichment.lang_profiles import normalize_language_code
from modules.enrichment.schema import compute_file_sha256
from .text_metrics import normalize_for_eval

# Curated Japanese TTS stress prompts covering reading hard-cases, expressiveness,
# length boundaries, and EN-JP loanwords/code-switching.
JAPANESE_STRESS_PROMPTS: List[Dict[str, str]] = [
    # Hard-case readings: rare Kanji, homographs, numbers, Katakana, anime/sci-fi terms
    {
        "bucket": "jp_hardcase",
        "text": "2026年12月20日、実験データの誤差は0.03パーセント未満に収まったわ。",
        "language": "ja",
    },
    {
        "bucket": "jp_hardcase",
        "text": "タイムリープマシンの稼働率を確認して、世界線の変動率を記録するのよ。",
        "language": "ja",
    },
    {
        "bucket": "jp_hardcase",
        "text": "明日、橋の端で箸を落としたなんて、くだらない冗談はやめてよね。",
        "language": "ja",
    },
    {
        "bucket": "jp_hardcase",
        "text": "神経科学の論文を三本読み終えたところだけど、仮説の検証はまだ途中なの。",
        "language": "ja",
    },
    {
        "bucket": "jp_hardcase",
        "text": "午前3時15分にアラームを設定したのに、どうして誰も起きていないの？",
        "language": "ja",
    },
    # Expressive / prosody stress: hesitations, exclamations, questions, prolonged vowels
    {
        "bucket": "jp_expressive",
        "text": "べ、別にあんたのために言ってるわけじゃないんだからね！",
        "language": "ja",
    },
    {
        "bucket": "jp_expressive",
        "text": "えっと……その、もしよかったら、もう少しだけ話してもいいかな？",
        "language": "ja",
    },
    {
        "bucket": "jp_expressive",
        "text": "ちょっと待って！それ、本当に今すぐ動かして大丈夫なの！？",
        "language": "ja",
    },
    {
        "bucket": "jp_expressive",
        "text": "ふふっ、なるほどねー。意外とちゃんと考えてるじゃない。",
        "language": "ja",
    },
    # Length boundary: very short (<10 chars) and long (>45 chars)
    {
        "bucket": "jp_short",
        "text": "了解よ。",
        "language": "ja",
    },
    {
        "bucket": "jp_short",
        "text": "ちょっと待って！",
        "language": "ja",
    },
    {
        "bucket": "jp_long",
        "text": "仮にこの観測結果が偶然のノイズではなく再現性のある現象だとしたら、今までの前提条件を最初から見直す必要が出てくるけれど、それでも続ける覚悟はあるの？",
        "language": "ja",
    },
    # Cross-lingual / loanword mix
    {
        "bucket": "cross_lingual",
        "text": "PythonのスクリプトでAPIのレスポンスをJSON形式で保存しておいたわ。",
        "language": "ja",
    },
]


def _load_processed_records(processed_dir: Path) -> List[Dict[str, Any]]:
    manifest_path = processed_dir / "manifest.jsonl"
    if manifest_path.is_file():
        records: List[Dict[str, Any]] = []
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
        return records

    meta_path = processed_dir / "metadata.json"
    if meta_path.is_file():
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [r for r in payload if isinstance(r, dict)]
        if isinstance(payload, dict) and isinstance(payload.get("records"), list):
            return [r for r in payload["records"] if isinstance(r, dict)]

    raise FileNotFoundError(
        f"Neither manifest.jsonl nor metadata.json found in {processed_dir}"
    )


def _resolve_slice_wav(rec: Dict[str, Any], processed_dir: Path) -> Optional[Path]:
    filename = str(rec.get("filename") or "")
    if filename:
        cand = processed_dir / "slices" / filename
        if cand.is_file():
            return cand
    abs_path = rec.get("absolute_path")
    if isinstance(abs_path, str) and abs_path.strip():
        p = Path(abs_path)
        if p.is_file():
            return p
    return None


def _extract_text(rec: Dict[str, Any]) -> str:
    diag = rec.get("asr_diagnostics") if isinstance(rec.get("asr_diagnostics"), dict) else {}
    return str(diag.get("canonical_text") or diag.get("raw_text") or rec.get("text") or "").strip()


def _extract_lang(rec: Dict[str, Any], fallback: str = "ja") -> str:
    diag = rec.get("asr_diagnostics") if isinstance(rec.get("asr_diagnostics"), dict) else {}
    raw = rec.get("language") or diag.get("language") or diag.get("detected_language") or fallback
    code = normalize_language_code(str(raw))
    return fallback if code == "generic" else code


def build_eval_suite_from_processed(
    processed_dir: Path,
    output_dir: Path,
    *,
    character_id: Optional[str] = None,
    n_in_domain: int = 30,
    n_centroid: int = 30,
    include_jp_stress: bool = True,
    seed: int = 42,
    default_language: str = "ja",
    heldout_dir: Optional[Path] = None,
    train_lists: Tuple[Path, ...] = (),
    prompts_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a suite from separate recordings or an explicit validation split."""
    if heldout_dir is not None and not train_lists:
        raise ValueError("A held-out corpus requires training lists for the candidate models")
    processed_dir = Path(processed_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    records = _load_processed_records(processed_dir)
    char_tag = character_id or processed_dir.name

    gold_records: List[Tuple[Dict[str, Any], Path, str]] = []
    usable_records: List[Tuple[Dict[str, Any], Path, str]] = []
    for rec in records:
        qc = rec.get("qc") if isinstance(rec.get("qc"), dict) else {}
        wav = _resolve_slice_wav(rec, processed_dir)
        text = _extract_text(rec)
        if wav is None or not text:
            continue
        if qc.get("usable_for_training") is True or not qc:
            usable_records.append((rec, wav, text))
            if str(qc.get("tier") or "").upper() == "GOLD" or not qc:
                gold_records.append((rec, wav, text))

    pool = gold_records if gold_records else usable_records
    if not pool:
        raise RuntimeError(f"No usable audio+text records found in {processed_dir}")

    rng = random.Random(seed)

    excluded_texts = set()
    excluded_hashes = set()
    for train_list in train_lists:
        for line in train_list.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            name, _, lang, text = line.split("|", 3)
            excluded_texts.add(normalize_for_eval(text, language=lang))
            wav = train_list.parent / "raw" / name
            if not wav.is_file():
                wav = train_list.parent / name
            excluded_hashes.add(compute_file_sha256(wav))

    if heldout_dir is not None:
        heldout_dir = heldout_dir.resolve()
        if heldout_dir == processed_dir:
            raise ValueError("Held-out and training directories must differ")
        candidates = []
        for record in _load_processed_records(heldout_dir):
            wav = _resolve_slice_wav(record, heldout_dir)
            transcript = _extract_text(record)
            if wav and transcript and (record.get("qc") or {}).get("tier") == "GOLD":
                candidates.append((record, wav, transcript))
    else:
        candidates = [item for item in pool if str(item[0].get("split") or "").lower() == "val"]
        for rec, wav, text in usable_records:
            if str(rec.get("split") or "").lower() == "train":
                excluded_texts.add(normalize_for_eval(text, language=_extract_lang(rec, default_language)))
                excluded_hashes.add(compute_file_sha256(wav))

    rng.shuffle(candidates)
    # Round-robin across recording windows, with a seeded order within each window.
    groups: Dict[str, list] = {}
    for item in candidates:
        groups.setdefault(str(item[0].get("source_file") or ""), []).append(item)
    candidates = [
        group[index] for index in range(max(map(len, groups.values()), default=0))
        for group in groups.values() if index < len(group)
    ]
    eval_selected = []
    eval_wavs = set()
    eval_texts = set()
    eval_hashes = set()
    for rec, wav, text in candidates:
        if len(eval_selected) >= n_in_domain:
            break
        key = normalize_for_eval(text, language=_extract_lang(rec, default_language))
        digest = compute_file_sha256(wav)
        if not key or key in excluded_texts or key in eval_texts:
            continue
        if digest in excluded_hashes or digest in eval_hashes:
            continue
        eval_selected.append((rec, wav, text))
        eval_wavs.add(wav)
        eval_texts.add(key)
        eval_hashes.add(digest)
    if heldout_dir and len(eval_selected) < n_in_domain:
        raise ValueError(f"Only {len(eval_selected)} held-out clips for {n_in_domain} requested")

    remaining = [
        item for item in (candidates if heldout_dir else pool)
        if item[1] not in eval_wavs
        and normalize_for_eval(item[2], language=_extract_lang(item[0], default_language)) not in eval_texts
        and (not eval_hashes or compute_file_sha256(item[1]) not in eval_hashes)
    ]
    ref_candidates = [
        item
        for item in remaining
        if isinstance(item[0].get("qc"), dict) and item[0]["qc"].get("usable_for_reference") is True
    ]
    if not ref_candidates:
        ref_candidates = [
            item
            for item in remaining
            if 3.5 <= float(item[0].get("duration_sec") or 0.0) <= 8.0
        ]
    if not ref_candidates:
        ref_candidates = remaining

    def _ref_rank(item: Tuple[Dict[str, Any], Path, str]) -> Tuple[float, float]:
        rec = item[0]
        diag = rec.get("asr_diagnostics") if isinstance(rec.get("asr_diagnostics"), dict) else {}
        logprob = float(diag.get("avg_logprob") if diag.get("avg_logprob") is not None else -1.0)
        dur = float(rec.get("duration_sec") or 5.0)
        return (logprob, -abs(dur - 5.2))

    ref_item = max(ref_candidates, key=_ref_rank) if ref_candidates else None
    ref_wav_str = str(ref_item[1]) if ref_item is not None else None
    ref_text_str = ref_item[2] if ref_item is not None else None

    # 3. Pick centroid clips disjoint from eval_selected (and ref_item if enough remain)
    centroid_pool = [
        item for item in remaining if ref_item is None or item[1] != ref_item[1]
    ]
    rng.shuffle(centroid_pool)
    centroid_selected = centroid_pool[: max(0, int(n_centroid))]

    suite_rows: List[Dict[str, Any]] = []
    idx = 0
    for rec, wav, text in eval_selected:
        lang = _extract_lang(rec, fallback=default_language)
        suite_rows.append(
            {
                "utt_id": f"{char_tag}_val_{idx:04d}",
                "bucket": "in_domain_val",
                "text": text,
                "language": lang,
                "gt_wav": str(wav),
                "ref_wav": ref_wav_str,
                "ref_text": ref_text_str,
                "source_filename": wav.name,
                "source_file": rec.get("source_file"),
                "start_time_sec": rec.get("start_time_sec"),
                "end_time_sec": rec.get("end_time_sec"),
                "transcript_source": "unreviewed_asr",
                "evaluation_split": "heldout" if heldout_dir else "declared_val",
            }
        )
        idx += 1

    detected_primary_lang = (
        suite_rows[0]["language"] if suite_rows else normalize_language_code(default_language)
    )
    prompts = load_eval_suite(prompts_path) if prompts_path else (
        JAPANESE_STRESS_PROMPTS if include_jp_stress and detected_primary_lang == "ja" else []
    )
    if prompts:
        for s_idx, prompt in enumerate(prompts):
            key = normalize_for_eval(prompt["text"], language=prompt["language"])
            if not key or key in excluded_texts or key in eval_texts:
                continue
            eval_texts.add(key)
            suite_rows.append(
                {
                    "utt_id": f"{char_tag}_{prompt['bucket']}_{s_idx:02d}",
                    "bucket": prompt["bucket"],
                    "text": prompt["text"],
                    "language": prompt["language"],
                    "gt_wav": None,
                    "ref_wav": ref_wav_str,
                    "ref_text": ref_text_str,
                    "source_filename": None,
                    "transcript_source": "authored",
                    "evaluation_split": "authored",
                }
            )

    if not suite_rows:
        raise ValueError("Suite is empty. Supply held-out clips or authored prompts")
    suite_path = output_dir / "eval_suite.jsonl"
    suite_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in suite_rows) + "\n",
        encoding="utf-8",
    )

    centroid_payload = {
        "character_id": char_tag,
        "processed_dir": str(processed_dir),
        "heldout_dir": str(heldout_dir) if heldout_dir else None,
        "train_lists": {str(path.resolve()): compute_file_sha256(path) for path in train_lists},
        "ref_wav": ref_wav_str,
        "ref_text": ref_text_str,
        "centroid_wavs": [str(wav) for _, wav, _ in centroid_selected],
    }
    centroid_path = output_dir / "centroid_manifest.json"
    centroid_path.write_text(
        json.dumps(centroid_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "character_id": char_tag,
        "suite_path": str(suite_path),
        "centroid_manifest_path": str(centroid_path),
        "total_items": len(suite_rows),
        "in_domain_count": len(eval_selected),
        "stress_count": len(suite_rows) - len(eval_selected),
        "centroid_wav_count": len(centroid_selected),
        "ref_wav": ref_wav_str,
    }


def load_eval_suite(suite_path: Path) -> List[Dict[str, Any]]:
    """Load an evaluation suite from JSONL or JSON list."""
    suite_path = Path(suite_path)
    text = suite_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        payload = json.loads(text)
        return [row for row in payload if isinstance(row, dict)]
    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows
