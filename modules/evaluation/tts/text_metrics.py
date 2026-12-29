"""Axis 1: Intelligibility metrics (CER_surface, CER_reading, WER, FailRate) & cached eval ASR."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from modules.enrichment.lang_profiles import normalize_language_code
from modules.enrichment.schema import compute_file_sha256

_CER_LANGUAGES = frozenset({"ja", "zh", "ko"})
_BRACKETED_TAG_RE = re.compile(r"(?:\[.*?\]|【.*?】|♪.*?♪|<[^>]+>)")
_WHITESPACE_RE = re.compile(r"\s+")
_HTS_PHONEME_RE = re.compile(r"-([^+]+)\+")
_HTS_F_RE = re.compile(r"/F:(\d+)_(\d+)#[^@]*@(\d+)_")
_HTS_I_RE = re.compile(r"/I:[^@]*@(\d+)\+")

_PYOPENJTALK_CHECKED = False
_PYOPENJTALK_MOD: Optional[Any] = None


def _get_pyopenjtalk() -> Optional[Any]:
    """Lazily import pyopenjtalk if installed."""
    global _PYOPENJTALK_CHECKED, _PYOPENJTALK_MOD
    if not _PYOPENJTALK_CHECKED:
        _PYOPENJTALK_CHECKED = True
        try:
            import pyopenjtalk  # type: ignore[import-not-found]

            _PYOPENJTALK_MOD = pyopenjtalk
        except Exception:
            _PYOPENJTALK_MOD = None
    return _PYOPENJTALK_MOD


def is_pyopenjtalk_available() -> bool:
    """Return True when pyopenjtalk can be imported for Japanese Kanji->Kana reading."""
    return _get_pyopenjtalk() is not None


def levenshtein_counts(ref_tokens: Sequence[str], hyp_tokens: Sequence[str]) -> Dict[str, int]:
    """Compute exact Levenshtein edit distance and (sub, del, ins) counts via DP."""
    n = len(ref_tokens)
    m = len(hyp_tokens)
    if n == 0:
        return {"edits": m, "substitutions": 0, "deletions": 0, "insertions": m, "ref_len": 0}
    if m == 0:
        return {"edits": n, "substitutions": 0, "deletions": n, "insertions": 0, "ref_len": n}

    # dp[i][j] = (total_edits, substitutions, deletions, insertions)
    dp: List[List[Tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)
    ]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        r_tok = ref_tokens[i - 1]
        row = dp[i]
        prev_row = dp[i - 1]
        for j in range(1, m + 1):
            if r_tok == hyp_tokens[j - 1]:
                row[j] = prev_row[j - 1]
                continue
            sub_e, sub_s, sub_d, sub_ins = prev_row[j - 1]
            del_e, del_s, del_d, del_ins = prev_row[j]
            ins_e, ins_s, ins_d, ins_ins = row[j - 1]

            best = (sub_e + 1, sub_s + 1, sub_d, sub_ins)
            cand_del = (del_e + 1, del_s, del_d + 1, del_ins)
            cand_ins = (ins_e + 1, ins_s, ins_d, ins_ins + 1)
            if cand_del[0] < best[0]:
                best = cand_del
            if cand_ins[0] < best[0]:
                best = cand_ins
            row[j] = best

    edits, subs, dels, ins = dp[n][m]
    return {
        "edits": edits,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_len": n,
    }


def _strip_eval_punctuation(text: str, keep_spaces: bool) -> str:
    """Remove punctuation, symbols, and control characters for ASR/TTS scoring."""
    chars: List[str] = []
    for ch in text:
        if ch.isspace():
            if keep_spaces:
                chars.append(" ")
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S", "C", "Z"):
            if keep_spaces and ch not in ("'", "’"):
                chars.append(" ")
            continue
        chars.append(ch)
    out = "".join(chars)
    if keep_spaces:
        out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def normalize_for_eval(text: str, language: str = "ja") -> str:
    """Normalize text deterministically for CER/WER scoring."""
    if not text:
        return ""
    lang = normalize_language_code(language)
    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = _BRACKETED_TAG_RE.sub("", cleaned)

    if lang in _CER_LANGUAGES:
        if lang == "ja":
            cleaned = re.sub(r"(?<!\d)[〜～~]+(?!\d)", "ー", cleaned)
        return _strip_eval_punctuation(cleaned, keep_spaces=False)

    cleaned = cleaned.lower()
    return _strip_eval_punctuation(cleaned, keep_spaces=True)


def _hiragana_to_katakana(text: str) -> str:
    out: List[str] = []
    for ch in text:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            out.append(chr(code + 0x60))
        else:
            out.append(ch)
    return "".join(out)


def to_japanese_reading(text: str) -> Tuple[str, str]:
    """Convert Japanese text to Katakana reading.

    Returns ``(normalized_reading, backend_name)`` where ``backend_name`` is
    ``'pyopenjtalk'`` when installed, else ``'hiragana_to_katakana_fallback'``.
    """
    norm_surface = normalize_for_eval(text, language="ja")
    if not norm_surface:
        return "", "pyopenjtalk" if is_pyopenjtalk_available() else "hiragana_to_katakana_fallback"

    pyopenjtalk = _get_pyopenjtalk()
    if pyopenjtalk is not None:
        try:
            # Preserve decimal points and word boundaries through the phonetic conversion.
            source = unicodedata.normalize("NFKC", text)
            source = _BRACKETED_TAG_RE.sub("", source)
            source = re.sub(r"(?<!\d)[〜～~]+(?!\d)", "ー", source)
            kana = pyopenjtalk.g2p(source, kana=True)
            kana_clean = _strip_eval_punctuation(unicodedata.normalize("NFKC", str(kana)), keep_spaces=False)
            return _hiragana_to_katakana(kana_clean), "pyopenjtalk"
        except Exception:
            pass

    return _hiragana_to_katakana(norm_surface), "hiragana_to_katakana_fallback"


def extract_jp_accent_phrases(text: str) -> Optional[List[Dict[str, Any]]]:
    """Extract Tokyo Japanese accent phrases (mora counts & accent nuclei) via pyopenjtalk.

    Uses ``pyopenjtalk.extract_fullcontext`` to parse ``/F:<mora_count>_<accent_nucleus>``
    HTS full-context labels. Returns ``None`` safely if ``pyopenjtalk`` is unavailable or
    extraction fails.
    """
    pyopenjtalk = _get_pyopenjtalk()
    if pyopenjtalk is None:
        return None
    if not text or not str(text).strip():
        return []
    try:
        labels = pyopenjtalk.extract_fullcontext(str(text))
    except Exception:
        return None

    phrases: List[Dict[str, Any]] = []
    current_key: Optional[Tuple[int, int]] = None
    current_phrase: Optional[Dict[str, Any]] = None

    for label in labels:
        f_match = _HTS_F_RE.search(label)
        if not f_match:
            continue
        mora_count = int(f_match.group(1))
        accent_nucleus = int(f_match.group(2))
        phrase_in_bg = int(f_match.group(3))

        i_match = _HTS_I_RE.search(label)
        breath_group_idx = int(i_match.group(1)) if i_match else 1

        p_match = _HTS_PHONEME_RE.search(label)
        phoneme = p_match.group(1) if p_match else None
        if phoneme in (None, "sil", "pau"):
            continue

        key = (breath_group_idx, phrase_in_bg)
        if key != current_key or current_phrase is None:
            current_key = key
            current_phrase = {
                "phrase_index": len(phrases),
                "breath_group_index": breath_group_idx,
                "mora_count": mora_count,
                "accent_nucleus": accent_nucleus,
                "phonemes": [phoneme],
            }
            phrases.append(current_phrase)
        else:
            current_phrase["phonemes"].append(phoneme)

    return phrases


def compute_intelligibility_metrics(
    reference: str,
    hypothesis: str,
    language: str = "ja",
    catastrophic_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute surface CER/WER and (for Japanese) reading-level CER."""
    lang = normalize_language_code(language)
    ref_norm = normalize_for_eval(reference, language=lang)
    hyp_norm = normalize_for_eval(hypothesis, language=lang)

    char_counts = levenshtein_counts(list(ref_norm), list(hyp_norm))
    if char_counts["ref_len"] > 0:
        cer_surface: Optional[float] = char_counts["edits"] / char_counts["ref_len"]
    else:
        cer_surface = 0.0 if len(hyp_norm) == 0 else None

    if lang in _CER_LANGUAGES:
        word_counts = char_counts
        wer: Optional[float] = cer_surface
    else:
        ref_words = ref_norm.split() if ref_norm else []
        hyp_words = hyp_norm.split() if hyp_norm else []
        word_counts = levenshtein_counts(ref_words, hyp_words)
        wer = (
            word_counts["edits"] / word_counts["ref_len"]
            if word_counts["ref_len"] > 0
            else (0.0 if len(hyp_words) == 0 else None)
        )

    cer_reading: Optional[float] = None
    reading_edits: Optional[int] = None
    reading_ref_len: Optional[int] = None
    reading_backend: Optional[str] = None
    if lang == "ja":
        ref_read, reading_backend = to_japanese_reading(reference)
        hyp_read, _ = to_japanese_reading(hypothesis)
        read_counts = levenshtein_counts(list(ref_read), list(hyp_read))
        reading_edits = read_counts["edits"]
        reading_ref_len = read_counts["ref_len"]
        cer_reading = (
            read_counts["edits"] / read_counts["ref_len"]
            if read_counts["ref_len"] > 0
            else (0.0 if len(hyp_read) == 0 else None)
        )

    primary_err = cer_surface if lang in _CER_LANGUAGES else wer
    catastrophic_failure = bool(
        primary_err is not None
        and math.isfinite(primary_err)
        and primary_err > catastrophic_threshold
    )

    return {
        "language": lang,
        "ref_norm": ref_norm,
        "hyp_norm": hyp_norm,
        "cer_surface": round(cer_surface, 6) if cer_surface is not None else None,
        "cer_edits": char_counts["edits"],
        "cer_ref_len": char_counts["ref_len"],
        "cer_reading": round(cer_reading, 6) if cer_reading is not None else None,
        "reading_edits": reading_edits,
        "reading_ref_len": reading_ref_len,
        "reading_backend": reading_backend,
        "wer": round(wer, 6) if wer is not None else None,
        "wer_edits": word_counts["edits"],
        "wer_ref_len": word_counts["ref_len"],
        "catastrophic_failure": catastrophic_failure,
    }


class CachedEvalTranscriber:
    """SHA-256 disk-cached ASR wrapper for reproducible TTS intelligibility evaluation."""

    def __init__(
        self,
        model_size: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        language: Optional[str] = "ja",
        beam_size: int = 5,
        cache_path: Optional[Path] = None,
        transcriber: Optional[Any] = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._transcriber = transcriber
        self._owns_transcriber = transcriber is None
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._dirty = False

        if self.cache_path is not None and self.cache_path.is_file():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._cache = raw
            except (OSError, json.JSONDecodeError):
                self._cache = {}

    def _ensure_transcriber(self) -> Any:
        if self._transcriber is None:
            from modules.enrichment.asr import HardenedWhisperTranscriber

            effective_device = self.device
            if effective_device == "cuda":
                try:
                    import torch

                    if not torch.cuda.is_available():
                        effective_device = "cpu"
                except Exception:
                    effective_device = "cpu"

            self._transcriber = HardenedWhisperTranscriber(
                model_size=self.model_size,
                device=effective_device,
                compute_type=self.compute_type,
                language=self.language,
                beam_size=self.beam_size,
            )
        return self._transcriber

    def _cache_key(self, audio_sha256: str, lang: Optional[str]) -> str:
        norm_lang = normalize_language_code(lang) if lang else "auto"
        return f"{audio_sha256}:{self.model_size}:{self.compute_type}:{self.beam_size}:{norm_lang}"

    def transcribe(
        self,
        wav_path: Path,
        duration_sec: float = 0.0,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Transcribe wav_path using cache when unchanged; returns asr_diagnostics dict."""
        resolved_lang = language or self.language
        sha = compute_file_sha256(wav_path)
        key = self._cache_key(sha, resolved_lang)
        cached = self._cache.get(key)
        if isinstance(cached, dict):
            return cached

        tr = self._ensure_transcriber()
        if self._owns_transcriber:
            normalized = normalize_language_code(resolved_lang) if resolved_lang else "generic"
            tr.language = None if normalized == "generic" else normalized
        diag = tr.transcribe_file(wav_path, duration_sec=duration_sec)
        self._cache[key] = diag
        self._dirty = True
        return diag

    def save_cache(self) -> None:
        if self.cache_path is None or not self._dirty:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.cache_path)
        self._dirty = False

    def release(self) -> None:
        self.save_cache()
        if self._transcriber is not None and hasattr(self._transcriber, "release"):
            self._transcriber.release()
        self._transcriber = None


def _pick_onnx_file(model_dir: Path, prefix: str) -> Optional[Path]:
    """Locate an ONNX artifact matching ``{prefix}*.onnx`` inside model_dir."""
    direct = sorted(model_dir.glob(f"{prefix}*.onnx"))
    candidates = direct if direct else sorted(model_dir.rglob(f"{prefix}*.onnx"))
    if not candidates:
        return None
    non_int8 = [p for p in candidates if ".int8." not in p.name]
    return non_int8[0] if non_int8 else candidates[0]


class CachedReazonSpeechK2Transcriber:
    """CPU-only secondary Japanese ASR wrapper using ReazonSpeech-k2-v2 via sherpa-onnx.

    Strictly CPU (0 GB VRAM), SHA-256 disk-cached, and degrades gracefully
    (``available=False``) when ``sherpa_onnx`` or model weights are unavailable.
    """

    PAD_SECONDS: float = 0.9
    _CACHE_BACKEND_KEY: str = "reazonspeech-k2-v2-pad09"

    def __init__(
        self,
        cache_path: Optional[Path] = None,
        model_dir: Optional[Path] = None,
        num_threads: int = 2,
        transcribe_fn: Optional[Callable[[Path], Optional[str]]] = None,
    ) -> None:
        self.backend_name = "reazonspeech-k2"
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.num_threads = max(1, int(num_threads))
        self._transcribe_fn = transcribe_fn
        self._recognizer: Optional[Any] = None
        self.available = False
        self.unavailable_reason: Optional[str] = None
        self._cache: Dict[str, Any] = {}
        self._dirty = False

        if self.cache_path is not None and self.cache_path.is_file():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._cache = raw
            except (OSError, json.JSONDecodeError):
                self._cache = {}

        if transcribe_fn is not None:
            self.available = True
            return

        self._init_sherpa_recognizer()

    def _resolve_model_dir(self) -> Path:
        if self.model_dir is not None:
            return self.model_dir
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        try:
            return Path(
                snapshot_download(
                    "reazon-research/reazonspeech-k2-v2",
                    local_files_only=True,
                )
            )
        except Exception:
            return Path(
                snapshot_download(
                    "reazon-research/reazonspeech-k2-v2",
                    allow_patterns=[
                        "tokens.txt",
                        "encoder*.onnx",
                        "decoder*.onnx",
                        "joiner*.onnx",
                    ],
                    ignore_patterns=["*.int8.onnx"],
                )
            )

    def _init_sherpa_recognizer(self) -> None:
        try:
            import sherpa_onnx  # type: ignore[import-not-found]
        except Exception as exc:
            self.available = False
            self.unavailable_reason = f"Install sherpa-onnx ({type(exc).__name__}: {exc})"
            return

        try:
            resolved_dir = self._resolve_model_dir()
            if not resolved_dir.is_dir():
                raise FileNotFoundError(f"Model directory not found: {resolved_dir}")

            encoder_path = _pick_onnx_file(resolved_dir, "encoder")
            decoder_path = _pick_onnx_file(resolved_dir, "decoder")
            joiner_path = _pick_onnx_file(resolved_dir, "joiner")
            tokens_direct = sorted(resolved_dir.glob("tokens.txt"))
            tokens_candidates = tokens_direct if tokens_direct else sorted(resolved_dir.rglob("tokens.txt"))
            tokens_path = tokens_candidates[0] if tokens_candidates else None

            missing = [
                name
                for name, p in (
                    ("encoder*.onnx", encoder_path),
                    ("decoder*.onnx", decoder_path),
                    ("joiner*.onnx", joiner_path),
                    ("tokens.txt", tokens_path),
                )
                if p is None
            ]
            if missing:
                raise FileNotFoundError(
                    f"Missing ReazonSpeech-k2 files in {resolved_dir}: {', '.join(missing)}"
                )

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                tokens=str(tokens_path),
                encoder=str(encoder_path),
                decoder=str(decoder_path),
                joiner=str(joiner_path),
                num_threads=self.num_threads,
                sample_rate=16000,
                feature_dim=80,
                decoding_method="greedy_search",
                provider="cpu",
            )
            self.model_dir = resolved_dir
            self.available = True
        except Exception as exc:
            self.available = False
            self.unavailable_reason = (
                f"ReazonSpeech-k2 unavailable ({type(exc).__name__}: {exc})"
            )

    def _cache_key(self, audio_sha256: str) -> str:
        return f"{audio_sha256}:{self._CACHE_BACKEND_KEY}"

    def transcribe(self, wav_path: Path) -> Optional[str]:
        """Transcribe wav_path using CPU ReazonSpeech-k2 with SHA-256 disk caching."""
        if not self.available:
            return None
        sha = compute_file_sha256(wav_path)
        key = self._cache_key(sha)
        if key in self._cache:
            cached = self._cache[key]
            if isinstance(cached, dict):
                return str(cached.get("text", ""))
            return str(cached)

        if self._transcribe_fn is not None:
            raw_text = self._transcribe_fn(wav_path)
            text = "" if raw_text is None else str(raw_text)
        else:
            import numpy as np

            from .audio_metrics import load_mono_wav

            audio_16k, _ = load_mono_wav(wav_path, target_sr=16000)
            if len(audio_16k) == 0:
                text = ""
            else:
                pad_samples = int(self.PAD_SECONDS * 16000)
                padded = np.pad(audio_16k, pad_samples, mode="constant")
                stream = self._recognizer.create_stream()
                stream.accept_waveform(16000, padded)
                self._recognizer.decode_stream(stream)
                text = str(getattr(stream.result, "text", "") or "").strip()

        self._cache[key] = {"text": text, "backend": self._CACHE_BACKEND_KEY}
        self._dirty = True
        return text

    def save_cache(self) -> None:
        if self.cache_path is None or not self._dirty:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.cache_path)
        self._dirty = False

    def release(self) -> None:
        self.save_cache()
        self._recognizer = None
