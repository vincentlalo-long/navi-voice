# Speaker & Language Profiles

This directory stores speaker-, domain-, and language-specific configuration overlays that merge recursively on top of `configs/default_config.json`.

> **Note**: Custom `*.json` profiles in this directory (except `profile.example.json`) are ignored by Git to keep private speaker data and copyrighted scripts out of version control.

---

## Quick Start

1. Copy `configs/profiles/profile.example.json` to a new profile file (or create one from the examples below):
   ```bash
   cp configs/profiles/profile.example.json configs/profiles/my_speaker.json
   ```
2. Edit `speaker`, `asr`, `emotion_rules`, and any optional `enrichment` overrides for your speaker/corpus.
3. Run the pipeline with `--profile <name>` (resolved to `configs/profiles/<name>.json`) or `--profile <path/to/profile.json>`:
   ```bash
   .venv/bin/python scripts/voice_dataset_miner.py --profile my_speaker
   ```
   - Outputs are isolated under `datasets/processed/<slicer>/<profile_stem>/` so profiles never overwrite one another.
   - To re-run prosody, tagging, QC, and exports after editing `emotion_rules` or `enrichment.*` without re-running Whisper ASR:
     ```bash
     .venv/bin/python scripts/voice_dataset_miner.py --profile my_speaker --retag-only
     ```

---

## Multilingual Configuration (`speaker.language` + `asr.language`)

Set both `speaker.language` and `asr.language` in your profile (or pass `--language <code>` on the CLI to override `asr.language`):

- `speaker.language` sets the speaker language column in `.list` files (`dataset.list`, `dataset_gold.list`, `train.list`, `val.list`), `manifest.jsonl`, and the `{language}` label in `style_prompt` (e.g., `"JA"` -> `"Japanese"`, `"EN"` -> `"English"`, `"VI"` -> `"Vietnamese"`, `"ZH"` -> `"Chinese"`, `"KO"` -> `"Korean"`).
- `asr.language` selects the Faster-Whisper decoding language and automatically activates the matching registered language profile for:
  1. **Text canonicalization** (`canonicalize_text`): NFKC normalization, language-specific non-speech parenthetical tag removal, and CJK (`…`, `！`, `？`) vs. ASCII (`...`, `!`, `?`) punctuation normalization.
  2. **Phonetic unit & speaking-rate estimation** (`compute_speaking_rates`): language-appropriate `unit_type` and `effective_unit_rate`.
  3. **Bag-of-Hallucinations (BOH) defaults**: language-specific YouTube/subtitle hallucination substrings combined with common cross-lingual entries (`Amara.org`, `Subtitles by`).
  4. **Speaking-rate QC bounds**: automatic `asr`, `gold`, and `silver` rate thresholds whenever those keys remain `null` in `configs/default_config.json`.
- **ASR cache provenance**: `provenance.asr_language` is recorded alongside `audio_sha256` and `asr_model`. Changing `asr.language` safely invalidates stale cached ASR records instead of reusing mismatched transcripts.

### Registered Language Profiles

| Code | Aliases / BCP-47 | `unit_type` | Punctuation | ASR CPS (`min`–`max`) | ASR `max_effective_unit_rate` | Gold CPS (`min`–`max`) | Silver CPS (`min`–`max`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ja` | `jp`, `jpn` | `mora` | `cjk` | `1.2` – `18.0` | `25.0` | `2.0` – `15.0` | `1.2` – `18.0` |
| `en` | `eng`, `en-US`, … | `syllable_est` | `ascii` | `3.0` – `32.0` | `14.0` | `5.0` – `28.0` | `3.0` – `32.0` |
| `vi` | `vie`, `vi-VN` | `syllable` | `ascii` | `2.5` – `30.0` | `12.0` | `4.0` – `26.0` | `2.5` – `30.0` |
| `zh` | `zho`, `chi`, `cmn` | `hanzi_syllable` | `cjk` | `1.0` – `12.0` | `14.0` | `1.5` – `10.0` | `1.0` – `12.0` |
| `ko` | `kor` | `hangul_syllable` | `ascii` | `1.2` – `14.0` | `16.0` | `1.8` – `12.0` | `1.2` – `14.0` |
| `auto` / `generic` | `unknown`, `und`, unlisted ISO | `syllable_est` | `ascii` | `3.0` – `32.0` | `14.0` | `5.0` – `28.0` | `3.0` – `32.0` |

> **Auto-detection (`"asr": {"language": "auto"}`)**: Faster-Whisper runs with `language=None`, records `detected_language` and `language_probability`, and selects the matching registered language profile per utterance (falling back to `generic` when unlisted). Note that `WhisperXSlicer` (`--slicer whisper` / `hybrid`) supports both CJK (`。！？`) and ASCII (`. ! ?`) sentence boundaries while protecting common abbreviations (`Mr.`, `Dr.`, `e.g.`, etc.) and decimals; if `asr.language` is `"auto"`, `WhisperXSlicer` honors `audio.language` when explicitly configured or passes `language=None` for automatic language detection.

---

## Optional Phase 3 Enrichment Overrides

All knobs below live under `"enrichment"` in `configs/default_config.json` and can be selectively overridden in any profile JSON.

### 1. ASR & QC Gates (`enrichment.qc_gates`)

- **`enrichment.qc_gates.asr.extra_boh_substrings`** (default: `[]`)
  Appends custom case-insensitive hallucination phrases (e.g., podcast intros, channel sign-offs, sponsor tags) to the active language profile's BOH list.
- **`enrichment.qc_gates.asr.enable_iqr_rate_filter`** (default: `false`)
  Enables an optional Emilia-style per-speaker Tukey IQR outlier gate on `effective_unit_rate`, flagging outliers with `ASR_IQR_RATE_OUTLIER`.
  - `iqr_multiplier` (default: `1.5`): fences are `[Q1 - k*IQR, Q3 + k*IQR]`.
  - `iqr_min_samples` (default: `20`): minimum valid utterances per speaker required before computing fences.
- **Language-ID & explicit rate overrides**:
  - `min_language_probability` (default: `null`): when set (e.g., `0.7`), flags utterances below the threshold with `ASR_LOW_LANG_PROB`.
  - `enforce_expected_language` (default: `false`): when `true` and a concrete language is configured, flags mismatches with `ASR_LANG_MISMATCH`.
  - `min_effective_cps`, `max_effective_cps`, `max_effective_unit_rate` (all `null` in `default_config.json` to inherit language profile defaults; explicit numbers override them). `gold` and `silver` sections also support `min_effective_cps` and `max_effective_cps` (`null` by default).

### 2. Prosody Extraction & Binning (`enrichment.prosody`)

- `f0_min_hz` (default: `75.0`), `f0_max_hz` (default: `550.0`): pitch search bounds in Hz (e.g., `60.0`–`380.0` for lower male voices, `100.0`–`650.0` for high female/character voices).
- `min_voiced_fraction_for_pitch_bins` (default: `0.15`): slices below this voiced fraction receive `pitch_bin = "unvoiced"`.
- `bin_edges` (default: `[20.0, 80.0]`): strictly increasing speaker percentile cutoffs in `[0.0, 100.0]`.
- `bin_labels` (default: `["low", "normal", "high"]`): must contain `len(bin_edges) + 1` labels (e.g., 5-bin `[10.0, 30.0, 70.0, 90.0]` with `["very_low", "low", "normal", "high", "very_high"]`).

### 3. Domain-Agnostic Classifier (`emotion_rules` & `enrichment.classifier`)

Define any domain-specific categories under `emotion_rules` (podcasts, audiobooks, narration, gaming, character voice acting) with `label`, `keywords`, optional `whisper_threshold_db` / `whisper_label`, `acoustic_hints`, and `default_label` (fallback: `"Neutral/Dialogue"`). If `acoustic_hints` is omitted, `CategoryClassifier` recognizes common category key stems (`high_emotion`, `angry`/`agitated`, `defensive`/`flustered`, `excited`, `joy`/`happy`, `sad`/`melancholy`, `gentle`/`calm`/`soft`/`warm`, `fear`/`anxious`, `intellectual`/`analytical`/`serious`, `playful`/`teasing`, `sarcastic`); custom category names can provide explicit `acoustic_hints` directly.

Configurable `enrichment.classifier` thresholds and weights (defaults from `configs/default_config.json`):
- Delivery detection: `whisper_rms_db` (`-32.0`), `loud_rms_db` (`-14.0`), `loud_centroid_hz` (`1800.0`)
- Fusion & abstention: `lexical_weight` (`0.60`), `prosody_weight` (`0.40`), `secondary_threshold` (`0.22`), `tie_min_raw_score` (`0.25`), `tie_margin` (`0.08`), `abstain_on_pitch_energy_contradiction` (`true`)
- Semitone arousal scaling: `arousal_f0_iqr_st_scale` (`8.0`), `arousal_rate_min` (`2.0`), `arousal_rate_span` (`10.0`)

### 4. Dataset Packager (`enrichment.packager`)

- `val_ratio` (`0.05`), `block_size` (`20`), `seed` (`42`): leakage-safe contiguous-block validation split controls.
- `top_candidates_per_cat` (`8`), `active_per_cat` (`3`): two-stage reference prompt curation counts.
- `reference_target_duration_sec` (default: `null`): ideal duration (in seconds) used to score reference prompt candidates. When `null`, uses the midpoint of `enrichment.qc_gates.gold.reference_min_duration_sec` (`3.5`) and `reference_max_duration_sec` (`8.0`) if customized, or `5.2`s otherwise.
- `style_prompt_template` (default: `"{language} speaker, {category} tone, {delivery} delivery, {pitch} pitch, {speed} speed, {energy} energy."`): format string used in `manifest.jsonl`. Supports `{language}`, `{category}`, `{delivery}`, `{pitch}`, `{speed}`, and `{energy}`.

---

## Example Profiles

### Example 1: English Audiobook / Podcast Narrator (5-Bin Prosody + Custom BOH + IQR Filter)

```json
{
  "speaker": {
    "name": "NarratorEN",
    "language": "EN",
    "file_prefix": "narrator"
  },
  "asr": {
    "language": "en"
  },
  "enrichment": {
    "qc_gates": {
      "asr": {
        "extra_boh_substrings": ["This episode is brought to you by", "Visit our website"],
        "enable_iqr_rate_filter": true,
        "iqr_multiplier": 1.5,
        "iqr_min_samples": 20,
        "min_language_probability": 0.75,
        "enforce_expected_language": true
      },
      "gold": {
        "reference_min_duration_sec": 4.0,
        "reference_max_duration_sec": 9.0
      }
    },
    "prosody": {
      "f0_min_hz": 65.0,
      "f0_max_hz": 400.0,
      "bin_edges": [10.0, 30.0, 70.0, 90.0],
      "bin_labels": ["very_low", "low", "normal", "high", "very_high"]
    },
    "classifier": {
      "whisper_rms_db": -34.0,
      "loud_rms_db": -12.0,
      "abstain_on_pitch_energy_contradiction": true
    },
    "packager": {
      "reference_target_duration_sec": 6.5,
      "style_prompt_template": "[{language}] {category} ({delivery}) | pitch={pitch}, speed={speed}, energy={energy}"
    }
  },
  "emotion_rules": {
    "calm_narration": {
      "label": "Narration/Calm",
      "keywords": ["however", "meanwhile", "in fact"],
      "acoustic_hints": {
        "pitch": ["low", "normal"],
        "speed": ["normal", "slow"],
        "energy": ["normal", "low"],
        "valence": 0.1,
        "punctuation": []
      }
    },
    "urgent_dramatic": {
      "label": "Narration/Dramatic",
      "keywords": ["suddenly", "warning", "look out", "!"],
      "acoustic_hints": {
        "pitch": ["high", "very_high"],
        "speed": ["fast", "normal"],
        "energy": ["high", "very_high"],
        "valence": -0.25,
        "punctuation": ["!"]
      }
    },
    "default_label": "Neutral/Narration"
  }
}
```

### Example 2: Vietnamese Conversational Speaker

```json
{
  "speaker": {
    "name": "SpeakerVI",
    "language": "VI",
    "file_prefix": "spk_vi"
  },
  "asr": {
    "language": "vi"
  },
  "enrichment": {
    "qc_gates": {
      "asr": {
        "extra_boh_substrings": ["Xem thêm tại", "Bấm chuông thông báo"]
      }
    }
  },
  "emotion_rules": {
    "gentle_warm": {
      "label": "Warm/Conversational",
      "keywords": ["cảm ơn", "không sao đâu", "nhé", "ạ"],
      "acoustic_hints": {
        "pitch": ["normal", "low"],
        "speed": ["normal", "slow"],
        "energy": ["normal", "low"],
        "valence": 0.4,
        "punctuation": ["..."]
      }
    },
    "excited_cheerful": {
      "label": "Excited/Emphasis",
      "keywords": ["tuyệt vời", "thật hả", "!"],
      "acoustic_hints": {
        "pitch": ["high"],
        "speed": ["fast", "normal"],
        "energy": ["high", "normal"],
        "valence": 0.55,
        "punctuation": ["!", "?"]
      }
    },
    "default_label": "Neutral/Dialogue"
  }
}
```

### Example 3: Multilingual Auto-Detect Profile (`ja` / `zh` / `ko` / `en`)

```json
{
  "speaker": {
    "name": "MultilingualSpeaker",
    "language": "auto",
    "file_prefix": "multi"
  },
  "asr": {
    "language": "auto"
  },
  "enrichment": {
    "qc_gates": {
      "asr": {
        "min_language_probability": 0.65,
        "enable_iqr_rate_filter": true
      }
    }
  }
}
```
