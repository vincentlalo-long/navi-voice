"""Gradio demo Space for Japanese Character TTS (Style-BERT-VITS2 JP-Extra)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

import gradio as gr
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp import bert_models
from style_bert_vits2.tts_model import TTSModel

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BERT_MODEL_ID = "ku-nlp/deberta-v2-large-japanese-char-wwm"
MAX_TEXT_CHARS = 150

CHARACTERS: Dict[str, dict] = {
    "Makise Kurisu (5 styles)": {
        "repo_id": "vincentlalo/makise-kurisu-sbv2",
        "weights": "kurisu_e20_s8340.safetensors",
        "styles": ["Neutral", "Gentle", "Flustered", "Agitated", "Playful"],
        "default_text": "べ、別に……あなたのためにやったわけじゃないんだからね。",
        "note": "126.4 min GOLD · UTMOSv2 2.645 · 5 supervised emotion styles",
    },
    "Shokuhou Misaki": {
        "repo_id": "vincentlalo/shokuhou-misaki-sbv2",
        "weights": "misaki_e50_s5700.safetensors",
        "styles": ["Neutral"],
        "default_text": "あらあら、そんなに慌ててどうしたのかしら？",
        "note": "31.5 min GOLD+SILVER · group EBU R128 · UTMOSv2 2.668",
    },
    "Misaka Mikoto": {
        "repo_id": "vincentlalo/misaka-mikoto-sbv2",
        "weights": "mikoto_e60_s4440.safetensors",
        "styles": ["Neutral"],
        "default_text": "私に任せなさい！このぐらい、どうってことないわよ。",
        "note": "18.4 min GOLD+SILVER · Whisper CER 2.12% · ReDimNet margin +0.245",
    },
    "Suzumiya Haruhi": {
        "repo_id": "vincentlalo/suzumiya-haruhi-sbv2",
        "weights": "haruhi_e30_s7650.safetensors",
        "styles": ["Neutral"],
        "default_text": "ちょっとキョン、ぼーっとしてないで早く準備しなさいよ！",
        "note": "87.1 min GOLD · Reazon-k2 CER 2.43% · ReDimNet margin +0.238",
    },
}

_LOCK = threading.Lock()
_BERT_LOADED = False
_ACTIVE_CHAR: str | None = None
_ACTIVE_MODEL: TTSModel | None = None


def _ensure_bert() -> None:
    global _BERT_LOADED
    if not _BERT_LOADED:
        bert_models.load_model(Languages.JP, BERT_MODEL_ID)
        bert_models.load_tokenizer(Languages.JP, BERT_MODEL_ID)
        _BERT_LOADED = True


def _get_model(character_label: str) -> TTSModel:
    global _ACTIVE_CHAR, _ACTIVE_MODEL
    _ensure_bert()
    if _ACTIVE_CHAR == character_label and _ACTIVE_MODEL is not None:
        return _ACTIVE_MODEL

    spec = CHARACTERS[character_label]
    repo_id = spec["repo_id"]
    model_path = Path(hf_hub_download(repo_id=repo_id, filename=spec["weights"]))
    config_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json"))
    style_path = Path(hf_hub_download(repo_id=repo_id, filename="style_vectors.npy"))

    _ACTIVE_MODEL = None
    model = TTSModel(
        model_path=model_path,
        config_path=config_path,
        style_vec_path=style_path,
        device=DEVICE,
    )
    _ACTIVE_CHAR = character_label
    _ACTIVE_MODEL = model
    return model


def on_character_change(character_label: str):
    spec = CHARACTERS[character_label]
    styles: List[str] = spec["styles"]
    return (
        gr.update(choices=styles, value=styles[0], interactive=len(styles) > 1),
        gr.update(value=1.0 if len(styles) == 1 else 2.0, interactive=len(styles) > 1),
        f"**Model:** [`{spec['repo_id']}`](https://huggingface.co/{spec['repo_id']}) — {spec['note']}",
    )


def synthesize(
    character_label: str,
    text: str,
    style: str,
    style_weight: float,
    length: float,
    sdp_ratio: float,
) -> Tuple[Tuple[int, np.ndarray], str]:
    clean_text = (text or "").strip()
    if not clean_text:
        raise gr.Error("Please enter Japanese text to synthesize.")
    if len(clean_text) > MAX_TEXT_CHARS:
        raise gr.Error(f"Text is too long ({len(clean_text)} chars). Maximum is {MAX_TEXT_CHARS} characters.")

    spec = CHARACTERS[character_label]
    chosen_style = style if style in spec["styles"] else spec["styles"][0]
    effective_sw = 1.0 if chosen_style == "Neutral" else float(style_weight)

    t0 = time.perf_counter()
    with _LOCK:
        model = _get_model(character_label)
        sr, audio = model.infer(
            text=clean_text,
            language=Languages.JP,
            style=chosen_style,
            style_weight=effective_sw,
            sdp_ratio=float(sdp_ratio),
            noise=0.6,
            noise_w=0.8,
            length=float(length),
        )
    elapsed = time.perf_counter() - t0
    dur = len(audio) / float(sr)
    status = (
        f"Synthesized **{dur:.2f}s** audio in **{elapsed:.2f}s** "
        f"(RTF `{elapsed / max(dur, 1e-6):.2f}`, device `{DEVICE}`, style `{chosen_style}` @ `{effective_sw:.1f}`)."
    )
    return (sr, audio), status


EXAMPLES = [
    ["Makise Kurisu (5 styles)", "おはよう。実験の準備はもうできているの？", "Neutral", 1.0, 1.0, 0.2],
    ["Makise Kurisu (5 styles)", "べ、別に……あなたのためにやったわけじゃないんだからね。", "Flustered", 2.5, 1.0, 0.2],
    ["Makise Kurisu (5 styles)", "大丈夫、大丈夫。ゆっくり息を吐いて落ち着いて。", "Gentle", 2.5, 1.0, 0.2],
    ["Shokuhou Misaki", "あらあら、そんなに慌ててどうしたのかしら？", "Neutral", 1.0, 1.0, 0.2],
    ["Misaka Mikoto", "私に任せなさい！このぐらい、どうってことないわよ。", "Neutral", 1.0, 1.0, 0.2],
    ["Suzumiya Haruhi", "ちょっとキョン、ぼーっとしてないで早く準備しなさいよ！", "Neutral", 1.0, 1.0, 0.2],
]

with gr.Blocks(title="Japanese Character TTS (Style-BERT-VITS2)") as demo:
    gr.Markdown(
        "# Japanese Character TTS — Style-BERT-VITS2 (JP-Extra)\n"
        "Interactive CPU demo for 4 fine-tuned Japanese character voice models built with "
        "[`navi-voice`](https://github.com/vincentlalo-long/navi-voice). "
        "Running on free CPU Basic hardware (first load takes ~15–30s; each sentence takes ~2–6s)."
    )

    with gr.Row():
        with gr.Column(scale=3):
            char_dd = gr.Dropdown(
                label="Character",
                choices=list(CHARACTERS.keys()),
                value="Makise Kurisu (5 styles)",
            )
            char_info = gr.Markdown(
                f"**Model:** [`vincentlalo/makise-kurisu-sbv2`](https://huggingface.co/vincentlalo/makise-kurisu-sbv2) — "
                f"{CHARACTERS['Makise Kurisu (5 styles)']['note']}"
            )
            text_tb = gr.Textbox(
                label=f"Japanese Text (max {MAX_TEXT_CHARS} chars)",
                value=CHARACTERS["Makise Kurisu (5 styles)"]["default_text"],
                lines=3,
                placeholder="日本語のテキストを入力してください...",
            )
            with gr.Row():
                style_dd = gr.Dropdown(
                    label="Style (Kurisu supports 5 emotion styles)",
                    choices=CHARACTERS["Makise Kurisu (5 styles)"]["styles"],
                    value="Flustered",
                )
                style_w = gr.Slider(
                    label="Style Weight",
                    minimum=0.0,
                    maximum=3.0,
                    step=0.1,
                    value=2.5,
                )
            with gr.Row():
                length_sl = gr.Slider(
                    label="Length (lower = faster)",
                    minimum=0.7,
                    maximum=1.4,
                    step=0.05,
                    value=1.0,
                )
                sdp_sl = gr.Slider(
                    label="SDP Ratio (prosody randomness)",
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    value=0.2,
                )
            gen_btn = gr.Button("Generate Speech", variant="primary")

        with gr.Column(scale=2):
            audio_out = gr.Audio(label="Synthesized Audio", type="numpy")
            status_md = gr.Markdown("Ready.")

    gr.Examples(
        examples=EXAMPLES,
        inputs=[char_dd, text_tb, style_dd, style_w, length_sl, sdp_sl],
    )

    gr.Markdown(
        "---\n"
        "**Disclaimer:** Unofficial, fan-made checkpoints for **non-commercial research and personal demonstration only**. "
        "Do not use to impersonate real individuals or voice actors, or for commercial/deceptive/unlawful purposes. "
        "All character and voice rights belong to their respective owners."
    )

    char_dd.change(
        fn=on_character_change,
        inputs=[char_dd],
        outputs=[style_dd, style_w, char_info],
    )
    gen_btn.click(
        fn=synthesize,
        inputs=[char_dd, text_tb, style_dd, style_w, length_sl, sdp_sl],
        outputs=[audio_out, status_md],
    )

if __name__ == "__main__":
    demo.queue(max_size=10).launch()
