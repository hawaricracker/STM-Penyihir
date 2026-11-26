"""Gradio preview: live streaming STT triggers a CSS/SVG fireball on 'fire', 'ball', or 'fireball'."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import sherpa_onnx

TARGET_SAMPLE_RATE = 16000
VAD_WINDOW_SIZE = 512
PRE_ROLL_SAMPLES = int(0.3 * TARGET_SAMPLE_RATE)
MIN_STREAM_SAMPLES = int(0.3 * TARGET_SAMPLE_RATE)
MAX_WINDOW_SAMPLES = int(8.0 * TARGET_SAMPLE_RATE)
SILENCE_FLUSH_SAMPLES = int(0.8 * TARGET_SAMPLE_RATE)

WHISPER_DIR_NAME = "sherpa-onnx-whisper-tiny.en"
VAD_FILE_NAME = "silero_vad.onnx"
FIREBALL_PATTERN = re.compile(r"\b(?:fire\s*balls?|fire|balls?)\b")


def resolve_models_dir() -> Path:
    """Locate the directory containing Silero VAD and Whisper tiny.en models."""
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "models",
        base_dir.parent / "sherpa-stt-preview" / "models",
    ]
    for candidate in candidates:
        if (candidate / VAD_FILE_NAME).is_file() and (candidate / WHISPER_DIR_NAME).is_dir():
            return candidate
    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Model '{VAD_FILE_NAME}' dan '{WHISPER_DIR_NAME}' tidak ditemukan. Lokasi yang dicari:\n  - {searched}"
    )


def _resolve_whisper_weight(whisper_dir: Path, int8_name: str, fp32_name: str) -> Path:
    int8_path = whisper_dir / int8_name
    return int8_path if int8_path.is_file() else whisper_dir / fp32_name


def load_recognizer(models_dir: Path) -> sherpa_onnx.OfflineRecognizer:
    """Load the shared Whisper tiny.en offline recognizer."""
    whisper_dir = models_dir / WHISPER_DIR_NAME
    encoder = _resolve_whisper_weight(
        whisper_dir, "tiny.en-encoder.int8.onnx", "tiny.en-encoder.onnx"
    )
    decoder = _resolve_whisper_weight(
        whisper_dir, "tiny.en-decoder.int8.onnx", "tiny.en-decoder.onnx"
    )
    tokens = whisper_dir / "tiny.en-tokens.txt"

    missing = [str(p) for p in (encoder, decoder, tokens) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "File model Whisper tidak lengkap:\n  - " + "\n  - ".join(missing)
        )

    return sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(encoder),
        decoder=str(decoder),
        tokens=str(tokens),
        language="en",
        task="transcribe",
        num_threads=2,
        decoding_method="greedy_search",
    )


MODELS_DIR = resolve_models_dir()
RECOGNIZER = load_recognizer(MODELS_DIR)


def create_vad() -> sherpa_onnx.VoiceActivityDetector:
    """Create a fresh per-session Silero VAD instance tuned for fast speech onset."""
    vad_config = sherpa_onnx.VadModelConfig()
    vad_config.silero_vad.model = str(MODELS_DIR / VAD_FILE_NAME)
    vad_config.silero_vad.threshold = 0.4
    vad_config.silero_vad.min_silence_duration = 0.5
    vad_config.silero_vad.min_speech_duration = 0.2
    vad_config.silero_vad.max_speech_duration = 10.0
    vad_config.silero_vad.window_size = VAD_WINDOW_SIZE
    vad_config.sample_rate = TARGET_SAMPLE_RATE
    vad_config.num_threads = 1
    return sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=30)


def normalize_audio(sample_rate: int, data: np.ndarray) -> np.ndarray:
    """Convert browser audio (any sample rate, mono/stereo, int/float) to 16 kHz mono float32."""
    arr = np.asarray(data)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)

    if np.issubdtype(arr.dtype, np.integer):
        scale = float(2 ** (np.iinfo(arr.dtype).bits - 1))
        arr = arr.astype(np.float32) / scale
    else:
        arr = arr.astype(np.float32)

    if arr.ndim == 2:
        # Gradio passes (samples, channels); guard in case a short array has channels first
        axis = 1 if (arr.shape[1] <= 8 or arr.shape[0] > arr.shape[1]) else 0
        arr = arr.mean(axis=axis)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1).mean(axis=1)

    arr = np.clip(arr, -1.0, 1.0)

    if sample_rate > 0 and sample_rate != TARGET_SAMPLE_RATE:
        target_len = max(1, int(round(arr.shape[0] * TARGET_SAMPLE_RATE / sample_rate)))
        x_old = np.linspace(0.0, 1.0, num=arr.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)

    return arr


def find_trigger_matches(text: str) -> list[str]:
    """Return ordered trigger matches ('fireball', 'fire', or 'ball') in normalized text."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return FIREBALL_PATTERN.findall(cleaned)


def is_fireball_trigger(text: str) -> bool:
    """Return True when the text contains 'fire', 'ball', or 'fireball'."""
    return bool(find_trigger_matches(text))


def transcribe_segment(samples: np.ndarray) -> str:
    """Decode one 16 kHz mono float32 audio segment with Whisper."""
    stream = RECOGNIZER.create_stream()
    stream.accept_waveform(TARGET_SAMPLE_RATE, samples)
    RECOGNIZER.decode_stream(stream)
    return str(stream.result.text).strip()


def _new_session() -> dict[str, Any]:
    return {
        "vad": create_vad(),
        "cast_count": 0,
        "history": [],
        "pre_roll": np.empty(0, dtype=np.float32),
        "active_buffer": np.empty(0, dtype=np.float32),
        "in_speech": False,
        "seen_triggers": 0,
        "silence_samples": 0,
    }


def _reset_speech_window(session: dict[str, Any]) -> None:
    session["active_buffer"] = np.empty(0, dtype=np.float32)
    session["in_speech"] = False
    session["seen_triggers"] = 0
    session["silence_samples"] = 0


def _append_active_samples(session: dict[str, Any], samples: np.ndarray) -> None:
    """Append samples to the active speech window while keeping seen_triggers accurate on trim."""
    buf: np.ndarray = session["active_buffer"]
    if buf.size + samples.size <= MAX_WINDOW_SAMPLES:
        session["active_buffer"] = np.concatenate([buf, samples])
        return

    keep_len = max(0, MAX_WINDOW_SAMPLES - samples.size)
    kept = buf[-keep_len:] if keep_len > 0 else np.empty(0, dtype=np.float32)
    if kept.size >= MIN_STREAM_SAMPLES:
        kept_matches = find_trigger_matches(transcribe_segment(kept))
        session["seen_triggers"] = min(session["seen_triggers"], len(kept_matches))
    else:
        session["seen_triggers"] = 0
    session["active_buffer"] = np.concatenate([kept, samples])[-MAX_WINDOW_SAMPLES:]


def _format_history_md(history: list[tuple[str, bool]]) -> str:
    if not history:
        return "*Belum ada ucapan terdeteksi.*"
    lines = []
    for text, triggered in reversed(history[-8:]):
        safe_text = html.escape(text)
        badge = "🔥 **FIREBALL!**" if triggered else "💬"
        lines.append(f"- {badge} `{safe_text}`")
    return "\n".join(lines)


def render_stage_html(
    cast_count: int,
    last_text: str,
    active: bool,
    trigger_word: str = "",
) -> str:
    """Render the arcane arena stage with pure CSS + SVG animations."""
    safe_text = html.escape(last_text) if last_text else ""
    safe_word = html.escape(trigger_word.upper()) if trigger_word else ""
    uid = f"fb-{cast_count}" if active else "fb-idle"

    spark_angles = [
        (-42, -55),
        (-15, -72),
        (24, -65),
        (55, -38),
        (65, 12),
        (38, 52),
        (-18, 60),
        (-52, 32),
    ]
    spark_keyframes = "\n".join(
        f"""
        @keyframes spark_{uid}_{idx} {{
            0%, 58% {{ opacity: 0; transform: translate(0, 0) scale(0.3); }}
            65% {{ opacity: 1; transform: translate(0, 0) scale(1.2); }}
            100% {{ opacity: 0; transform: translate({dx}px, {dy}px) scale(0.1); }}
        }}
        """
        for idx, (dx, dy) in enumerate(spark_angles)
    )
    spark_elements = "\n".join(
        f'<div class="spark-{uid}" style="animation: spark_{uid}_{idx} 1.35s ease-out forwards;"></div>'
        for idx in range(len(spark_angles))
    )

    active_css = ""
    active_markup = ""
    if active:
        active_css = f"""
        @keyframes launch_{uid} {{
            0% {{
                transform: translate(-18px, 14px) scale(0.45) rotate(-8deg);
                opacity: 0;
            }}
            12% {{
                transform: translate(35px, 6px) scale(1.05) rotate(0deg);
                opacity: 1;
            }}
            58% {{
                transform: translate(430px, -8px) scale(1.25) rotate(6deg);
                opacity: 1;
            }}
            72% {{
                transform: translate(495px, -2px) scale(1.65);
                opacity: 0.95;
            }}
            100% {{
                transform: translate(515px, -2px) scale(0.2);
                opacity: 0;
            }}
        }}
        @keyframes shockwave_{uid} {{
            0%, 56% {{ opacity: 0; transform: translate(-50%, -50%) scale(0.2); }}
            64% {{ opacity: 0.95; transform: translate(-50%, -50%) scale(0.7); }}
            100% {{ opacity: 0; transform: translate(-50%, -50%) scale(2.8); }}
        }}
        @keyframes flash_{uid} {{
            0%, 56% {{ opacity: 0; }}
            64% {{ opacity: 0.45; }}
            100% {{ opacity: 0; }}
        }}
        @keyframes banner_{uid} {{
            0% {{ opacity: 0; transform: translateY(10px) scale(0.92); }}
            18% {{ opacity: 1; transform: translateY(0) scale(1.04); }}
            100% {{ opacity: 1; transform: translateY(0) scale(1); }}
        }}
        {spark_keyframes}
        .flash-{uid} {{
            position: absolute;
            inset: 0;
            background: radial-gradient(circle at 78% 50%, rgba(255, 168, 52, 0.85), rgba(255, 68, 0, 0.25) 45%, transparent 72%);
            pointer-events: none;
            animation: flash_{uid} 1.35s ease-out forwards;
        }}
        .projectile-{uid} {{
            position: absolute;
            left: 58px;
            top: 50%;
            margin-top: -42px;
            width: 150px;
            height: 84px;
            pointer-events: none;
            animation: launch_{uid} 1.35s cubic-bezier(0.22, 0.72, 0.25, 1) forwards;
            filter: drop-shadow(0 0 18px rgba(255, 115, 0, 0.95));
        }}
        .shockwave-{uid} {{
            position: absolute;
            left: 79%;
            top: 50%;
            width: 110px;
            height: 110px;
            border-radius: 999px;
            border: 4px solid #ffb347;
            box-shadow: 0 0 28px #ff5722, inset 0 0 24px #ff9100;
            pointer-events: none;
            animation: shockwave_{uid} 1.35s ease-out forwards;
        }}
        .spark-{uid} {{
            position: absolute;
            left: 79%;
            top: 50%;
            width: 10px;
            height: 10px;
            margin-left: -5px;
            margin-top: -5px;
            border-radius: 999px;
            background: radial-gradient(circle, #fff8d6 0%, #ff8c00 65%, transparent 100%);
            box-shadow: 0 0 12px #ff6d00;
            pointer-events: none;
        }}
        .banner-{uid} {{
            animation: banner_{uid} 0.4s ease-out forwards;
        }}
        """
        active_markup = f"""
        <div class="flash-{uid}"></div>
        <div class="shockwave-{uid}"></div>
        {spark_elements}
        <div class="projectile-{uid}">
            <svg viewBox="0 0 180 100" width="150" height="84" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <radialGradient id="core-{uid}" cx="70%" cy="50%" r="48%">
                        <stop offset="0%" stop-color="#ffffff" />
                        <stop offset="35%" stop-color="#fff099" />
                        <stop offset="70%" stop-color="#ff7700" />
                        <stop offset="100%" stop-color="#d50000" stop-opacity="0" />
                    </radialGradient>
                    <linearGradient id="tail-{uid}" x1="0%" y1="50%" x2="100%" y2="50%">
                        <stop offset="0%" stop-color="#ff3d00" stop-opacity="0" />
                        <stop offset="55%" stop-color="#ff6d00" stop-opacity="0.85" />
                        <stop offset="100%" stop-color="#ffd54f" stop-opacity="1" />
                    </linearGradient>
                </defs>
                <path d="M8,50 C38,24 85,14 128,22 C145,26 158,36 160,50 C158,64 145,74 128,78 C85,86 38,76 8,50 Z" fill="url(#tail-{uid})" />
                <path d="M28,44 C56,28 96,26 130,34 C144,38 150,45 150,50 C150,56 144,62 130,66 C96,74 56,70 28,56 Z" fill="#ff9100" opacity="0.72" />
                <circle cx="128" cy="50" r="34" fill="url(#core-{uid})" />
                <circle cx="134" cy="50" r="15" fill="#fffde7" />
            </svg>
        </div>
        """

    if active:
        headline = f"🔥 FIREBALL! (#{cast_count})"
        if safe_word and safe_text:
            subline = f'Pemicu: <b>{safe_word}</b> &bull; Stream: &ldquo;{safe_text}&rdquo;'
        elif safe_text:
            subline = f'Terdeteksi: &ldquo;{safe_text}&rdquo;'
        else:
            subline = "Bola api diluncurkan!"
    else:
        headline = "Ucapkan &ldquo;FIRE&rdquo;, &ldquo;BALL&rdquo;, atau &ldquo;FIREBALL&rdquo;"
        subline = (
            "Klik tombol <b>Record</b> di bawah lalu ucapkan <b>fire</b>, <b>ball</b>, "
            "atau <b>fireball</b> (mode streaming langsung)."
        )

    return f"""
    <div id="fireball-cast-{cast_count}" class="fb-arena">
        <style>
            .fb-arena {{
                position: relative;
                width: 100%;
                height: 290px;
                border-radius: 16px;
                overflow: hidden;
                background: radial-gradient(circle at 20% 50%, rgba(255, 94, 0, 0.14), transparent 42%),
                            radial-gradient(circle at 80% 50%, rgba(139, 92, 246, 0.16), transparent 45%),
                            linear-gradient(135deg, #0b0614 0%, #1c0b16 55%, #090d1a 100%);
                border: 1px solid rgba(255, 138, 61, 0.35);
                box-shadow: inset 0 0 40px rgba(0, 0, 0, 0.65), 0 12px 30px rgba(0, 0, 0, 0.35);
                font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
                color: #f8fafc;
            }}
            .fb-grid {{
                position: absolute;
                inset: 0;
                background-image:
                    linear-gradient(rgba(255, 145, 77, 0.06) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255, 145, 77, 0.06) 1px, transparent 1px);
                background-size: 36px 36px;
                pointer-events: none;
            }}
            .fb-badge {{
                position: absolute;
                top: 14px;
                right: 16px;
                padding: 6px 14px;
                border-radius: 999px;
                background: rgba(255, 107, 0, 0.18);
                border: 1px solid rgba(255, 145, 77, 0.5);
                font-size: 13px;
                font-weight: 700;
                letter-spacing: 0.03em;
                color: #ffd199;
                z-index: 4;
            }}
            .fb-caster-rune {{
                position: absolute;
                left: 38px;
                top: 50%;
                width: 72px;
                height: 72px;
                margin-top: -36px;
                border-radius: 999px;
                border: 2px dashed rgba(255, 153, 51, 0.55);
                box-shadow: 0 0 22px rgba(255, 102, 0, 0.25);
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 26px;
            }}
            .fb-target-rune {{
                position: absolute;
                right: 76px;
                top: 50%;
                width: 82px;
                height: 82px;
                margin-top: -41px;
                border-radius: 999px;
                border: 2px solid rgba(167, 139, 250, 0.45);
                box-shadow: 0 0 26px rgba(139, 92, 246, 0.28);
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 26px;
            }}
            .fb-caption {{
                position: absolute;
                left: 24px;
                right: 24px;
                bottom: 18px;
                text-align: center;
                z-index: 4;
            }}
            .fb-title {{
                font-size: 22px;
                font-weight: 800;
                letter-spacing: 0.04em;
                color: {"#ffb74d" if active else "#e2e8f0"};
                text-shadow: {"0 0 18px rgba(255, 111, 0, 0.85)" if active else "none"};
                margin-bottom: 4px;
            }}
            .fb-subtitle {{
                font-size: 14px;
                color: #cbd5e1;
            }}
            @keyframes idlePulse {{
                0%, 100% {{ transform: scale(1); opacity: 0.72; }}
                50% {{ transform: scale(1.08); opacity: 1; }}
            }}
            .fb-idle-orb {{
                animation: idlePulse 2.4s ease-in-out infinite;
            }}
            {active_css}
        </style>
        <div class="fb-grid"></div>
        <div class="fb-badge">Fireballs Cast: {cast_count}</div>
        <div class="fb-caster-rune"><span class="fb-idle-orb">🪄</span></div>
        <div class="fb-target-rune"><span class="fb-idle-orb">🎯</span></div>
        {active_markup}
        <div class="fb-caption banner-{uid}">
            <div class="fb-title">{headline}</div>
            <div class="fb-subtitle">{subline}</div>
        </div>
    </div>
    """


def process_audio_chunk(
    audio: tuple[int, np.ndarray] | None,
    session: dict[str, Any] | None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Stream incoming microphone chunks, transcribe incrementally, and trigger mid-stream."""
    if session is None:
        session = _new_session()

    if audio is None:
        return gr.skip(), gr.skip(), gr.skip(), session

    sample_rate, data = audio
    samples = normalize_audio(sample_rate, data)
    if samples.size == 0:
        return gr.skip(), gr.skip(), gr.skip(), session

    vad: sherpa_onnx.VoiceActivityDetector = session["vad"]
    vad.accept_waveform(samples)

    if vad.is_speech_detected():
        if not session["in_speech"]:
            session["active_buffer"] = np.concatenate([session["pre_roll"], samples])[
                -MAX_WINDOW_SAMPLES:
            ]
            session["in_speech"] = True
            session["seen_triggers"] = 0
            session["silence_samples"] = 0
        else:
            _append_active_samples(session, samples)
            session["silence_samples"] = 0
    elif session["in_speech"]:
        _append_active_samples(session, samples)
        session["silence_samples"] += samples.size
    else:
        session["pre_roll"] = np.concatenate([session["pre_roll"], samples])[
            -PRE_ROLL_SAMPLES:
        ]

    triggered = False
    triggered_text = ""
    triggered_word = ""
    latest_text = ""
    history_updated = False

    if not vad.empty():
        while not vad.empty():
            segment = np.asarray(vad.front.samples, dtype=np.float32)
            vad.pop()
            final_text = transcribe_segment(segment)
            if not final_text:
                continue

            matches = find_trigger_matches(final_text)
            if len(matches) > session["seen_triggers"]:
                session["cast_count"] += 1
                triggered = True
                triggered_text = final_text
                triggered_word = matches[-1]

            session["history"].append((final_text, bool(matches)))
            history_updated = True
            latest_text = final_text

        _reset_speech_window(session)
    elif session["in_speech"] and session["silence_samples"] >= SILENCE_FLUSH_SAMPLES:
        if session["active_buffer"].size >= MIN_STREAM_SAMPLES:
            final_text = transcribe_segment(session["active_buffer"])
            if final_text:
                matches = find_trigger_matches(final_text)
                if len(matches) > session["seen_triggers"]:
                    session["cast_count"] += 1
                    triggered = True
                    triggered_text = final_text
                    triggered_word = matches[-1]

                session["history"].append((final_text, bool(matches)))
                history_updated = True
                latest_text = final_text

        vad.reset()
        _reset_speech_window(session)
    elif session["in_speech"] and session["active_buffer"].size >= MIN_STREAM_SAMPLES:
        live_text = transcribe_segment(session["active_buffer"])
        if live_text:
            matches = find_trigger_matches(live_text)
            if len(matches) > session["seen_triggers"]:
                session["cast_count"] += 1
                session["seen_triggers"] = len(matches)
                triggered = True
                triggered_text = live_text
                triggered_word = matches[-1]
            latest_text = f"🎙️ [Live] {live_text}"

    if not latest_text and not triggered:
        return gr.skip(), gr.skip(), gr.skip(), session

    stage_update = (
        render_stage_html(
            session["cast_count"],
            triggered_text,
            active=True,
            trigger_word=triggered_word,
        )
        if triggered
        else gr.skip()
    )
    history_update = (
        _format_history_md(session["history"]) if history_updated else gr.skip()
    )
    return stage_update, latest_text, history_update, session


def trigger_test_fireball(
    session: dict[str, Any] | None,
) -> tuple[str, str, str, dict[str, Any]]:
    """Manually trigger the fireball animation to preview visuals without speaking."""
    if session is None:
        session = _new_session()

    session["cast_count"] += 1
    demo_text = "fireball (tes manual)"
    session["history"].append((demo_text, True))
    return (
        render_stage_html(
            session["cast_count"],
            demo_text,
            active=True,
            trigger_word="fireball",
        ),
        demo_text,
        _format_history_md(session["history"]),
        session,
    )


def reset_session() -> tuple[str, str, str, dict[str, Any]]:
    """Reset cast counter, transcript history, VAD, and streaming buffers."""
    fresh = _new_session()
    return (
        render_stage_html(0, "", active=False),
        "Menunggu suara...",
        _format_history_md([]),
        fresh,
    )


def build_demo() -> gr.Blocks:
    """Construct the Gradio interface."""
    with gr.Blocks(title="Fireball Voice Trigger (Streaming) - sherpa-onnx") as demo:
        session_state = gr.State(value=None)

        gr.Markdown(
            "## 🔥 Fireball Voice Trigger — Live Streaming (`sherpa-onnx` + Gradio)\n"
            "Klik **Record** pada mikrofon lalu ucapkan **`fire`**, **`ball`**, atau **`fireball`** "
            "(bahasa Inggris). Animasi bola api langsung terpicu secara streaming begitu kata pemicu muncul."
        )

        stage_html = gr.HTML(value=render_stage_html(0, "", active=False))

        audio_in = gr.Audio(
            sources=["microphone"],
            streaming=True,
            type="numpy",
            label="Mikrofon Streaming (Klik Record lalu ucapkan 'fire', 'ball', atau 'fireball')",
        )

        with gr.Row():
            test_btn = gr.Button("🔥 Tes Animasi Fireball", variant="primary")
            reset_btn = gr.Button("Reset", variant="secondary")

        latest_text = gr.Textbox(
            label="Transkrip Streaming / Terakhir",
            value="Menunggu suara...",
            interactive=False,
        )
        history_md = gr.Markdown(value="*Belum ada ucapan terdeteksi.*")

        audio_in.stream(
            fn=process_audio_chunk,
            inputs=[audio_in, session_state],
            outputs=[stage_html, latest_text, history_md, session_state],
            stream_every=0.35,
            show_progress="hidden",
        )
        test_btn.click(
            fn=trigger_test_fireball,
            inputs=[session_state],
            outputs=[stage_html, latest_text, history_md, session_state],
            show_progress="hidden",
        )
        reset_btn.click(
            fn=reset_session,
            inputs=None,
            outputs=[stage_html, latest_text, history_md, session_state],
            show_progress="hidden",
        )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(server_name="127.0.0.1", server_port=7860)
