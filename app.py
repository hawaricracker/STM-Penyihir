"""Gradio arcane arena: MediaPipe hand gestures + live streaming STT cast 3 spells."""

from __future__ import annotations

import html
import re
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import sherpa_onnx

from hand_gesture import GESTURE_META, MediaPipeHandDetector

TARGET_SAMPLE_RATE = 16000
VAD_WINDOW_SIZE = 512
PRE_ROLL_SAMPLES = int(0.3 * TARGET_SAMPLE_RATE)
MIN_STREAM_SAMPLES = int(0.3 * TARGET_SAMPLE_RATE)
MAX_WINDOW_SAMPLES = int(8.0 * TARGET_SAMPLE_RATE)
SILENCE_FLUSH_SAMPLES = int(0.8 * TARGET_SAMPLE_RATE)
GESTURE_GRACE_SECONDS = 2.0

WHISPER_DIR_NAME = "sherpa-onnx-whisper-tiny.en"
VAD_FILE_NAME = "silero_vad.onnx"

SPELLS: dict[str, dict[str, Any]] = {
    "fireball": {
        "title": "FIREBALL",
        "icon": "🔥",
        "gesture_icon": "🔫",
        "gesture_hint": "Gestur Menembak (Jempol + Telunjuk)",
        "voice_hint": "fire / ball / fireball",
        "accent_color": "#ffb74d",
        "glow_rgba": "rgba(255, 111, 0, 0.85)",
        "border_rgba": "rgba(255, 138, 61, 0.45)",
        "cast_fallback": "Bola api diluncurkan!",
        "pattern_src": r"\b(?:fire\s*balls?|fire|balls?)\b",
    },
    "thunderbolt": {
        "title": "THUNDERBOLT",
        "icon": "⚡",
        "gesture_icon": "🤘",
        "gesture_hint": "Tangan Metal (Telunjuk + Kelingking)",
        "voice_hint": "thunder / bolt / thunderbolt",
        "accent_color": "#67e8f9",
        "glow_rgba": "rgba(34, 211, 238, 0.9)",
        "border_rgba": "rgba(56, 189, 248, 0.5)",
        "cast_fallback": "Sambaran petir menyambar target!",
        "pattern_src": r"\b(?:thunder\s*bolts?|thunder|bolts?)\b",
    },
    "wind_cutter": {
        "title": "WIND CUTTER",
        "icon": "🌪️",
        "gesture_icon": "🖐️",
        "gesture_hint": "Semua Jari Terbuka",
        "voice_hint": "wind / cutter / wind cutter",
        "accent_color": "#6ee7b7",
        "glow_rgba": "rgba(16, 185, 129, 0.88)",
        "border_rgba": "rgba(52, 211, 153, 0.5)",
        "cast_fallback": "Tebasan angin melesat tajam!",
        "pattern_src": r"\b(?:wind\s*cutters?|wind|cutters?)\b",
    },
}

FIREBALL_PATTERN = re.compile(SPELLS["fireball"]["pattern_src"])
COMBINED_SPELL_PATTERN = re.compile(
    "|".join(f"(?P<{spell_id}>{meta['pattern_src']})" for spell_id, meta in SPELLS.items())
)

_MODELS_DIR: Path | None = None
_RECOGNIZER: sherpa_onnx.OfflineRecognizer | None = None
_HAND_DETECTOR: MediaPipeHandDetector | None = None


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


def get_models_dir() -> Path:
    global _MODELS_DIR
    if _MODELS_DIR is None:
        _MODELS_DIR = resolve_models_dir()
    return _MODELS_DIR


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


def get_recognizer() -> sherpa_onnx.OfflineRecognizer:
    global _RECOGNIZER
    if _RECOGNIZER is None:
        _RECOGNIZER = load_recognizer(get_models_dir())
    return _RECOGNIZER


def get_hand_detector() -> MediaPipeHandDetector:
    global _HAND_DETECTOR
    if _HAND_DETECTOR is None:
        try:
            models_dir = get_models_dir()
        except FileNotFoundError:
            models_dir = Path(__file__).resolve().parent / "models"
        _HAND_DETECTOR = MediaPipeHandDetector(models_dir=models_dir, max_num_hands=2)
    return _HAND_DETECTOR


def create_vad() -> sherpa_onnx.VoiceActivityDetector:
    """Create a fresh per-session Silero VAD instance tuned for fast speech onset."""
    vad_config = sherpa_onnx.VadModelConfig()
    vad_config.silero_vad.model = str(get_models_dir() / VAD_FILE_NAME)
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


def find_spell_matches(text: str) -> list[tuple[str, str]]:
    """Return ordered (spell_id, matched_word) tuples found in normalized transcript text."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    matches: list[tuple[str, str]] = []
    for match in COMBINED_SPELL_PATTERN.finditer(cleaned):
        spell_id = match.lastgroup
        if spell_id is not None:
            matches.append((spell_id, match.group(0).strip()))
    return matches


def find_trigger_matches(text: str) -> list[str]:
    """Return ordered trigger words matched across all spells."""
    return [word for _, word in find_spell_matches(text)]


def is_fireball_trigger(text: str) -> bool:
    """Return True when the text contains 'fire', 'ball', or 'fireball'."""
    return any(spell_id == "fireball" for spell_id, _ in find_spell_matches(text))


def transcribe_segment(samples: np.ndarray) -> str:
    """Decode one 16 kHz mono float32 audio segment with Whisper."""
    recognizer = get_recognizer()
    stream = recognizer.create_stream()
    stream.accept_waveform(TARGET_SAMPLE_RATE, samples)
    recognizer.decode_stream(stream)
    return str(stream.result.text).strip()


def _new_session() -> dict[str, Any]:
    return {
        "vad": create_vad(),
        "cast_count": 0,
        "spell_counts": {spell_id: 0 for spell_id in SPELLS},
        "history": [],
        "pre_roll": np.empty(0, dtype=np.float32),
        "active_buffer": np.empty(0, dtype=np.float32),
        "in_speech": False,
        "seen_triggers": 0,
        "silence_samples": 0,
    }


def _new_gesture_state() -> dict[str, Any]:
    return {
        "spell": None,
        "updated_at": 0.0,
        "last_valid_spell": None,
        "last_valid_at": 0.0,
    }


def get_active_gesture_spell(
    gesture_state: dict[str, Any] | None,
    now: float | None = None,
    grace_seconds: float = GESTURE_GRACE_SECONDS,
) -> str | None:
    """Return the currently active (or recently held within grace window) spell gesture."""
    if not gesture_state:
        return None
    ts = time.monotonic() if now is None else now
    current = gesture_state.get("spell")
    if current and (ts - float(gesture_state.get("updated_at", 0.0))) <= grace_seconds:
        return str(current)
    last_valid = gesture_state.get("last_valid_spell")
    if last_valid and (ts - float(gesture_state.get("last_valid_at", 0.0))) <= grace_seconds:
        return str(last_valid)
    return None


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
        kept_matches = find_spell_matches(transcribe_segment(kept))
        session["seen_triggers"] = min(session["seen_triggers"], len(kept_matches))
    else:
        session["seen_triggers"] = 0
    session["active_buffer"] = np.concatenate([kept, samples])[-MAX_WINDOW_SAMPLES:]


def _format_history_md(history: list[tuple[str, str | None, str]]) -> str:
    """Format recent utterances as Markdown bullets.

    Each entry is (text, spell_id_or_none, status) where status is 'cast', 'mismatch', or 'speech'.
    """
    if not history:
        return "*Belum ada ucapan terdeteksi.*"
    lines = []
    for text, spell_id, status in reversed(history[-8:]):
        safe_text = html.escape(text)
        if status == "cast" and spell_id in SPELLS:
            meta = SPELLS[spell_id]
            badge = f"{meta['icon']} **{meta['title']}!**"
        elif status == "mismatch" and spell_id in SPELLS:
            meta = SPELLS[spell_id]
            badge = f"⚠️ **{meta['title']} (gestur belum cocok)**"
        else:
            badge = "💬"
        lines.append(f"- {badge} `{safe_text}`")
    return "\n".join(lines)


def _build_fireball_fx(uid: str) -> tuple[str, str]:
    spark_angles = [
        (-42, -55), (-15, -72), (24, -65), (55, -38),
        (65, 12), (38, 52), (-18, 60), (-52, 32),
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
    css = f"""
        @keyframes launch_{uid} {{
            0% {{ transform: translate(-18px, 14px) scale(0.45) rotate(-8deg); opacity: 0; }}
            12% {{ transform: translate(35px, 6px) scale(1.05) rotate(0deg); opacity: 1; }}
            58% {{ transform: translate(430px, -8px) scale(1.25) rotate(6deg); opacity: 1; }}
            72% {{ transform: translate(495px, -2px) scale(1.65); opacity: 0.95; }}
            100% {{ transform: translate(515px, -2px) scale(0.2); opacity: 0; }}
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
    """
    markup = f"""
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
    return css, markup


def _build_thunderbolt_fx(uid: str) -> tuple[str, str]:
    spark_angles = [
        (-54, -48), (-18, -74), (32, -62), (62, -26),
        (58, 34), (20, 68), (-36, 58), (-64, 14),
    ]
    spark_keyframes = "\n".join(
        f"""
        @keyframes spark_{uid}_{idx} {{
            0%, 14% {{ opacity: 0; transform: translate(0, 0) scale(0.3); }}
            24% {{ opacity: 1; transform: translate(0, 0) scale(1.3); }}
            100% {{ opacity: 0; transform: translate({dx}px, {dy}px) scale(0.1); }}
        }}
        """
        for idx, (dx, dy) in enumerate(spark_angles)
    )
    spark_elements = "\n".join(
        f'<div class="spark-{uid}" style="animation: spark_{uid}_{idx} 1.2s ease-out forwards;"></div>'
        for idx in range(len(spark_angles))
    )
    css = f"""
        @keyframes bolt_{uid} {{
            0% {{ opacity: 0; transform: scaleX(0.1); }}
            12% {{ opacity: 1; transform: scaleX(1.0); }}
            24% {{ opacity: 0.35; transform: scaleX(1.02) translateY(-3px); }}
            36% {{ opacity: 1; transform: scaleX(1.0) translateY(2px); }}
            58% {{ opacity: 0.85; transform: scaleX(1.0); }}
            100% {{ opacity: 0; transform: scaleX(1.04); }}
        }}
        @keyframes shockwave_{uid} {{
            0%, 10% {{ opacity: 0; transform: translate(-50%, -50%) scale(0.25); }}
            24% {{ opacity: 1; transform: translate(-50%, -50%) scale(0.95); }}
            100% {{ opacity: 0; transform: translate(-50%, -50%) scale(2.9); }}
        }}
        @keyframes flash_{uid} {{
            0% {{ opacity: 0; }}
            14% {{ opacity: 0.55; }}
            30% {{ opacity: 0.18; }}
            42% {{ opacity: 0.42; }}
            100% {{ opacity: 0; }}
        }}
        {spark_keyframes}
        .flash-{uid} {{
            position: absolute;
            inset: 0;
            background: radial-gradient(circle at 74% 50%, rgba(103, 232, 249, 0.85), rgba(56, 189, 248, 0.25) 48%, transparent 76%);
            pointer-events: none;
            animation: flash_{uid} 1.2s ease-out forwards;
        }}
        .bolt-{uid} {{
            position: absolute;
            left: 82px;
            right: 98px;
            top: 50%;
            height: 120px;
            margin-top: -60px;
            transform-origin: left center;
            pointer-events: none;
            animation: bolt_{uid} 1.2s ease-out forwards;
            filter: drop-shadow(0 0 16px rgba(56, 189, 248, 0.95)) drop-shadow(0 0 32px rgba(250, 204, 21, 0.65));
        }}
        .shockwave-{uid} {{
            position: absolute;
            left: 80%;
            top: 50%;
            width: 112px;
            height: 112px;
            border-radius: 999px;
            border: 4px solid #67e8f9;
            box-shadow: 0 0 32px #0ea5e9, inset 0 0 24px #fef08a;
            pointer-events: none;
            animation: shockwave_{uid} 1.2s ease-out forwards;
        }}
        .spark-{uid} {{
            position: absolute;
            left: 80%;
            top: 50%;
            width: 9px;
            height: 9px;
            margin-left: -4px;
            margin-top: -4px;
            border-radius: 999px;
            background: radial-gradient(circle, #ffffff 0%, #38bdf8 60%, transparent 100%);
            box-shadow: 0 0 14px #fde047;
            pointer-events: none;
        }}
    """
    markup = f"""
        <div class="flash-{uid}"></div>
        <div class="shockwave-{uid}"></div>
        {spark_elements}
        <div class="bolt-{uid}">
            <svg viewBox="0 0 520 120" width="100%" height="120" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
                <polyline points="0,60 65,42 110,74 185,28 240,68 315,24 375,78 445,42 520,60"
                    fill="none" stroke="#38bdf8" stroke-width="11" stroke-linecap="round" stroke-linejoin="round" opacity="0.55" />
                <polyline points="0,60 65,42 110,74 185,28 240,68 315,24 375,78 445,42 520,60"
                    fill="none" stroke="#fef08a" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" />
                <polyline points="0,60 65,42 110,74 185,28 240,68 315,24 375,78 445,42 520,60"
                    fill="none" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />
                <polyline points="185,28 228,12 275,26"
                    fill="none" stroke="#bae6fd" stroke-width="2.5" stroke-linecap="round" />
                <polyline points="315,24 360,10 412,24"
                    fill="none" stroke="#bae6fd" stroke-width="2.5" stroke-linecap="round" />
                <polyline points="240,68 292,98 345,92"
                    fill="none" stroke="#7dd3fc" stroke-width="2.5" stroke-linecap="round" />
            </svg>
        </div>
    """
    return css, markup


def _build_wind_cutter_fx(uid: str) -> tuple[str, str]:
    gust_offsets = [(-48, -42), (18, -58), (52, -16), (40, 48), (-28, 54), (-58, 12)]
    spark_keyframes = "\n".join(
        f"""
        @keyframes gust_{uid}_{idx} {{
            0%, 48% {{ opacity: 0; transform: translate(0, 0) scaleX(0.4); }}
            58% {{ opacity: 0.95; transform: translate(0, 0) scaleX(1.2); }}
            100% {{ opacity: 0; transform: translate({dx}px, {dy}px) scaleX(0.1); }}
        }}
        """
        for idx, (dx, dy) in enumerate(gust_offsets)
    )
    gust_elements = "\n".join(
        f'<div class="gust-{uid}" style="animation: gust_{uid}_{idx} 1.3s ease-out forwards;"></div>'
        for idx in range(len(gust_offsets))
    )
    css = f"""
        @keyframes blade_{uid} {{
            0% {{ transform: translate(-15px, 10px) scale(0.45) rotate(-35deg); opacity: 0; }}
            14% {{ transform: translate(45px, 0px) scale(1.0) rotate(15deg); opacity: 1; }}
            62% {{ transform: translate(440px, -6px) scale(1.25) rotate(220deg); opacity: 1; }}
            78% {{ transform: translate(505px, 0px) scale(1.5) rotate(310deg); opacity: 0.85; }}
            100% {{ transform: translate(540px, 0px) scale(0.25) rotate(390deg); opacity: 0; }}
        }}
        @keyframes blade2_{uid} {{
            0%, 8% {{ transform: translate(-20px, -18px) scale(0.35) rotate(25deg); opacity: 0; }}
            22% {{ transform: translate(55px, -14px) scale(0.9) rotate(80deg); opacity: 0.9; }}
            66% {{ transform: translate(435px, 12px) scale(1.15) rotate(260deg); opacity: 0.9; }}
            100% {{ transform: translate(530px, 18px) scale(0.2) rotate(410deg); opacity: 0; }}
        }}
        @keyframes slash_{uid} {{
            0%, 52% {{ opacity: 0; transform: translate(-50%, -50%) scale(0.3) rotate(-28deg); }}
            64% {{ opacity: 1; transform: translate(-50%, -50%) scale(1.15) rotate(-28deg); }}
            100% {{ opacity: 0; transform: translate(-50%, -50%) scale(2.1) rotate(-28deg); }}
        }}
        @keyframes flash_{uid} {{
            0%, 50% {{ opacity: 0; }}
            62% {{ opacity: 0.42; }}
            100% {{ opacity: 0; }}
        }}
        {spark_keyframes}
        .flash-{uid} {{
            position: absolute;
            inset: 0;
            background: radial-gradient(circle at 79% 50%, rgba(110, 231, 183, 0.8), rgba(16, 185, 129, 0.22) 48%, transparent 74%);
            pointer-events: none;
            animation: flash_{uid} 1.3s ease-out forwards;
        }}
        .blade-main-{uid}, .blade-sub-{uid} {{
            position: absolute;
            left: 56px;
            top: 50%;
            margin-top: -54px;
            width: 112px;
            height: 108px;
            pointer-events: none;
            filter: drop-shadow(0 0 16px rgba(52, 211, 153, 0.95));
        }}
        .blade-main-{uid} {{
            animation: blade_{uid} 1.3s cubic-bezier(0.18, 0.78, 0.25, 1) forwards;
        }}
        .blade-sub-{uid} {{
            animation: blade2_{uid} 1.3s cubic-bezier(0.18, 0.78, 0.25, 1) forwards;
        }}
        .slash-{uid} {{
            position: absolute;
            left: 80%;
            top: 50%;
            width: 120px;
            height: 120px;
            pointer-events: none;
            animation: slash_{uid} 1.3s ease-out forwards;
            filter: drop-shadow(0 0 18px #34d399);
        }}
        .gust-{uid} {{
            position: absolute;
            left: 80%;
            top: 50%;
            width: 24px;
            height: 4px;
            margin-left: -12px;
            margin-top: -2px;
            border-radius: 999px;
            background: linear-gradient(90deg, transparent, #a7f3d0, #10b981);
            box-shadow: 0 0 10px #34d399;
            pointer-events: none;
        }}
    """
    crescent_svg = f"""
        <svg viewBox="0 0 120 120" width="112" height="108" xmlns="http://www.w3.org/2000/svg">
            <defs>
                <linearGradient id="wind-{uid}" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stop-color="#ecfdf5" />
                    <stop offset="45%" stop-color="#6ee7b7" />
                    <stop offset="100%" stop-color="#059669" stop-opacity="0.2" />
                </linearGradient>
            </defs>
            <path d="M26,14 C78,12 108,42 104,64 C100,90 70,108 26,104 C56,92 74,76 74,60 C74,42 56,26 26,14 Z"
                fill="url(#wind-{uid})" />
            <path d="M40,24 C74,28 92,46 90,62 C88,78 72,92 40,96 C62,84 74,72 74,60 C74,46 62,34 40,24 Z"
                fill="#d1fae5" opacity="0.85" />
        </svg>
    """
    markup = f"""
        <div class="flash-{uid}"></div>
        {gust_elements}
        <div class="blade-main-{uid}">{crescent_svg}</div>
        <div class="blade-sub-{uid}">{crescent_svg}</div>
        <div class="slash-{uid}">
            <svg viewBox="0 0 120 120" width="120" height="120" xmlns="http://www.w3.org/2000/svg">
                <line x1="12" y1="24" x2="108" y2="96" stroke="#ecfdf5" stroke-width="5" stroke-linecap="round" />
                <line x1="22" y1="14" x2="112" y2="82" stroke="#34d399" stroke-width="3" stroke-linecap="round" opacity="0.85" />
                <line x1="8" y1="40" x2="96" y2="106" stroke="#34d399" stroke-width="3" stroke-linecap="round" opacity="0.85" />
            </svg>
        </div>
    """
    return css, markup


def render_stage_html(
    cast_count: int,
    last_text: str,
    active: bool,
    trigger_word: str = "",
    spell_id: str = "fireball",
    spell_counts: dict[str, int] | None = None,
) -> str:
    """Render the arcane arena stage with pure CSS + SVG animations for all 3 spells."""
    safe_text = html.escape(last_text) if last_text else ""
    safe_word = html.escape(trigger_word.upper()) if trigger_word else ""
    spell_meta = SPELLS.get(spell_id, SPELLS["fireball"])
    counts = spell_counts or {sid: 0 for sid in SPELLS}
    uid = f"{spell_id}-{cast_count}" if active else "spell-idle"

    active_css = ""
    active_markup = ""
    if active:
        if spell_id == "thunderbolt":
            fx_css, active_markup = _build_thunderbolt_fx(uid)
        elif spell_id == "wind_cutter":
            fx_css, active_markup = _build_wind_cutter_fx(uid)
        else:
            fx_css, active_markup = _build_fireball_fx(uid)

        active_css = f"""
        @keyframes banner_{uid} {{
            0% {{ opacity: 0; transform: translateY(10px) scale(0.92); }}
            18% {{ opacity: 1; transform: translateY(0) scale(1.04); }}
            100% {{ opacity: 1; transform: translateY(0) scale(1); }}
        }}
        .banner-{uid} {{
            animation: banner_{uid} 0.4s ease-out forwards;
        }}
        {fx_css}
        """

    if active:
        headline = f"{spell_meta['icon']} {spell_meta['title']}! (#{cast_count})"
        if safe_word and safe_text:
            subline = (
                f"{spell_meta['gesture_icon']} Gestur cocok &bull; "
                f"Pemicu: <b>{safe_word}</b> &bull; Stream: &ldquo;{safe_text}&rdquo;"
            )
        elif safe_text:
            subline = f'Terdeteksi: &ldquo;{safe_text}&rdquo;'
        else:
            subline = spell_meta["cast_fallback"]
        title_color = spell_meta["accent_color"]
        title_shadow = f"0 0 18px {spell_meta['glow_rgba']}"
        arena_border = spell_meta["border_rgba"]
    else:
        headline = "Bentuk Gestur Tangan + Ucapkan Mantra!"
        subline = (
            "🔫 <b>Menembak</b> + <b>FIREBALL</b> &nbsp;|&nbsp; "
            "🤘 <b>Metal</b> + <b>THUNDERBOLT</b> &nbsp;|&nbsp; "
            "🖐️ <b>Buka Semua Jari</b> + <b>WIND CUTTER</b>"
        )
        title_color = "#e2e8f0"
        title_shadow = "none"
        arena_border = "rgba(148, 163, 184, 0.35)"

    badge_text = (
        f"🔥 {counts.get('fireball', 0)} &nbsp;|&nbsp; "
        f"⚡ {counts.get('thunderbolt', 0)} &nbsp;|&nbsp; "
        f"🌪️ {counts.get('wind_cutter', 0)}"
    )

    return f"""
    <div id="spell-cast-{cast_count}" class="fb-arena">
        <style>
            .fb-arena {{
                position: relative;
                width: 100%;
                height: 290px;
                border-radius: 16px;
                overflow: hidden;
                background: radial-gradient(circle at 20% 50%, rgba(56, 189, 248, 0.12), transparent 42%),
                            radial-gradient(circle at 80% 50%, rgba(139, 92, 246, 0.16), transparent 45%),
                            linear-gradient(135deg, #0b0614 0%, #141226 55%, #090d1a 100%);
                border: 1px solid {arena_border};
                box-shadow: inset 0 0 40px rgba(0, 0, 0, 0.65), 0 12px 30px rgba(0, 0, 0, 0.35);
                font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
                color: #f8fafc;
            }}
            .fb-grid {{
                position: absolute;
                inset: 0;
                background-image:
                    linear-gradient(rgba(148, 163, 184, 0.06) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(148, 163, 184, 0.06) 1px, transparent 1px);
                background-size: 36px 36px;
                pointer-events: none;
            }}
            .fb-badge {{
                position: absolute;
                top: 14px;
                right: 16px;
                padding: 6px 14px;
                border-radius: 999px;
                background: rgba(15, 23, 42, 0.72);
                border: 1px solid rgba(148, 163, 184, 0.45);
                font-size: 13px;
                font-weight: 700;
                letter-spacing: 0.03em;
                color: #f1f5f9;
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
                color: {title_color};
                text-shadow: {title_shadow};
                margin-bottom: 4px;
            }}
            .fb-subtitle {{
                font-size: 13.5px;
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
        <div class="fb-badge">{badge_text}</div>
        <div class="fb-caster-rune"><span class="fb-idle-orb">🪄</span></div>
        <div class="fb-target-rune"><span class="fb-idle-orb">🎯</span></div>
        {active_markup}
        <div class="fb-caption banner-{uid}">
            <div class="fb-title">{headline}</div>
            <div class="fb-subtitle">{subline}</div>
        </div>
    </div>
    """


def process_video_frame(
    frame: np.ndarray | None,
    gesture_state: dict[str, Any] | None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Run MediaPipe hand tracking on an incoming webcam frame and update gesture state."""
    if gesture_state is None:
        gesture_state = _new_gesture_state()

    if frame is None:
        return gr.skip(), gr.skip(), gesture_state

    result = get_hand_detector().analyze_frame(frame)
    now = time.monotonic()
    gesture_state["spell"] = result.spell_id
    gesture_state["updated_at"] = now
    if result.spell_id is not None:
        gesture_state["last_valid_spell"] = result.spell_id
        gesture_state["last_valid_at"] = now

    return result.annotated_frame, result.status_text, gesture_state


def _evaluate_matches(
    matches: list[tuple[str, str]],
    session: dict[str, Any],
    gesture_state: dict[str, Any] | None,
) -> tuple[str | None, str, str | None]:
    """Check newly detected spell words against the active MediaPipe hand gesture.

    Returns (cast_spell_id, trigger_word, mismatch_spell_id).
    """
    if len(matches) <= session["seen_triggers"]:
        return None, "", None

    new_matches = matches[session["seen_triggers"] :]
    session["seen_triggers"] = len(matches)
    active_gesture = get_active_gesture_spell(gesture_state)

    for spell_id, word in reversed(new_matches):
        if active_gesture == spell_id:
            session["cast_count"] += 1
            session["spell_counts"][spell_id] = session["spell_counts"].get(spell_id, 0) + 1
            return spell_id, word, None

    # Spell word was spoken, but the required hand gesture was not active.
    last_spell_id, last_word = new_matches[-1]
    return None, last_word, last_spell_id


def _format_mismatch_notice(spell_id: str, spoken_text: str, active_gesture: str | None) -> str:
    meta = SPELLS[spell_id]
    if active_gesture and active_gesture in GESTURE_META:
        detected = f"{GESTURE_META[active_gesture]['icon']} {GESTURE_META[active_gesture]['label']}"
    else:
        detected = "Belum ada gestur mantra"
    return (
        f"⚠️ Mantra '{meta['title']}' terdengar (\"{spoken_text}\"), "
        f"butuh {meta['gesture_icon']} {meta['gesture_hint']} | Terdeteksi: {detected}"
    )


def process_audio_chunk(
    audio: tuple[int, np.ndarray] | None,
    session: dict[str, Any] | None,
    gesture_state: dict[str, Any] | None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Stream incoming microphone chunks, transcribe incrementally, and cast if gesture matches."""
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

    cast_spell_id: str | None = None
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

            matches = find_spell_matches(final_text)
            c_spell, word, m_spell = _evaluate_matches(matches, session, gesture_state)
            if c_spell is not None:
                cast_spell_id = c_spell
                triggered_text = final_text
                triggered_word = word
                session["history"].append((final_text, c_spell, "cast"))
                latest_text = final_text
            elif m_spell is not None:
                session["history"].append((final_text, m_spell, "mismatch"))
                latest_text = _format_mismatch_notice(
                    m_spell, final_text, get_active_gesture_spell(gesture_state)
                )
            else:
                session["history"].append((final_text, None, "speech"))
                latest_text = final_text
            history_updated = True

        _reset_speech_window(session)
    elif session["in_speech"] and session["silence_samples"] >= SILENCE_FLUSH_SAMPLES:
        if session["active_buffer"].size >= MIN_STREAM_SAMPLES:
            final_text = transcribe_segment(session["active_buffer"])
            if final_text:
                matches = find_spell_matches(final_text)
                c_spell, word, m_spell = _evaluate_matches(matches, session, gesture_state)
                if c_spell is not None:
                    cast_spell_id = c_spell
                    triggered_text = final_text
                    triggered_word = word
                    session["history"].append((final_text, c_spell, "cast"))
                    latest_text = final_text
                elif m_spell is not None:
                    session["history"].append((final_text, m_spell, "mismatch"))
                    latest_text = _format_mismatch_notice(
                        m_spell, final_text, get_active_gesture_spell(gesture_state)
                    )
                else:
                    session["history"].append((final_text, None, "speech"))
                    latest_text = final_text
                history_updated = True

        vad.reset()
        _reset_speech_window(session)
    elif session["in_speech"] and session["active_buffer"].size >= MIN_STREAM_SAMPLES:
        live_text = transcribe_segment(session["active_buffer"])
        if live_text:
            matches = find_spell_matches(live_text)
            c_spell, word, m_spell = _evaluate_matches(matches, session, gesture_state)
            if c_spell is not None:
                cast_spell_id = c_spell
                triggered_text = live_text
                triggered_word = word
                latest_text = f"🎙️ [Live] {live_text}"
            elif m_spell is not None:
                latest_text = _format_mismatch_notice(
                    m_spell, live_text, get_active_gesture_spell(gesture_state)
                )
            else:
                latest_text = f"🎙️ [Live] {live_text}"

    if not latest_text and cast_spell_id is None:
        return gr.skip(), gr.skip(), gr.skip(), session

    stage_update = (
        render_stage_html(
            session["cast_count"],
            triggered_text,
            active=True,
            trigger_word=triggered_word,
            spell_id=cast_spell_id,
            spell_counts=session["spell_counts"],
        )
        if cast_spell_id is not None
        else gr.skip()
    )
    history_update = (
        _format_history_md(session["history"]) if history_updated else gr.skip()
    )
    return stage_update, latest_text, history_update, session


def trigger_test_spell(
    spell_id: str,
    session: dict[str, Any] | None,
) -> tuple[str, str, str, dict[str, Any]]:
    """Manually trigger any spell animation to preview visuals without speaking."""
    if session is None:
        session = _new_session()

    meta = SPELLS[spell_id]
    session["cast_count"] += 1
    session["spell_counts"][spell_id] = session["spell_counts"].get(spell_id, 0) + 1
    demo_text = f"{meta['title'].lower()} (tes manual)"
    session["history"].append((demo_text, spell_id, "cast"))
    return (
        render_stage_html(
            session["cast_count"],
            demo_text,
            active=True,
            trigger_word=meta["title"].lower(),
            spell_id=spell_id,
            spell_counts=session["spell_counts"],
        ),
        demo_text,
        _format_history_md(session["history"]),
        session,
    )


def reset_session() -> tuple[str, str, str, str, dict[str, Any], dict[str, Any]]:
    """Reset cast counters, transcript history, VAD, streaming buffers, and gesture state."""
    if _HAND_DETECTOR is not None:
        _HAND_DETECTOR.reset_tracking()
    fresh_session = _new_session()
    fresh_gesture = _new_gesture_state()
    return (
        render_stage_html(0, "", active=False, spell_counts=fresh_session["spell_counts"]),
        "Menunggu suara...",
        _format_history_md([]),
        "✋ Belum ada tangan terdeteksi di kamera.",
        fresh_session,
        fresh_gesture,
    )


def build_demo() -> gr.Blocks:
    """Construct the Gradio interface with webcam hand tracking + streaming microphone STT."""
    with gr.Blocks(title="STM Penyihir — MediaPipe Gesture + Voice Spells") as demo:
        session_state = gr.State(value=None)
        gesture_state = gr.State(value=None)

        gr.Markdown(
            "## 🪄 STM Penyihir — Gestur Tangan (`MediaPipe`) + Mantra Suara (`sherpa-onnx`)\n"
            "Aktifkan **Kamera** dan **Mikrofon**, lalu bentuk gestur tangan yang sesuai sambil merapalkan mantra:\n"
            "- 🔥 **Fireball**: 🔫 Gestur menembak (**Jempol + Telunjuk**) + ucapkan `fire` / `ball` / `fireball`\n"
            "- ⚡ **Thunderbolt**: 🤘 Tangan metal (**Telunjuk + Kelingking**) + ucapkan `thunder` / `bolt` / `thunderbolt`\n"
            "- 🌪️ **Wind Cutter**: 🖐️ Semua jari terbuka (**5 jari buka**) + ucapkan `wind` / `cutter` / `wind cutter`"
        )

        stage_html = gr.HTML(value=render_stage_html(0, "", active=False))

        with gr.Row():
            with gr.Column(scale=1):
                video_in = gr.Image(
                    sources=["webcam"],
                    streaming=True,
                    type="numpy",
                    label="Kamera Webcam (MediaPipe Hand Tracking)",
                )
                annotated_video = gr.Image(
                    label="Deteksi Tangan & Gestur (Overlay MediaPipe + FPS)",
                    type="numpy",
                    format="jpeg",
                    interactive=False,
                )
                gesture_status = gr.Markdown(value="✋ Aktifkan kamera untuk mendeteksi gestur tangan.")

            with gr.Column(scale=1):
                audio_in = gr.Audio(
                    sources=["microphone"],
                    streaming=True,
                    type="numpy",
                    label="Mikrofon Streaming (Ucapkan Fireball / Thunderbolt / Wind Cutter)",
                )
                with gr.Row():
                    test_fb_btn = gr.Button("🔥 Tes Fireball", variant="primary")
                    test_tb_btn = gr.Button("⚡ Tes Thunderbolt", variant="primary")
                    test_wc_btn = gr.Button("🌪️ Tes Wind Cutter", variant="primary")
                reset_btn = gr.Button("Reset", variant="secondary")

                latest_text = gr.Textbox(
                    label="Transkrip Streaming / Status Mantra",
                    value="Menunggu suara...",
                    interactive=False,
                )
                history_md = gr.Markdown(value="*Belum ada ucapan terdeteksi.*")

        video_in.stream(
            fn=process_video_frame,
            inputs=[video_in, gesture_state],
            outputs=[annotated_video, gesture_status, gesture_state],
            stream_every=0.001,
            concurrency_limit=None,
            show_progress="hidden",
        )
        audio_in.stream(
            fn=process_audio_chunk,
            inputs=[audio_in, session_state, gesture_state],
            outputs=[stage_html, latest_text, history_md, session_state],
            stream_every=0.35,
            concurrency_limit=None,
            show_progress="hidden",
        )
        test_fb_btn.click(
            fn=lambda s: trigger_test_spell("fireball", s),
            inputs=[session_state],
            outputs=[stage_html, latest_text, history_md, session_state],
            show_progress="hidden",
        )
        test_tb_btn.click(
            fn=lambda s: trigger_test_spell("thunderbolt", s),
            inputs=[session_state],
            outputs=[stage_html, latest_text, history_md, session_state],
            show_progress="hidden",
        )
        test_wc_btn.click(
            fn=lambda s: trigger_test_spell("wind_cutter", s),
            inputs=[session_state],
            outputs=[stage_html, latest_text, history_md, session_state],
            show_progress="hidden",
        )
        reset_btn.click(
            fn=reset_session,
            inputs=None,
            outputs=[
                stage_html,
                latest_text,
                history_md,
                gesture_status,
                session_state,
                gesture_state,
            ],
            show_progress="hidden",
        )

    return demo


if __name__ == "__main__":
    # Eagerly verify STT models on startup so missing model paths fail fast.
    get_recognizer()
    app = build_demo()
    app.launch(server_name="127.0.0.1", server_port=7860)
