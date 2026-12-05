"""Gradio arcane arena: MediaPipe hand gestures + live streaming STT cast 3 spells."""

from __future__ import annotations

from difflib import SequenceMatcher
import html
import re
import tarfile
import threading
import time
import urllib.request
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
MAX_LIVE_ASR_SAMPLES = int(2.2 * TARGET_SAMPLE_RATE)
MAX_LIVE_WHISPER_SAMPLES = MAX_LIVE_ASR_SAMPLES
MIN_LIVE_DECODE_INTERVAL = 0.30
MIN_LIVE_DECODE_INTERVAL_BY_ENGINE: dict[str, float] = {
    "moonshine": 0.30,
    "whisper": 0.45,
}
SILENCE_FLUSH_SAMPLES = int(0.8 * TARGET_SAMPLE_RATE)
GESTURE_GRACE_SECONDS = 2.0
KWS_SAME_SPELL_COOLDOWN = 1.0
FUZZY_MATCH_THRESHOLD = 0.72

MOONSHINE_DIR_NAME = "sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27"
MOONSHINE_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2"
)
WHISPER_DIR_NAME = "sherpa-onnx-whisper-tiny.en"
VAD_FILE_NAME = "silero_vad.onnx"
KWS_DIR_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
KWS_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2"
)
KWS_KEYWORDS_FILE_NAME = "spell_keywords.txt"

SPELL_KEYWORD_SPECS: tuple[tuple[str, str, float, float], ...] = (
    ("fireball", "FIREBALL", 2.0, 0.15),
    ("fireball", "FIRE BALL", 2.0, 0.15),
    ("fireball", "FIRE WALL", 2.0, 0.15),
    ("fireball", "FAYER", 2.0, 0.15),
    ("fireball", "FIRE", 1.8, 0.22),
    ("fireball", "BALL", 1.8, 0.22),
    ("thunderbolt", "THUNDERBOLT", 2.0, 0.15),
    ("thunderbolt", "THUNDER BOLT", 2.0, 0.15),
    ("thunderbolt", "THUNDER", 2.0, 0.15),
    ("thunderbolt", "TUNDER", 2.0, 0.15),
    ("thunderbolt", "TANDER", 2.0, 0.15),
    ("thunderbolt", "BOLT", 1.8, 0.22),
    ("thunderbolt", "BOLD", 1.8, 0.22),
    ("wind_cutter", "WIND CUTTER", 2.0, 0.15),
    ("wind_cutter", "CUTTER", 2.0, 0.15),
    ("wind_cutter", "CARTER", 2.0, 0.15),
    ("wind_cutter", "KATER", 2.0, 0.15),
    ("wind_cutter", "WIND", 1.8, 0.22),
    ("wind_cutter", "WIN", 1.8, 0.22),
)

SPELL_FUZZY_TARGETS: dict[str, tuple[str, ...]] = {
    "fireball": ("fireball", "fire ball", "fire", "ball"),
    "thunderbolt": ("thunderbolt", "thunder bolt", "thunder", "bolt"),
    "wind_cutter": ("wind cutter", "wind", "cutter"),
}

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
        "pattern_src": r"\b(?:fire\s*balls?|fire\s+walls?|firewalls?|fire\s+bowls?|fire|fayers?|faya|fyre|balls?)\b",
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
        "pattern_src": r"\b(?:thunder\s*bolts?|thunder\s+bold|thunder\s+boards?|thunder|tunder|tander|sander|bolts?|bold)\b",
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
        "pattern_src": r"\b(?:wind\s*cutters?|win\s+cutters?|wind\s+carters?|wind|cutters?|katers?|carters?)\b",
    },
}

FIREBALL_PATTERN = re.compile(SPELLS["fireball"]["pattern_src"])
COMBINED_SPELL_PATTERN = re.compile(
    "|".join(f"(?P<{spell_id}>{meta['pattern_src']})" for spell_id, meta in SPELLS.items())
)

_MODELS_DIR: Path | None = None
_RECOGNIZER: sherpa_onnx.OfflineRecognizer | None = None
_MOONSHINE_RECOGNIZER: sherpa_onnx.OfflineRecognizer | None = None
_KEYWORD_SPOTTER: sherpa_onnx.KeywordSpotter | None = None
_HAND_DETECTOR: MediaPipeHandDetector | None = None
_MODEL_INIT_LOCK = threading.Lock()


def resolve_models_dir() -> Path:
    """Locate the directory containing STT / KWS / VAD models."""
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "models",
        base_dir.parent / "sherpa-stt-preview" / "models",
    ]
    for candidate in candidates:
        if (
            (candidate / MOONSHINE_DIR_NAME).is_dir()
            or (candidate / KWS_DIR_NAME).is_dir()
            or (
                (candidate / VAD_FILE_NAME).is_file()
                and (candidate / WHISPER_DIR_NAME).is_dir()
            )
        ):
            return candidate
    return base_dir / "models"


def get_models_dir() -> Path:
    global _MODELS_DIR
    if _MODELS_DIR is None:
        _MODELS_DIR = resolve_models_dir()
    return _MODELS_DIR


def _resolve_existing_file(model_dir: Path, *names: str) -> Path:
    for name in names:
        candidate = model_dir / name
        if candidate.is_file():
            return candidate
    return model_dir / names[0]


def _load_tokens_table(tokens_path: Path) -> dict[str, int]:
    tokens_table: dict[str, int] = {}
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            tokens_table[parts[0]] = int(parts[1])
    return tokens_table


def encode_phrase_to_bpe_tokens(phrase: str, tokens_table: dict[str, int]) -> list[str]:
    """Split an uppercase English phrase into minimal BPE tokens from tokens.txt."""
    result: list[str] = []
    for raw_word in phrase.strip().split():
        word = "\u2581" + raw_word.upper()
        n = len(word)
        dp: list[tuple[int, int, list[str]] | None] = [None] * (n + 1)
        dp[0] = (0, 0, [])
        for i in range(n):
            state = dp[i]
            if state is None:
                continue
            count, id_sum, seq = state
            for j in range(i + 1, n + 1):
                sub = word[i:j]
                tok_id = tokens_table.get(sub)
                if tok_id is None:
                    continue
                cand = (count + 1, id_sum + tok_id, seq + [sub])
                existing = dp[j]
                if existing is None or (cand[0], cand[1]) < (existing[0], existing[1]):
                    dp[j] = cand
        final_state = dp[n]
        if final_state is None:
            raise ValueError(f"Tidak dapat mengkodekan kata '{raw_word}' ke token BPE.")
        result.extend(final_state[2])
    return result


def ensure_kws_model(models_dir: Path) -> Path:
    """Return local KWS model directory, downloading and extracting if missing."""
    kws_dir = models_dir / KWS_DIR_NAME
    if (kws_dir / "tokens.txt").is_file():
        return kws_dir

    models_dir.mkdir(parents=True, exist_ok=True)
    tmp_arc = models_dir / f"{KWS_DIR_NAME}.tar.bz2.tmp"
    try:
        urllib.request.urlretrieve(KWS_MODEL_URL, tmp_arc)
        with tarfile.open(tmp_arc, "r:bz2") as tar:
            tar.extractall(models_dir)
    finally:
        if tmp_arc.exists():
            tmp_arc.unlink(missing_ok=True)

    if not (kws_dir / "tokens.txt").is_file():
        raise FileNotFoundError(f"Ekstraksi model KWS tidak lengkap di {kws_dir}")
    return kws_dir


def ensure_spell_keywords_file(kws_dir: Path) -> Path:
    """Generate spell_keywords.txt with BPE tokens, score, threshold, and @spell__WORD labels."""
    tokens_path = kws_dir / "tokens.txt"
    tokens_table = _load_tokens_table(tokens_path)
    lines: list[str] = []
    for spell_id, phrase, score, threshold in SPELL_KEYWORD_SPECS:
        tokens = encode_phrase_to_bpe_tokens(phrase, tokens_table)
        label = f"{spell_id}__{phrase.replace(' ', '_')}"
        lines.append(f"{' '.join(tokens)} :{score:.2f} #{threshold:.2f} @{label}")

    content = "\n".join(lines) + "\n"
    keywords_path = kws_dir / KWS_KEYWORDS_FILE_NAME
    if not keywords_path.is_file() or keywords_path.read_text(encoding="utf-8") != content:
        keywords_path.write_text(content, encoding="utf-8")
    return keywords_path


def load_keyword_spotter(models_dir: Path) -> sherpa_onnx.KeywordSpotter:
    """Load the streaming Zipformer KeywordSpotter for instant spell detection."""
    kws_dir = ensure_kws_model(models_dir)
    encoder = _resolve_existing_file(
        kws_dir,
        "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
        "encoder-epoch-12-avg-2-chunk-16-left-64.onnx",
    )
    decoder = _resolve_existing_file(
        kws_dir,
        "decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
        "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    )
    joiner = _resolve_existing_file(
        kws_dir,
        "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
        "joiner-epoch-12-avg-2-chunk-16-left-64.onnx",
    )
    tokens = kws_dir / "tokens.txt"
    keywords_file = ensure_spell_keywords_file(kws_dir)

    missing = [str(p) for p in (encoder, decoder, joiner, tokens, keywords_file) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "File model KWS tidak lengkap:\n  - " + "\n  - ".join(missing)
        )

    return sherpa_onnx.KeywordSpotter(
        tokens=str(tokens),
        encoder=str(encoder),
        decoder=str(decoder),
        joiner=str(joiner),
        keywords_file=str(keywords_file),
        num_threads=2,
        sample_rate=TARGET_SAMPLE_RATE,
        feature_dim=80,
        keywords_score=2.0,
        keywords_threshold=0.18,
        provider="cpu",
    )


def get_keyword_spotter() -> sherpa_onnx.KeywordSpotter:
    global _KEYWORD_SPOTTER
    if _KEYWORD_SPOTTER is None:
        with _MODEL_INIT_LOCK:
            if _KEYWORD_SPOTTER is None:
                _KEYWORD_SPOTTER = load_keyword_spotter(get_models_dir())
    return _KEYWORD_SPOTTER


def ensure_moonshine_model(models_dir: Path) -> Path:
    """Return local Moonshine v2 model directory, downloading and extracting if missing."""
    ms_dir = models_dir / MOONSHINE_DIR_NAME
    if (ms_dir / "tokens.txt").is_file() and (
        (ms_dir / "encoder_model.ort").is_file()
        or (ms_dir / "encoder_model.onnx").is_file()
    ):
        return ms_dir

    models_dir.mkdir(parents=True, exist_ok=True)
    tmp_arc = models_dir / f"{MOONSHINE_DIR_NAME}.tar.bz2.tmp"
    try:
        urllib.request.urlretrieve(MOONSHINE_MODEL_URL, tmp_arc)
        with tarfile.open(tmp_arc, "r:bz2") as tar:
            tar.extractall(models_dir)
    finally:
        if tmp_arc.exists():
            tmp_arc.unlink(missing_ok=True)

    if not (ms_dir / "tokens.txt").is_file():
        raise FileNotFoundError(f"Ekstraksi model Moonshine v2 tidak lengkap di {ms_dir}")
    return ms_dir


def load_moonshine_recognizer(models_dir: Path) -> sherpa_onnx.OfflineRecognizer:
    """Load the Moonshine v2 Tiny EN offline recognizer (fast variable-length encoder)."""
    ms_dir = ensure_moonshine_model(models_dir)
    encoder = _resolve_existing_file(ms_dir, "encoder_model.ort", "encoder_model.onnx")
    decoder = _resolve_existing_file(
        ms_dir, "decoder_model_merged.ort", "decoder_model_merged.onnx"
    )
    tokens = ms_dir / "tokens.txt"

    missing = [str(p) for p in (encoder, decoder, tokens) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "File model Moonshine v2 tidak lengkap:\n  - " + "\n  - ".join(missing)
        )

    return sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
        encoder=str(encoder),
        decoder=str(decoder),
        tokens=str(tokens),
        num_threads=4,
        decoding_method="greedy_search",
    )


def get_moonshine_recognizer() -> sherpa_onnx.OfflineRecognizer:
    global _MOONSHINE_RECOGNIZER
    if _MOONSHINE_RECOGNIZER is None:
        with _MODEL_INIT_LOCK:
            if _MOONSHINE_RECOGNIZER is None:
                _MOONSHINE_RECOGNIZER = load_moonshine_recognizer(get_models_dir())
    return _MOONSHINE_RECOGNIZER


def load_recognizer(models_dir: Path) -> sherpa_onnx.OfflineRecognizer:
    """Load the shared Whisper tiny.en offline recognizer."""
    whisper_dir = models_dir / WHISPER_DIR_NAME
    encoder = _resolve_existing_file(
        whisper_dir, "tiny.en-encoder.int8.onnx", "tiny.en-encoder.onnx"
    )
    decoder = _resolve_existing_file(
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
        num_threads=4,
        decoding_method="greedy_search",
    )


def get_recognizer() -> sherpa_onnx.OfflineRecognizer:
    global _RECOGNIZER
    if _RECOGNIZER is None:
        with _MODEL_INIT_LOCK:
            if _RECOGNIZER is None:
                _RECOGNIZER = load_recognizer(get_models_dir())
    return _RECOGNIZER


def get_hand_detector() -> MediaPipeHandDetector:
    global _HAND_DETECTOR
    if _HAND_DETECTOR is None:
        with _MODEL_INIT_LOCK:
            if _HAND_DETECTOR is None:
                try:
                    models_dir = get_models_dir()
                except FileNotFoundError:
                    models_dir = Path(__file__).resolve().parent / "models"
                _HAND_DETECTOR = MediaPipeHandDetector(models_dir=models_dir, max_num_hands=1)
    return _HAND_DETECTOR


def create_vad() -> sherpa_onnx.VoiceActivityDetector:
    """Create a fresh per-session Silero VAD instance tuned to reject ambient noise."""
    vad_model = get_models_dir() / VAD_FILE_NAME
    if not vad_model.is_file():
        raise FileNotFoundError(f"File model Silero VAD tidak ditemukan: {vad_model}")
    vad_config = sherpa_onnx.VadModelConfig()
    vad_config.silero_vad.model = str(vad_model)
    vad_config.silero_vad.threshold = 0.5
    vad_config.silero_vad.min_silence_duration = 0.45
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


def fuzzy_match_for_gesture(
    text: str,
    active_gesture: str | None,
    threshold: float = FUZZY_MATCH_THRESHOLD,
) -> list[tuple[str, str]]:
    """Fallback phonetic/fuzzy match gated strictly by the active hand gesture."""
    if not active_gesture or active_gesture not in SPELL_FUZZY_TARGETS:
        return []

    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    if not words:
        return []

    targets = SPELL_FUZZY_TARGETS[active_gesture]
    matches: list[tuple[str, str]] = []
    idx = 0
    while idx < len(words):
        matched_span = False
        if idx + 1 < len(words) and len(words[idx]) >= 3 and len(words[idx + 1]) >= 3:
            bigram = f"{words[idx]} {words[idx + 1]}"
            if any(
                SequenceMatcher(None, bigram, target).ratio() >= threshold
                for target in targets
            ):
                matches.append((active_gesture, bigram))
                idx += 2
                matched_span = True
        if matched_span:
            continue

        word = words[idx]
        if len(word) >= 3 and any(
            SequenceMatcher(None, word, target).ratio() >= threshold
            for target in targets
        ):
            matches.append((active_gesture, word))
        idx += 1

    return matches


def is_fireball_trigger(text: str) -> bool:
    """Return True when the text contains 'fire', 'ball', or 'fireball'."""
    return any(spell_id == "fireball" for spell_id, _ in find_spell_matches(text))


def transcribe_segment(samples: np.ndarray, engine: str = "moonshine") -> str:
    """Decode one 16 kHz mono float32 audio segment with Moonshine v2 or Whisper."""
    recognizer = get_recognizer() if engine == "whisper" else get_moonshine_recognizer()
    stream = recognizer.create_stream()
    stream.accept_waveform(TARGET_SAMPLE_RATE, samples)
    recognizer.decode_stream(stream)
    return str(stream.result.text).strip()


def _new_session() -> dict[str, Any]:
    return {
        "lock": threading.Lock(),
        "vad": None,
        "kws_stream": None,
        "kws_last_hit": {},
        "cast_count": 0,
        "spell_counts": {spell_id: 0 for spell_id in SPELLS},
        "history": [],
        "pre_roll": np.empty(0, dtype=np.float32),
        "active_buffer": np.empty(0, dtype=np.float32),
        "in_speech": False,
        "seen_triggers": 0,
        "prev_live_matches": [],
        "last_live_decode_at": 0.0,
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
    session["prev_live_matches"] = []
    session["last_live_decode_at"] = 0.0
    session["silence_samples"] = 0


def _append_active_samples(session: dict[str, Any], samples: np.ndarray) -> None:
    """Append samples to the active speech window capped at MAX_WINDOW_SAMPLES."""
    buf: np.ndarray = session["active_buffer"]
    if buf.size + samples.size <= MAX_WINDOW_SAMPLES:
        session["active_buffer"] = np.concatenate([buf, samples])
        return
    session["active_buffer"] = np.concatenate([buf, samples])[-MAX_WINDOW_SAMPLES:]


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


def _get_session_vad(session: dict[str, Any]) -> sherpa_onnx.VoiceActivityDetector:
    if session["vad"] is None:
        session["vad"] = create_vad()
    return session["vad"]


def _get_session_kws_stream(session: dict[str, Any]) -> sherpa_onnx.OnlineStream:
    if session["kws_stream"] is None:
        session["kws_stream"] = get_keyword_spotter().create_stream()
    return session["kws_stream"]


def _parse_kws_label(raw_label: str) -> tuple[str, str] | None:
    """Parse KWS output '@spell_id__WORD' or 'spell_id__WORD' into (spell_id, readable_word)."""
    cleaned = raw_label.strip().lstrip("@")
    if "__" not in cleaned:
        return None
    spell_id, word_part = cleaned.split("__", 1)
    if spell_id not in SPELLS:
        return None
    return spell_id, word_part.replace("_", " ").lower()


def _overlap_prefix_len(
    prev: list[tuple[str, str]],
    curr: list[tuple[str, str]],
) -> int:
    """Return length of longest suffix of prev that matches a prefix of curr."""
    max_k = min(len(prev), len(curr))
    for k in range(max_k, 0, -1):
        if prev[-k:] == curr[:k]:
            return k
    return 0


def _evaluate_matches(
    matches: list[tuple[str, str]],
    session: dict[str, Any],
    gesture_state: dict[str, Any] | None,
    *,
    is_sliding_window: bool = False,
) -> tuple[str | None, str, str | None]:
    """Check newly detected spell words against the active MediaPipe hand gesture.

    Returns (cast_spell_id, trigger_word, mismatch_spell_id).
    """
    if is_sliding_window:
        overlap = _overlap_prefix_len(session["prev_live_matches"], matches)
        new_matches = matches[overlap:]
        session["prev_live_matches"] = matches
        if not new_matches:
            return None, "", None
        session["seen_triggers"] += len(new_matches)
    else:
        if len(matches) <= session["seen_triggers"]:
            session["prev_live_matches"] = matches
            return None, "", None
        new_matches = matches[session["seen_triggers"] :]
        session["seen_triggers"] = len(matches)
        session["prev_live_matches"] = matches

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


def _process_audio_chunk_kws(
    samples: np.ndarray,
    session: dict[str, Any],
    gesture_state: dict[str, Any] | None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Decode normalized 16 kHz mono samples via streaming sherpa-onnx KeywordSpotter."""
    kws = get_keyword_spotter()
    kws_stream = _get_session_kws_stream(session)
    kws_stream.accept_waveform(TARGET_SAMPLE_RATE, samples)

    cast_spell_id: str | None = None
    triggered_text = ""
    triggered_word = ""
    latest_text = ""
    history_updated = False

    while kws.is_ready(kws_stream):
        kws.decode_stream(kws_stream)
        raw_hit = str(kws.get_result(kws_stream)).strip()
        if not raw_hit:
            continue

        kws.reset_stream(kws_stream)
        parsed = _parse_kws_label(raw_hit)
        if parsed is None:
            break

        spell_id, word = parsed
        now = time.monotonic()
        last_hit = float(session["kws_last_hit"].get(spell_id, 0.0))
        if (now - last_hit) < KWS_SAME_SPELL_COOLDOWN:
            break

        session["kws_last_hit"][spell_id] = now
        active_gesture = get_active_gesture_spell(gesture_state)
        if active_gesture == spell_id:
            session["cast_count"] += 1
            session["spell_counts"][spell_id] = session["spell_counts"].get(spell_id, 0) + 1
            cast_spell_id = spell_id
            triggered_text = word
            triggered_word = word
            session["history"].append((word, spell_id, "cast"))
            latest_text = f"⚡ [KWS] {word} -> {SPELLS[spell_id]['title']}!"
        else:
            session["history"].append((word, spell_id, "mismatch"))
            latest_text = _format_mismatch_notice(spell_id, word, active_gesture)
        history_updated = True
        break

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


def _collect_spell_matches(text: str, active_gesture: str | None) -> list[tuple[str, str]]:
    """Find accent-tolerant regex matches, falling back to gesture-gated fuzzy match."""
    matches = find_spell_matches(text)
    if not matches and active_gesture in SPELLS:
        matches = fuzzy_match_for_gesture(text, active_gesture)
    return matches


def _process_audio_chunk_asr(
    samples: np.ndarray,
    session: dict[str, Any],
    gesture_state: dict[str, Any] | None,
    engine: str = "moonshine",
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Process normalized 16 kHz mono samples via Silero VAD + Moonshine v2 or Whisper."""
    vad = _get_session_vad(session)
    vad.accept_waveform(samples)

    if vad.is_speech_detected():
        if not session["in_speech"]:
            session["active_buffer"] = np.concatenate([session["pre_roll"], samples])[
                -MAX_WINDOW_SAMPLES:
            ]
            session["in_speech"] = True
            session["seen_triggers"] = 0
            session["prev_live_matches"] = []
            session["last_live_decode_at"] = 0.0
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
    active_gesture = get_active_gesture_spell(gesture_state)
    live_prefix = "🌙 [Moonshine]" if engine == "moonshine" else "🎙️ [Whisper]"

    if not vad.empty():
        while not vad.empty():
            segment = np.asarray(vad.front.samples, dtype=np.float32)
            vad.pop()
            final_text = transcribe_segment(segment, engine=engine)
            if not final_text:
                continue

            matches = _collect_spell_matches(final_text, active_gesture)
            c_spell, word, m_spell = _evaluate_matches(matches, session, gesture_state)
            if c_spell is not None:
                cast_spell_id = c_spell
                triggered_text = final_text
                triggered_word = word
                session["history"].append((final_text, c_spell, "cast"))
                latest_text = final_text
            elif m_spell is not None:
                session["history"].append((final_text, m_spell, "mismatch"))
                latest_text = _format_mismatch_notice(m_spell, final_text, active_gesture)
            else:
                session["history"].append((final_text, None, "speech"))
                latest_text = final_text
            history_updated = True

        _reset_speech_window(session)
    elif session["in_speech"] and session["silence_samples"] >= SILENCE_FLUSH_SAMPLES:
        if session["active_buffer"].size >= MIN_STREAM_SAMPLES:
            final_text = transcribe_segment(session["active_buffer"], engine=engine)
            if final_text:
                matches = _collect_spell_matches(final_text, active_gesture)
                c_spell, word, m_spell = _evaluate_matches(matches, session, gesture_state)
                if c_spell is not None:
                    cast_spell_id = c_spell
                    triggered_text = final_text
                    triggered_word = word
                    session["history"].append((final_text, c_spell, "cast"))
                    latest_text = final_text
                elif m_spell is not None:
                    session["history"].append((final_text, m_spell, "mismatch"))
                    latest_text = _format_mismatch_notice(m_spell, final_text, active_gesture)
                else:
                    session["history"].append((final_text, None, "speech"))
                    latest_text = final_text
                history_updated = True

        vad.reset()
        _reset_speech_window(session)
    elif session["in_speech"] and session["active_buffer"].size >= MIN_STREAM_SAMPLES:
        now = time.monotonic()
        decode_interval = MIN_LIVE_DECODE_INTERVAL_BY_ENGINE.get(engine, 0.30)
        if (now - float(session["last_live_decode_at"])) >= decode_interval:
            session["last_live_decode_at"] = now
            full_buf = session["active_buffer"]
            is_sliding = full_buf.size > MAX_LIVE_ASR_SAMPLES
            live_window = full_buf[-MAX_LIVE_ASR_SAMPLES:] if is_sliding else full_buf
            live_text = transcribe_segment(live_window, engine=engine)
            if live_text:
                matches = _collect_spell_matches(live_text, active_gesture)
                c_spell, word, m_spell = _evaluate_matches(
                    matches,
                    session,
                    gesture_state,
                    is_sliding_window=is_sliding,
                )
                if c_spell is not None:
                    cast_spell_id = c_spell
                    triggered_text = live_text
                    triggered_word = word
                    latest_text = f"{live_prefix} {live_text}"
                elif m_spell is not None:
                    latest_text = _format_mismatch_notice(m_spell, live_text, active_gesture)
                else:
                    latest_text = f"{live_prefix} {live_text}"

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


def _process_audio_chunk_whisper(
    samples: np.ndarray,
    session: dict[str, Any],
    gesture_state: dict[str, Any] | None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Backwards-compatible wrapper running Whisper ASR mode."""
    return _process_audio_chunk_asr(samples, session, gesture_state, engine="whisper")


def process_audio_chunk(
    audio: tuple[int, np.ndarray] | None,
    session: dict[str, Any] | None,
    gesture_state: dict[str, Any] | None,
    stt_mode: str = "moonshine",
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Route live microphone chunks to Moonshine v2 (default), Whisper, or KeywordSpotter."""
    if session is None:
        session = _new_session()

    if audio is None:
        return gr.skip(), gr.skip(), gr.skip(), session

    sample_rate, data = audio
    samples = normalize_audio(sample_rate, data)
    if samples.size == 0:
        return gr.skip(), gr.skip(), gr.skip(), session

    with session["lock"]:
        if stt_mode == "kws":
            return _process_audio_chunk_kws(samples, session, gesture_state)
        engine = "whisper" if stt_mode == "whisper" else "moonshine"
        return _process_audio_chunk_asr(samples, session, gesture_state, engine=engine)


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
                    format="jpeg",
                    webcam_options=gr.WebcamOptions(
                        mirror=True,
                        constraints={
                            "video": {
                                "width": {"ideal": 480},
                                "height": {"ideal": 360},
                                "frameRate": {"ideal": 30},
                            }
                        },
                    ),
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
                stt_mode = gr.Radio(
                    choices=[
                        ("🌙 Moonshine v2 (Cepat & Tahan Aksen)", "moonshine"),
                        ("🎙️ Whisper tiny.en (Akurat & Tahan Aksen)", "whisper"),
                        ("⚡ KeywordSpotter (Ultra-Ringan)", "kws"),
                    ],
                    value="moonshine",
                    label="Mode STT Mantra",
                )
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
            stream_every=0.033,
            concurrency_limit=1,
            show_progress="hidden",
        )
        audio_in.stream(
            fn=process_audio_chunk,
            inputs=[audio_in, session_state, gesture_state, stt_mode],
            outputs=[stage_html, latest_text, history_md, session_state],
            stream_every=0.25,
            concurrency_limit=1,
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
    # Eagerly warm the default Moonshine v2 STT engine on startup so missing model files fail fast.
    get_moonshine_recognizer()
    app = build_demo()
    app.launch(server_name="127.0.0.1", server_port=7860)
