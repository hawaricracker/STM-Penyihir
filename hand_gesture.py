"""MediaPipe hand landmark detection and spell gesture classification."""

from __future__ import annotations

import math
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

HAND_LANDMARKER_MODEL_NAME = "hand_landmarker.task"
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Standard 21-point MediaPipe hand skeleton connections.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky + palm
)

GESTURE_META: dict[str, dict[str, Any]] = {
    "fireball": {
        "label": "Gestur Menembak (Jempol + Telunjuk)",
        "short_label": "MENEMBAK -> FIREBALL",
        "icon": "🔫",
        "color_rgb": (255, 132, 43),
    },
    "thunderbolt": {
        "label": "Tangan Metal (Telunjuk + Kelingking)",
        "short_label": "METAL -> THUNDERBOLT",
        "icon": "🤘",
        "color_rgb": (56, 217, 255),
    },
    "wind_cutter": {
        "label": "Semua Jari Terbuka",
        "short_label": "TERBUKA -> WIND CUTTER",
        "icon": "🖐️",
        "color_rgb": (52, 235, 168),
    },
}

DEFAULT_HAND_COLOR_RGB = (203, 213, 225)


@dataclass(frozen=True)
class FingerStates:
    """Boolean extension state for each finger of a detected hand."""

    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool

    def as_summary(self) -> str:
        names = [
            name
            for name, is_open in (
                ("Jempol", self.thumb),
                ("Telunjuk", self.index),
                ("Tengah", self.middle),
                ("Manis", self.ring),
                ("Kelingking", self.pinky),
            )
            if is_open
        ]
        return ", ".join(names) if names else "Mengepal"


@dataclass(frozen=True)
class GestureDetectionResult:
    """Outcome of running MediaPipe hand tracking on a single camera frame."""

    spell_id: str | None
    fingers: FingerStates | None
    hands_detected: int
    annotated_frame: np.ndarray | None
    status_text: str


def _dist2d(a: Any, b: Any) -> float:
    return math.hypot(float(a.x) - float(b.x), float(a.y) - float(b.y))


def detect_finger_states(landmarks: Sequence[Any]) -> FingerStates:
    """Classify which of the 5 fingers are extended using orientation-invariant distances.

    Works regardless of whether the hand points upward, sideways (finger gun), or tilted.
    """
    wrist = landmarks[0]
    thumb_cmc, thumb_mcp, thumb_ip, thumb_tip = (
        landmarks[1],
        landmarks[2],
        landmarks[3],
        landmarks[4],
    )
    index_mcp = landmarks[5]
    pinky_mcp = landmarks[17]

    # Thumb: extended when tip is farther from pinky base, index base, and thumb CMC than IP/MCP.
    thumb_far_from_pinky = _dist2d(pinky_mcp, thumb_tip) > _dist2d(pinky_mcp, thumb_mcp) * 1.12
    thumb_straight = _dist2d(thumb_cmc, thumb_tip) > _dist2d(thumb_cmc, thumb_ip) * 1.12
    thumb_away_from_index = _dist2d(index_mcp, thumb_tip) > _dist2d(index_mcp, thumb_ip) * 1.05
    thumb_open = thumb_far_from_pinky and thumb_straight and thumb_away_from_index

    def _finger_open(mcp_idx: int, pip_idx: int, tip_idx: int) -> bool:
        mcp = landmarks[mcp_idx]
        pip = landmarks[pip_idx]
        tip = landmarks[tip_idx]
        return (
            _dist2d(wrist, tip) > _dist2d(wrist, pip) * 1.12
            and _dist2d(mcp, tip) > _dist2d(mcp, pip) * 1.25
        )

    return FingerStates(
        thumb=thumb_open,
        index=_finger_open(5, 6, 8),
        middle=_finger_open(9, 10, 12),
        ring=_finger_open(13, 14, 16),
        pinky=_finger_open(17, 18, 20),
    )


def classify_spell_gesture(fingers: FingerStates) -> str | None:
    """Map finger extension states to one of the 3 wizard spells.

    - fireball: thumb + index extended, middle/ring/pinky folded (finger gun)
    - thunderbolt: index + pinky extended, middle/ring folded (metal / rock horns)
    - wind_cutter: all 5 fingers extended (open palm)
    """
    if (
        fingers.thumb
        and fingers.index
        and not fingers.middle
        and not fingers.ring
        and not fingers.pinky
    ):
        return "fireball"

    if (
        fingers.index
        and fingers.pinky
        and not fingers.middle
        and not fingers.ring
    ):
        return "thunderbolt"

    if (
        fingers.thumb
        and fingers.index
        and fingers.middle
        and fingers.ring
        and fingers.pinky
    ):
        return "wind_cutter"

    return None


def _draw_hand_overlay(
    frame_rgb: np.ndarray,
    landmarks: Sequence[Any],
    color_rgb: tuple[int, int, int],
) -> None:
    """Draw hand skeleton connections and 21 landmark joints directly on an RGB frame."""
    h, w = frame_rgb.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame_rgb, points[start_idx], points[end_idx], color_rgb, 2, cv2.LINE_AA)

    for idx, pt in enumerate(points):
        radius = 5 if idx in (4, 8, 12, 16, 20) else 3
        cv2.circle(frame_rgb, pt, radius, color_rgb, -1, cv2.LINE_AA)
        cv2.circle(frame_rgb, pt, radius + 1, (15, 23, 42), 1, cv2.LINE_AA)


def _draw_hud_banner(
    frame_rgb: np.ndarray,
    text: str,
    accent_rgb: tuple[int, int, int],
) -> None:
    """Draw a compact semi-transparent banner at the top of the webcam preview."""
    h, w = frame_rgb.shape[:2]
    banner_h = min(44, max(32, h // 9))
    overlay = frame_rgb.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (12, 16, 28), -1)
    cv2.addWeighted(overlay, 0.72, frame_rgb, 0.28, 0, frame_rgb)
    cv2.line(frame_rgb, (0, banner_h), (w, banner_h), accent_rgb, 2)
    cv2.putText(
        frame_rgb,
        text,
        (12, int(banner_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        accent_rgb,
        2,
        cv2.LINE_AA,
    )


def ensure_hand_landmarker_model(models_dir: Path) -> Path:
    """Locate or download MediaPipe's hand_landmarker.task bundle into models_dir."""
    model_path = models_dir / HAND_LANDMARKER_MODEL_NAME
    if model_path.is_file():
        return model_path

    models_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".task.tmp")
    try:
        urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, tmp_path)
        tmp_path.replace(model_path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Gagal mengunduh model MediaPipe '{HAND_LANDMARKER_MODEL_NAME}' ke {model_path}. "
            f"Unduh manual dari {HAND_LANDMARKER_MODEL_URL} dan simpan di folder models."
        ) from exc

    return model_path


class MediaPipeHandDetector:
    """Thread-safe wrapper supporting both legacy mp.solutions.hands and MediaPipe Tasks API."""

    def __init__(self, models_dir: Path, max_num_hands: int = 2) -> None:
        self._lock = threading.Lock()
        self._backend: str = ""
        self._detector: Any = None
        self._mp: Any = None
        self._models_dir = models_dir
        self._max_num_hands = max_num_hands
        self._init_error: str | None = None

    def _ensure_initialized(self) -> None:
        if self._detector is not None or self._init_error is not None:
            return

        try:
            import mediapipe as mp
        except ImportError as exc:
            self._init_error = (
                "Library 'mediapipe' belum terpasang. "
                "Jalankan: pip install -r requirements.txt"
            )
            raise RuntimeError(self._init_error) from exc

        self._mp = mp

        # Prefer legacy mp.solutions.hands when present (zero extra model download).
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._detector = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self._max_num_hands,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.5,
            )
            self._backend = "solutions"
            return

        # MediaPipe 0.10.30+ / 1.x Tasks API
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            model_path = ensure_hand_landmarker_model(self._models_dir)
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=self._max_num_hands,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._detector = mp_vision.HandLandmarker.create_from_options(options)
            self._backend = "tasks"
        except Exception as exc:
            self._init_error = str(exc)
            raise

    def _extract_hands(self, frame_rgb: np.ndarray) -> list[Sequence[Any]]:
        if self._backend == "solutions":
            result = self._detector.process(frame_rgb)
            if not result.multi_hand_landmarks:
                return []
            return [hand.landmark for hand in result.multi_hand_landmarks]

        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(frame_rgb),
        )
        result = self._detector.detect(mp_image)
        return list(result.hand_landmarks) if result.hand_landmarks else []

    def analyze_frame(self, frame_rgb: np.ndarray | None) -> GestureDetectionResult:
        """Detect hands in an RGB numpy frame, classify spell gesture, and draw overlay."""
        if frame_rgb is None or getattr(frame_rgb, "size", 0) == 0:
            return GestureDetectionResult(
                spell_id=None,
                fingers=None,
                hands_detected=0,
                annotated_frame=None,
                status_text="Kamera belum aktif.",
            )

        annotated = np.ascontiguousarray(frame_rgb.copy())
        if annotated.ndim == 2:
            annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2RGB)
        elif annotated.shape[2] == 4:
            annotated = cv2.cvtColor(annotated, cv2.COLOR_RGBA2RGB)

        with self._lock:
            try:
                self._ensure_initialized()
                hands = self._extract_hands(annotated)
            except Exception as exc:
                _draw_hud_banner(annotated, "MediaPipe Error", (248, 113, 113))
                return GestureDetectionResult(
                    spell_id=None,
                    fingers=None,
                    hands_detected=0,
                    annotated_frame=annotated,
                    status_text=f"⚠️ {exc}",
                )

        if not hands:
            _draw_hud_banner(annotated, "Tangan tidak terdeteksi", DEFAULT_HAND_COLOR_RGB)
            return GestureDetectionResult(
                spell_id=None,
                fingers=None,
                hands_detected=0,
                annotated_frame=annotated,
                status_text="✋ Belum ada tangan terdeteksi di kamera.",
            )

        matched_spell: str | None = None
        matched_fingers: FingerStates | None = None
        fallback_fingers: FingerStates | None = None

        for hand_landmarks in hands:
            fingers = detect_finger_states(hand_landmarks)
            spell_id = classify_spell_gesture(fingers)
            if fallback_fingers is None:
                fallback_fingers = fingers

            color = (
                GESTURE_META[spell_id]["color_rgb"]
                if spell_id is not None
                else DEFAULT_HAND_COLOR_RGB
            )
            _draw_hand_overlay(annotated, hand_landmarks, color)

            if spell_id is not None and matched_spell is None:
                matched_spell = spell_id
                matched_fingers = fingers

        if matched_spell is not None and matched_fingers is not None:
            meta = GESTURE_META[matched_spell]
            _draw_hud_banner(annotated, meta["short_label"], meta["color_rgb"])
            status = (
                f"{meta['icon']} **Gestur Siap:** {meta['label']} "
                f"(Jari terbuka: `{matched_fingers.as_summary()}`)"
            )
            return GestureDetectionResult(
                spell_id=matched_spell,
                fingers=matched_fingers,
                hands_detected=len(hands),
                annotated_frame=annotated,
                status_text=status,
            )

        summary = fallback_fingers.as_summary() if fallback_fingers else "-"
        _draw_hud_banner(annotated, f"Gestur belum cocok ({summary})", DEFAULT_HAND_COLOR_RGB)
        return GestureDetectionResult(
            spell_id=None,
            fingers=fallback_fingers,
            hands_detected=len(hands),
            annotated_frame=annotated,
            status_text=f"🖐️ Tangan terdeteksi, tapi belum cocok gestur mantra (Jari terbuka: `{summary}`).",
        )
