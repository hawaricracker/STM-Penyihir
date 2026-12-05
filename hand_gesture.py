"""MediaPipe hand landmark detection and spell gesture classification."""

from __future__ import annotations

from collections import deque
import math
import threading
import time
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

MEDIAPIPE_INPUT_SIZE = 224
MAX_OUTPUT_WIDTH = 480
DETECT_EVERY_N_FRAMES = 10
MIN_TRACKED_LANDMARKS = 16
FPS_WINDOW_SECONDS = 1.0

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
class NormalizedPoint:
    """Normalized 2D landmark coordinate in [0, 1] frame space."""

    x: float
    y: float


@dataclass(frozen=True)
class GestureDetectionResult:
    """Outcome of running MediaPipe hand tracking on a single camera frame."""

    spell_id: str | None
    fingers: FingerStates | None
    hands_detected: int
    annotated_frame: np.ndarray | None
    status_text: str
    fps: float = 0.0
    detect_hz: float = 0.0
    mode: str = "IDLE"
    input_resolution: tuple[int, int] = (0, 0)
    mediapipe_resolution: tuple[int, int] = (MEDIAPIPE_INPUT_SIZE, MEDIAPIPE_INPUT_SIZE)


def _dist2d(a: Any, b: Any, aspect_ratio: float = 1.0) -> float:
    return math.hypot((float(a.x) - float(b.x)) * aspect_ratio, float(a.y) - float(b.y))


def detect_finger_states(landmarks: Sequence[Any], aspect_ratio: float = 1.0) -> FingerStates:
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
    thumb_far_from_pinky = (
        _dist2d(pinky_mcp, thumb_tip, aspect_ratio)
        > _dist2d(pinky_mcp, thumb_mcp, aspect_ratio) * 1.12
    )
    thumb_straight = (
        _dist2d(thumb_cmc, thumb_tip, aspect_ratio)
        > _dist2d(thumb_cmc, thumb_ip, aspect_ratio) * 1.12
    )
    thumb_away_from_index = (
        _dist2d(index_mcp, thumb_tip, aspect_ratio)
        > _dist2d(index_mcp, thumb_ip, aspect_ratio) * 1.05
    )
    thumb_open = thumb_far_from_pinky and thumb_straight and thumb_away_from_index

    def _finger_open(mcp_idx: int, pip_idx: int, tip_idx: int) -> bool:
        mcp = landmarks[mcp_idx]
        pip = landmarks[pip_idx]
        tip = landmarks[tip_idx]
        return (
            _dist2d(wrist, tip, aspect_ratio) > _dist2d(wrist, pip, aspect_ratio) * 1.12
            and _dist2d(mcp, tip, aspect_ratio) > _dist2d(mcp, pip, aspect_ratio) * 1.25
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


def _prepare_mediapipe_frame(frame_rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Resize and center-pad frame_rgb onto a 224x224 RGB canvas preserving aspect ratio."""
    orig_h, orig_w = frame_rgb.shape[:2]
    if orig_h == MEDIAPIPE_INPUT_SIZE and orig_w == MEDIAPIPE_INPUT_SIZE:
        return np.ascontiguousarray(frame_rgb), 1.0, 0, 0

    scale = min(MEDIAPIPE_INPUT_SIZE / orig_w, MEDIAPIPE_INPUT_SIZE / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((MEDIAPIPE_INPUT_SIZE, MEDIAPIPE_INPUT_SIZE, 3), dtype=np.uint8)
    pad_x = (MEDIAPIPE_INPUT_SIZE - new_w) // 2
    pad_y = (MEDIAPIPE_INPUT_SIZE - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return np.ascontiguousarray(canvas), scale, pad_x, pad_y


def _unpad_points_224(
    pts_224: np.ndarray,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
) -> list[NormalizedPoint]:
    """Convert (21, 1, 2) pixel coordinates on the 224x224 canvas to normalized original coords."""
    denom_w = max(scale * orig_w, 1e-6)
    denom_h = max(scale * orig_h, 1e-6)
    coords = pts_224.reshape(-1, 2)
    return [
        NormalizedPoint(
            x=float((px - pad_x) / denom_w),
            y=float((py - pad_y) / denom_h),
        )
        for px, py in coords
    ]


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
    left_text: str,
    accent_rgb: tuple[int, int, int],
    right_text: str = "",
) -> None:
    """Draw a compact semi-transparent banner with gesture label (left) and FPS stats (right)."""
    h, w = frame_rgb.shape[:2]
    banner_h = min(h, 44, max(32, h // 9))
    roi = frame_rgb[:banner_h, :]
    overlay = np.empty_like(roi)
    overlay[:, :] = (12, 16, 28)
    cv2.addWeighted(overlay, 0.72, roi, 0.28, 0, dst=roi)
    line_y = min(banner_h, max(0, h - 1))
    cv2.line(frame_rgb, (0, line_y), (w, line_y), accent_rgb, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.38, min(0.58, w / 920.0))
    thickness = 2 if w >= 480 else 1
    text_y = int(banner_h * 0.68)

    cv2.putText(
        frame_rgb,
        left_text,
        (12, text_y),
        font,
        font_scale,
        accent_rgb,
        thickness,
        cv2.LINE_AA,
    )

    if right_text:
        right_scale = max(0.35, font_scale * 0.88)
        (right_w, _), _ = cv2.getTextSize(right_text, font, right_scale, thickness)
        right_x = max(12, w - right_w - 12)
        cv2.putText(
            frame_rgb,
            right_text,
            (right_x, text_y),
            font,
            right_scale,
            (226, 232, 240),
            thickness,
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
    """Thread-safe wrapper with every-10-frame MediaPipe detection, LK optical-flow tracking, and FPS counter."""

    def __init__(
        self,
        models_dir: Path,
        max_num_hands: int = 1,
        detect_every_n_frames: int = DETECT_EVERY_N_FRAMES,
        max_output_width: int = MAX_OUTPUT_WIDTH,
    ) -> None:
        self._lock = threading.Lock()
        self._backend: str = ""
        self._detector: Any = None
        self._mp: Any = None
        self._models_dir = models_dir
        self._max_num_hands = max_num_hands
        self._detect_every_n_frames = max(1, int(detect_every_n_frames))
        self._max_output_width = max_output_width
        self._init_error: str | None = None
        self._last_timestamp_ms: int = 0
        self._frame_count: int = 0
        self._prev_gray_224: np.ndarray | None = None
        self._tracked_hands_224: list[np.ndarray] = []
        self._frame_times: deque[float] = deque()
        self._detect_times: deque[float] = deque()

    def reset_tracking(self) -> None:
        """Clear optical-flow tracking buffers and FPS windows while keeping monotonic timestamps."""
        with self._lock:
            self._frame_count = 0
            self._prev_gray_224 = None
            self._tracked_hands_224 = []
            self._frame_times.clear()
            self._detect_times.clear()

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

        # MediaPipe 0.10.30+ / 1.x Tasks API in VIDEO mode
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            model_path = ensure_hand_landmarker_model(self._models_dir)
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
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

    def _extract_hands(self, frame_224_rgb: np.ndarray, now: float) -> list[np.ndarray]:
        if self._backend == "solutions":
            result = self._detector.process(frame_224_rgb)
            raw_hands = (
                [hand.landmark for hand in result.multi_hand_landmarks]
                if result.multi_hand_landmarks
                else []
            )
        else:
            ts_ms = int(now * 1000)
            if ts_ms <= self._last_timestamp_ms:
                ts_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts_ms

            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(frame_224_rgb),
            )
            result = self._detector.detect_for_video(mp_image, ts_ms)
            raw_hands = list(result.hand_landmarks) if result.hand_landmarks else []

        return [
            np.array(
                [
                    [[float(lm.x) * MEDIAPIPE_INPUT_SIZE, float(lm.y) * MEDIAPIPE_INPUT_SIZE]]
                    for lm in hand
                ],
                dtype=np.float32,
            )
            for hand in raw_hands
        ]

    @staticmethod
    def _track_hands_lk(
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        hands_224: list[np.ndarray],
    ) -> list[np.ndarray]:
        """Track 21 hand landmarks across intermediate frames with Lucas-Kanade optical flow."""
        kept: list[np.ndarray] = []
        lk_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        for pts in hands_224:
            if pts.shape[0] == 0:
                continue
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray,
                curr_gray,
                pts,
                None,
                winSize=(15, 15),
                maxLevel=2,
                criteria=lk_criteria,
            )
            if next_pts is None or status is None:
                continue

            flat_pts = next_pts.reshape(-1, 2)
            in_bounds = (
                (flat_pts[:, 0] >= -10.0)
                & (flat_pts[:, 0] <= 234.0)
                & (flat_pts[:, 1] >= -10.0)
                & (flat_pts[:, 1] <= 234.0)
            )
            good = (status.ravel() == 1) & in_bounds
            if int(np.sum(good)) < MIN_TRACKED_LANDMARKS:
                continue

            if not np.all(good):
                prev_flat = pts.reshape(-1, 2)
                median_shift = np.median(flat_pts[good] - prev_flat[good], axis=0)
                flat_pts[~good] = prev_flat[~good] + median_shift

            clipped = np.clip(flat_pts, 0.0, float(MEDIAPIPE_INPUT_SIZE - 1))
            kept.append(clipped.reshape(-1, 1, 2).astype(np.float32))
        return kept

    def _update_rate_counters(self, now: float) -> tuple[float, float]:
        cutoff = now - FPS_WINDOW_SECONDS
        while self._frame_times and self._frame_times[0] < cutoff:
            self._frame_times.popleft()
        while self._detect_times and self._detect_times[0] < cutoff:
            self._detect_times.popleft()

        ft = self._frame_times
        if len(ft) >= 2:
            fps = (len(ft) - 1) / max(ft[-1] - ft[0], 1e-3)
        else:
            fps = float(len(ft))
        detect_hz = float(len(self._detect_times))
        return fps, detect_hz

    def analyze_frame(self, frame_rgb: np.ndarray | None) -> GestureDetectionResult:
        """Detect/track hands via 224x224 letterbox, every-10-frame MediaPipe, LK optical flow, and FPS HUD."""
        if frame_rgb is None or getattr(frame_rgb, "size", 0) == 0:
            return GestureDetectionResult(
                spell_id=None,
                fingers=None,
                hands_detected=0,
                annotated_frame=None,
                status_text="Kamera belum aktif.",
            )

        src = frame_rgb
        if src.ndim == 2:
            src = cv2.cvtColor(src, cv2.COLOR_GRAY2RGB)
        elif src.shape[2] == 4:
            src = cv2.cvtColor(src, cv2.COLOR_RGBA2RGB)

        orig_h, orig_w = src.shape[:2]
        if self._max_output_width > 0 and orig_w > self._max_output_width:
            out_h = max(1, int(round(orig_h * (self._max_output_width / orig_w))))
            annotated = np.ascontiguousarray(
                cv2.resize(src, (self._max_output_width, out_h), interpolation=cv2.INTER_LINEAR)
            )
        else:
            annotated = np.ascontiguousarray(src.copy())

        out_h, out_w = annotated.shape[:2]
        frame_224, scale, pad_x, pad_y = _prepare_mediapipe_frame(annotated)
        curr_gray_224 = cv2.cvtColor(frame_224, cv2.COLOR_RGB2GRAY)
        now = time.monotonic()

        with self._lock:
            self._frame_times.append(now)
            self._frame_count += 1
            scheduled_detect = (self._frame_count % self._detect_every_n_frames) == 0
            try:
                if scheduled_detect:
                    self._ensure_initialized()
                    hands_224 = self._extract_hands(frame_224, now)
                    self._detect_times.append(now)
                    self._tracked_hands_224 = hands_224
                    mode = "DETECT"
                else:
                    had_tracked = bool(self._tracked_hands_224)
                    if had_tracked and self._prev_gray_224 is not None:
                        hands_224 = self._track_hands_lk(
                            self._prev_gray_224, curr_gray_224, self._tracked_hands_224
                        )
                        if hands_224:
                            self._tracked_hands_224 = hands_224
                            mode = "TRACK"
                        else:
                            # Re-run MediaPipe immediately when LK loses an actively tracked hand.
                            self._ensure_initialized()
                            hands_224 = self._extract_hands(frame_224, now)
                            self._detect_times.append(now)
                            self._tracked_hands_224 = hands_224
                            mode = "RECOVER"
                    else:
                        hands_224 = []
                        mode = "TRACK"
                self._prev_gray_224 = curr_gray_224
                fps, detect_hz = self._update_rate_counters(now)
            except Exception as exc:
                self._prev_gray_224 = curr_gray_224
                fps, detect_hz = self._update_rate_counters(now)
                fps_badge = f"FPS: {fps:.1f} | MP: 1/{self._detect_every_n_frames}f [ERR]"
                _draw_hud_banner(annotated, "MediaPipe Error", (248, 113, 113), fps_badge)
                return GestureDetectionResult(
                    spell_id=None,
                    fingers=None,
                    hands_detected=0,
                    annotated_frame=annotated,
                    status_text=(
                        f"⚠️ {exc}\n\n"
                        f"📊 **FPS:** `{fps:.1f}` | **MediaPipe:** setiap `{self._detect_every_n_frames}` frame "
                        f"(`{detect_hz:.1f}x/detik`, `ERR`) | **Resize MP:** `224x224` (kamera `{orig_w}x{orig_h}`)"
                    ),
                    fps=fps,
                    detect_hz=detect_hz,
                    mode="ERR",
                    input_resolution=(orig_w, orig_h),
                    mediapipe_resolution=(MEDIAPIPE_INPUT_SIZE, MEDIAPIPE_INPUT_SIZE),
                )

        res_note = (
            f"kamera `{orig_w}x{orig_h}` -> preview `{out_w}x{out_h}`"
            if (out_w, out_h) != (orig_w, orig_h)
            else f"kamera `{orig_w}x{orig_h}`"
        )
        fps_badge = f"FPS: {fps:.1f} | MP: 1/{self._detect_every_n_frames}f [{mode}]"
        metrics_line = (
            f"\n\n📊 **FPS:** `{fps:.1f}` | **MediaPipe:** setiap `{self._detect_every_n_frames}` frame "
            f"(`{detect_hz:.1f}x/detik`, `{mode}`) | **Resize MP:** `{MEDIAPIPE_INPUT_SIZE}x{MEDIAPIPE_INPUT_SIZE}` ({res_note})"
        )

        if not hands_224:
            _draw_hud_banner(annotated, "Tangan tidak terdeteksi", DEFAULT_HAND_COLOR_RGB, fps_badge)
            return GestureDetectionResult(
                spell_id=None,
                fingers=None,
                hands_detected=0,
                annotated_frame=annotated,
                status_text="✋ Belum ada tangan terdeteksi di kamera." + metrics_line,
                fps=fps,
                detect_hz=detect_hz,
                mode=mode,
                input_resolution=(orig_w, orig_h),
                mediapipe_resolution=(MEDIAPIPE_INPUT_SIZE, MEDIAPIPE_INPUT_SIZE),
            )

        aspect_ratio = out_w / max(out_h, 1)
        matched_spell: str | None = None
        matched_fingers: FingerStates | None = None
        fallback_fingers: FingerStates | None = None

        for pts_224 in hands_224:
            hand_orig = _unpad_points_224(pts_224, out_w, out_h, scale, pad_x, pad_y)
            fingers = detect_finger_states(hand_orig, aspect_ratio=aspect_ratio)
            spell_id = classify_spell_gesture(fingers)
            if fallback_fingers is None:
                fallback_fingers = fingers

            color = (
                GESTURE_META[spell_id]["color_rgb"]
                if spell_id is not None
                else DEFAULT_HAND_COLOR_RGB
            )
            _draw_hand_overlay(annotated, hand_orig, color)

            if spell_id is not None and matched_spell is None:
                matched_spell = spell_id
                matched_fingers = fingers

        if matched_spell is not None and matched_fingers is not None:
            meta = GESTURE_META[matched_spell]
            _draw_hud_banner(annotated, meta["short_label"], meta["color_rgb"], fps_badge)
            status = (
                f"{meta['icon']} **Gestur Siap:** {meta['label']} "
                f"(Jari terbuka: `{matched_fingers.as_summary()}`)"
                + metrics_line
            )
            return GestureDetectionResult(
                spell_id=matched_spell,
                fingers=matched_fingers,
                hands_detected=len(hands_224),
                annotated_frame=annotated,
                status_text=status,
                fps=fps,
                detect_hz=detect_hz,
                mode=mode,
                input_resolution=(orig_w, orig_h),
                mediapipe_resolution=(MEDIAPIPE_INPUT_SIZE, MEDIAPIPE_INPUT_SIZE),
            )

        summary = fallback_fingers.as_summary() if fallback_fingers else "-"
        _draw_hud_banner(
            annotated,
            f"Gestur belum cocok ({summary})",
            DEFAULT_HAND_COLOR_RGB,
            fps_badge,
        )
        return GestureDetectionResult(
            spell_id=None,
            fingers=fallback_fingers,
            hands_detected=len(hands_224),
            annotated_frame=annotated,
            status_text=(
                f"🖐️ Tangan terdeteksi, tapi belum cocok gestur mantra (Jari terbuka: `{summary}`)."
                + metrics_line
            ),
            fps=fps,
            detect_hz=detect_hz,
            mode=mode,
            input_resolution=(orig_w, orig_h),
            mediapipe_resolution=(MEDIAPIPE_INPUT_SIZE, MEDIAPIPE_INPUT_SIZE),
        )
