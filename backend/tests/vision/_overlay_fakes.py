"""Shared fakes for the overlay / motion-tracking tests (no models, no network)."""

from __future__ import annotations

import numpy as np

from app.domain.models import Keypoint
from app.vision.detectors import Detection
from app.vision.pose import MEDIAPIPE_LANDMARKS

# 640x360 frames on platform_cam_1: seats C1-R1-S1 x 20..165, C1-R1-S2 170..315,
# C1-R2-S1 325..470, C1-R2-S2 475..620, all y 100..310.
RIDER_A = Detection("person", 0, 0.9, (30.0, 110.0, 150.0, 300.0))  # seated in C1-R1-S1
RIDER_B = Detection("person", 0, 0.85, (335.0, 110.0, 455.0, 300.0))  # seated in C1-R2-S1
PLATFORM_1 = Detection("person", 0, 0.8, (180.0, 150.0, 260.0, 355.0))  # feet below the seats
PLATFORM_2 = Detection("person", 0, 0.8, (520.0, 150.0, 600.0, 355.0))
PHONE_IN_A_HAND = Detection("cell phone", 67, 0.8, (110.0, 198.0, 126.0, 214.0))  # at rider A's right wrist

_SEATED = {
    "nose": (0.5, 0.08), "left_eye": (0.45, 0.06), "right_eye": (0.55, 0.06), "left_ear": (0.4, 0.07),
    "right_ear": (0.6, 0.07), "left_shoulder": (0.3, 0.22), "right_shoulder": (0.7, 0.22),
    "left_elbow": (0.28, 0.38), "right_elbow": (0.72, 0.38), "left_wrist": (0.3, 0.5), "right_wrist": (0.72, 0.5),
    "left_hip": (0.38, 0.6), "right_hip": (0.62, 0.6), "left_knee": (0.1, 0.62), "right_knee": (0.3, 0.62),
    "left_ankle": (0.1, 0.95), "right_ankle": (0.3, 0.95),
}  # fmt: skip
_STANDING = dict(_SEATED, left_knee=(0.38, 0.82), right_knee=(0.62, 0.82), left_ankle=(0.38, 0.98),
                 right_ankle=(0.62, 0.98))  # fmt: skip


class FakePose:
    """Stands in for MediaPipe: 33 named landmarks laid out inside the crop box
    (seated layout for squat boxes, standing layout for tall ones)."""

    name = "fake-pose"
    method = "mediapipe"
    available = True
    error = None

    def __init__(self) -> None:
        self.calls: list[tuple[float, float, float, float]] = []

    def estimate(self, frame_bgr, bbox):
        self.calls.append(tuple(bbox))
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        layout = _STANDING if h / max(w, 1) > 2.0 else _SEATED
        out = []
        for name in MEDIAPIPE_LANDMARKS:
            fx, fy = layout.get(name, (0.5, 0.5))
            out.append(Keypoint(name=name, x=x1 + fx * w, y=y1 + fy * h, confidence=0.9 if name in layout else 0.2))
        return out

    def close(self) -> None:
        pass


def textured_frame(w: int = 640, h: int = 360, seed: int = 0) -> np.ndarray:
    """Smooth gradient background with high-frequency texture inside the person head areas,
    so blur is measurable and JPEG keeps the background close to the original."""
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx * 255 / w), (yy * 255 / h), np.full_like(xx, 128)], axis=2).astype(np.uint8)
    rng = np.random.default_rng(seed)
    for d in (RIDER_A, RIDER_B, PLATFORM_1, PLATFORM_2):
        x1, y1, x2, y2 = (int(v) for v in d.bbox)
        hy2 = y1 + int(0.3 * (y2 - y1))
        base[y1:hy2, x1:x2] = rng.integers(0, 255, (hy2 - y1, x2 - x1, 3), dtype=np.uint8)
    return base
