"""Synthetic test-video writer for the vision tests (no real footage)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def write_test_video(path: Path, n_frames: int = 45, size=(640, 360), fps: float = 15.0) -> Path:
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()
    rng = np.random.default_rng(0)
    base = rng.integers(60, 200, (h, w, 3), dtype=np.uint8)
    for i in range(n_frames):
        img = base.copy()
        cv2.rectangle(img, (10 + 5 * i, 50), (60 + 5 * i, 120), (0, 0, 255), -1)
        writer.write(img)
    writer.release()
    return path
