from __future__ import annotations

import pytest
from _vision_videos import write_test_video

from app.vision.detectors import Detection


class FakeDetector:
    """Deterministic stand-in for YOLOX; returns fixed detections (frame pixels)."""

    name = "fake-detector"
    version = "test"
    available = True
    error = None

    def __init__(self, detections: list[Detection] | None = None) -> None:
        self.detections = detections or []
        self.calls = 0

    def detect(self, frame_bgr):
        self.calls += 1
        return list(self.detections)


@pytest.fixture
def test_video(tmp_path):
    return write_test_video(tmp_path / "clip.avi")


@pytest.fixture
def short_video(tmp_path):
    return write_test_video(tmp_path / "short.avi", n_frames=6)


@pytest.fixture
def fake_detector():
    return FakeDetector
