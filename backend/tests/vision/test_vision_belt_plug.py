"""The belt classifier plug: placeholder is "not observed"; a supplied classifier reaches the seat observation."""

from __future__ import annotations

import time

import numpy as np

from app.domain.models import BeltState
from app.domain.policies import seat_value_observed
from app.vision.belt import PlaceholderBeltClassifier, create_belt_classifier
from app.vision.pipeline import VideoSource


def test_placeholder_is_never_an_observation(tmp_path):
    clf = create_belt_classifier(tmp_path)
    assert isinstance(clf, PlaceholderBeltClassifier)
    assert clf.classify(np.zeros((9, 9, 3), np.uint8)) == (BeltState.NOT_VISIBLE, 0.0)
    assert clf.detail() == {"belt_model": "none"}


def test_supplied_classifier_reaches_every_seat(ride_config, test_video, fake_detector):
    class FakeBelt:
        name, trained, shapes = "fake", True, []

        def classify(self, crop_bgr):
            self.shapes.append(crop_bgr.shape)
            return BeltState.UNBUCKLED, 0.6

        def detail(self):
            return {"belt_model": "fake", "belt_probs": {"UNBUCKLED": 0.9}}

    belt = FakeBelt()
    src = VideoSource(ride_config, "platform_cam_1", str(test_video), detector=fake_detector(), belt=belt, enable_pose=False)
    try:
        t0, frame = time.monotonic(), None
        while time.monotonic() - t0 < 6 and not (frame and frame.observation.seats):
            frame = src.next_frame(time.time())
            time.sleep(0.005)
    finally:
        src.close()
    seats = frame.observation.seats
    assert seats and all((s.belt, s.belt_conf) == (BeltState.UNBUCKLED, 0.6) for s in seats)
    assert all(s.detail["belt_model"] == "fake" and seat_value_observed(s, "belt") for s in seats)
    assert all(min(shape[:2]) > 0 for shape in belt.shapes)
