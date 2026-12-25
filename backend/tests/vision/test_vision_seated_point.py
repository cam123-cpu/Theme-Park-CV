"""Who counts as sitting in a seat: ride cameras look at the feet, the two-chair bench at the body."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.config import load_ride_config
from app.domain.models import Occupancy
from app.vision.detectors import Detection
from app.vision.overlay import seat_readings
from app.vision.pipeline import VideoSource

REPO = Path(__file__).resolve().parents[3]
# 640x480 bench picture, left chair (20,80)-(310,440): legs reach the bottom edge, below the seat outline.
SEATED = (60, 100, 280, 480)
BETWEEN = (180, 100, 460, 480)  # its middle, x=320, is in the 310-330 gap between the chairs


def occupancy(fake_detector, seated_point: str | None, box) -> list[Occupancy]:
    config = load_ride_config(REPO / "config/rides/webcam_bench.yaml").config.model_copy(deep=True)
    if seated_point is not None:
        config.camera("webcam_bench").seated_point = seated_point
    source = VideoSource(
        config,
        "webcam_bench",
        "unused",
        detector=fake_detector([Detection("person", 0, 0.9, box)]),
        enable_pose=False,
    )
    rng = np.random.default_rng(0)
    for i in range(6):
        frame = rng.integers(0, 255, (480, 640, 3), np.uint8)
        out = source._process(frame, 1000 + i / 10, 1000 + i / 10, 1000 + i / 10)
    seats = {s.seat_id: s.occupancy for s in out.observation.seats}
    return [seats["C1-R1-S1"], seats["C1-R1-S2"]]


def test_the_bench_sees_a_seated_person_whose_legs_hang_below_the_chair_outline(fake_detector):
    assert occupancy(fake_detector, None, SEATED) == [Occupancy.OCCUPIED, Occupancy.EMPTY]


def test_a_ride_camera_never_takes_that_person_for_a_rider_but_does_not_call_the_seat_empty(fake_detector):
    assert occupancy(fake_detector, "feet", SEATED)[0] is Occupancy.UNKNOWN


def test_the_screen_is_told_when_it_is_not_sure():
    unsure = seat_readings({"reason": "unconfirmed or non-seated person overlaps seat"})
    assert "overlaps seat" in unsure.unsure and seat_readings({}).unsure is None


def test_someone_between_the_chairs_is_in_neither(fake_detector):
    assert Occupancy.OCCUPIED not in occupancy(fake_detector, None, BETWEEN)


@pytest.mark.parametrize("path", sorted((REPO / "config/rides").glob("*.yaml")), ids=lambda p: p.stem)
def test_only_the_bench_webcam_uses_the_body(path):
    for cam in load_ride_config(path).config.cameras:
        assert cam.seated_point == ("body" if cam.camera_id == "webcam_bench" else "feet")
