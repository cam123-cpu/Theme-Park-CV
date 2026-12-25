"""scripts/bench.py first_picture(): the launcher's own first look at the camera gives up by the clock and says
that it is still waiting. Before, a camera that opened but gave no pictures meant 44 silent seconds on a Mac."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("ctd_bench_first", REPO / "scripts" / "bench.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

STILL = "Still waiting for the first picture from the camera ..."


class Camera:
    """A pretend camera on a pretend clock: each failed read takes ``read_s``; picture number ``works_at`` works."""

    def __init__(self, read_s: float, works_at: int | None = None, opened: bool = True):
        self.now, self.read_s, self.works_at, self.opened, self.reads = 0.0, read_s, works_at, opened, 0

    def isOpened(self):  # noqa: N802
        return self.opened

    def read(self):
        self.reads += 1
        if self.works_at is not None and self.reads >= self.works_at:
            return True, np.zeros((48, 64, 3), np.uint8)
        self.now += self.read_s
        return False, None


@pytest.fixture
def clock(monkeypatch):
    def use(cam):
        monkeypatch.setattr(bench.time, "monotonic", lambda: cam.now)
        monkeypatch.setattr(bench.time, "sleep", lambda s: setattr(cam, "now", cam.now + s))
        return cam

    return use


def test_a_mac_camera_that_gives_no_pictures_is_given_up_after_ten_seconds_not_forty_four(clock, capsys):
    cam = clock(Camera(read_s=1.0))  # a Mac waits a second in every failed read
    assert bench.first_picture(cam) is None
    assert 10.0 <= cam.now <= 11.5 and cam.reads <= 11
    assert capsys.readouterr().out.count(STILL) == 1  # said once, after about three seconds


def test_a_camera_that_fails_at_once_is_given_the_same_ten_seconds(clock, capsys):
    cam = clock(Camera(read_s=0.0))  # only the pauses between reads take time
    assert bench.first_picture(cam) is None
    assert 10.0 <= cam.now <= 10.2
    assert capsys.readouterr().out.count(STILL) == 1


@pytest.mark.parametrize(
    ("works_at", "said"), [(1, 0), (15, 0), (60, 1)], ids=["at once", "after 1.4 s", "after 5.9 s"]
)
def test_a_camera_that_wakes_up_gives_its_size(clock, capsys, works_at, said):
    cam = clock(Camera(read_s=0.0, works_at=works_at))
    assert bench.first_picture(cam) == (64, 48)
    assert capsys.readouterr().out.count(STILL) == said  # quiet while the wait is short


def test_a_camera_that_is_not_open_is_not_read(clock, capsys):
    cam = clock(Camera(read_s=1.0, opened=False))
    assert bench.first_picture(cam) is None and cam.reads == 0 and capsys.readouterr().out == ""
