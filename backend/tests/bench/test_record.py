"""scripts/record.py: clips keep real time, bad names are refused, and a failed recording leaves nothing behind."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import record  # noqa: E402


class Camera:
    """A pretend camera with its own clock, so 20 seconds take no time."""

    def __init__(self, fps=30.0, stop_after=None, freeze_at=None):
        self.now, self.step, self.reads = 0.0, 1 / fps, 0
        self.stop_after, self.freeze_at, self.released = stop_after, freeze_at, False

    def clock(self):
        return self.now

    def isOpened(self):  # noqa: N802
        return True

    def read(self):
        self.reads += 1
        self.now += 5 if self.reads == self.freeze_at else self.step
        if self.stop_after is not None and self.reads > self.stop_after:
            return False, None
        return True, np.full((48, 64, 3), self.reads % 255, np.uint8)

    def release(self):
        self.released = True


@pytest.mark.parametrize("fps", [30.0, 7.0])
def test_a_clip_keeps_real_time_on_fast_and_slow_cameras(tmp_path, fps):
    cam, path = Camera(fps), tmp_path / "clip.mp4"
    assert record.record(cam, path, 4, cam.clock) == (40, (64, 48))
    assert cam.now == pytest.approx(4, abs=0.3)
    video = cv2.VideoCapture(str(path))
    assert video.get(cv2.CAP_PROP_FPS) == record.FPS and video.get(cv2.CAP_PROP_FRAME_COUNT) == 40
    video.release()
    assert [p.name for p in tmp_path.iterdir()] == ["clip.mp4"]


@pytest.mark.parametrize(("cam", "why"), [(Camera(stop_after=20), "stopped"), (Camera(freeze_at=20), "froze")])
def test_a_broken_recording_is_thrown_away(tmp_path, monkeypatch, cam, why):
    monkeypatch.setattr(record.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match=why):
        record.record(cam, tmp_path / "clip.mp4", 4, cam.clock)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["Joseph", "day1", "day1_setup01_Bar-Up", "../day1_setup01_x", "day1_setup01_bar up"])
def test_names_that_do_not_follow_the_pattern_are_refused(name):
    with pytest.raises(SystemExit):
        record.main([name])


def test_an_old_clip_is_never_overwritten_and_the_camera_is_let_go(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(record, "FOLDER", tmp_path)
    cam = Camera()
    monkeypatch.setattr(record.bench, "open_camera", lambda n: cam)
    monkeypatch.setattr(record.time, "monotonic", cam.clock)
    monkeypatch.setattr(record.record, "__defaults__", (cam.clock,))
    args = ["day1_setup01_bar-down_belt-off", "--seconds", "2", "--wait", "1"]
    assert record.main(args) == 0 and cam.released
    saved = (tmp_path / "day1_setup01_bar-down_belt-off.mp4").read_bytes()
    assert record.main(args) == 1 and "already exists" in capsys.readouterr().err
    assert (tmp_path / "day1_setup01_bar-down_belt-off.mp4").read_bytes() == saved


def test_clips_land_where_git_ignores_them():
    assert record.FOLDER.relative_to(record.bench.REPO).parts[0] == "data"


def test_ctrl_c_during_the_countdown_is_calm(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(record, "FOLDER", tmp_path)
    cam = Camera()

    def ctrl_c():
        if cam.reads > 3:
            raise KeyboardInterrupt
        return cam.now

    monkeypatch.setattr(record.bench, "open_camera", lambda n: cam)
    monkeypatch.setattr(record.time, "monotonic", ctrl_c)
    assert record.main(["day1_setup01_bar-up"]) == 1
    assert "Nothing was saved" in capsys.readouterr().err and cam.released and list(tmp_path.iterdir()) == []


def busy_picture(light=120):
    pattern = (np.indices((480, 640)).sum(0) // 16 % 2 * 60 - 30) * (light / 120)
    return np.repeat(np.clip(light + pattern, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


def film(monkeypatch, tmp_path, capsys, picture_at, seats=None):
    """Runs the real command on pretend pictures. Returns the WARNING lines."""

    class Scene(Camera):
        def read(self):
            super().read()
            return True, picture_at(self.now)

    cam = Scene()
    (tmp_path / "bench").mkdir()
    if seats:
        (tmp_path / "bench" / "seats.json").write_text(json.dumps(seats))
    monkeypatch.setattr(record.bench, "BENCH_DIR", tmp_path / "bench")
    monkeypatch.setattr(record, "FOLDER", tmp_path)
    monkeypatch.setattr(record.bench, "open_camera", lambda n: cam)
    monkeypatch.setattr(record.time, "monotonic", cam.clock)
    monkeypatch.setattr(record.record, "__defaults__", (cam.clock,))
    assert record.main(["day1_setup01_bar-up", "--seconds", "4", "--wait", "1"]) == 0
    assert (tmp_path / "day1_setup01_bar-up.mp4").is_file()  # the clip is kept either way
    return [line for line in capsys.readouterr().err.splitlines() if line.startswith("WARNING")]


@pytest.mark.parametrize(
    ("picture", "problem"),
    [
        (busy_picture(), None),
        (np.full((480, 640, 3), 120, np.uint8), "wall behind is too plain"),
        (busy_picture(10), "too dark"),
        (np.full((480, 640, 3), 254, np.uint8), "too bright"),
    ],
)
def test_warns_before_and_after_filming_something_the_demo_cannot_read(tmp_path, monkeypatch, capsys, picture, problem):
    warnings = film(monkeypatch, tmp_path, capsys, lambda now: picture)
    assert len(warnings) == (2 if problem else 0) and all(problem in w for w in warnings)


def test_a_view_that_goes_dark_halfway_is_noticed(tmp_path, monkeypatch, capsys):
    warnings = film(monkeypatch, tmp_path, capsys, lambda now: busy_picture(120 if now < 3 else 5))
    assert len(warnings) == 1 and "too dark or too bright (at 2 s)" in warnings[0]


LEFT, RIGHT = [[20, 80], [250, 80], [250, 440], [20, 440]], [[330, 80], [620, 80], [620, 440], [330, 440]]


@pytest.mark.parametrize("size", [(640, 480), (1280, 960)])
def test_a_seat_in_front_of_a_plain_wall_is_named(tmp_path, monkeypatch, capsys, size):
    picture = busy_picture()
    picture[:, :250] = 180  # 39% of the picture: under the limit for the whole view, but it fills the left seat
    sx, sy = size[0] / 640, size[1] / 480  # drawn on a picture of another size: scaled
    seats = {k: [[x * sx, y * sy] for x, y in p] for k, p in (("C1-R1-S1", LEFT), ("C1-R1-S2", RIGHT))}
    warnings = film(monkeypatch, tmp_path, capsys, lambda now: picture, {"width": size[0], "height": size[1], "seats": seats})
    assert len(warnings) == 2 and all("seat C1-R1-S1 is blocked from view, or it looks too plain" in w for w in warnings)


def test_a_seat_map_from_another_camera_is_said_not_guessed(tmp_path, monkeypatch, capsys):
    seats = {"width": 480, "height": 640, "seats": {"C1-R1-S1": LEFT, "C1-R1-S2": RIGHT}}
    warnings = film(monkeypatch, tmp_path, capsys, lambda now: busy_picture(), seats)
    assert len(warnings) == 1 and "single seats are not checked" in warnings[0]
