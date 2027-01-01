"""scripts/record.py: clips keep real time, bad names are refused, and a failed recording leaves nothing behind."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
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


def test_a_picture_that_changes_its_size_stops_the_recording(tmp_path):
    """The video file kept only the first second, and the recorder said that all four were saved."""

    class Turned(Camera):
        def read(self):
            ok, frame = super().read()
            return ok, frame if self.now < 1 else frame.transpose(1, 0, 2)

    cam = Turned()
    with pytest.raises(RuntimeError, match="changed its size"):
        record.record(cam, tmp_path / "clip.mp4", 4, cam.clock)
    assert list(tmp_path.iterdir()) == []


def busy_picture(light=120):
    pattern = (np.indices((480, 640)).sum(0) // 16 % 2 * 60 - 30) * (light / 120)
    return np.repeat(np.clip(light + pattern, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


class Still(Camera):
    """Sends one and the same picture, like a paused phone camera. The reads themselves are fast."""

    def __init__(self, picture, until=1e9):
        super().__init__()
        self.picture, self.until = picture, until

    def read(self):
        super().read()
        picture = self.picture.copy()
        if self.now > self.until:
            picture[0, 0] = self.reads % 255
        return True, picture


def test_a_camera_that_keeps_sending_the_same_picture_is_not_filmed(tmp_path):
    """Two clips with different names showed the same moment, so one of them got a wrong label."""
    cam = Still(busy_picture())
    with pytest.raises(RuntimeError, match="keeps sending the same picture"):
        record.record(cam, tmp_path / "clip.mp4", 4, cam.clock)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("cam", [Still(np.zeros((480, 640, 3), np.uint8)), Still(busy_picture(), until=0.8)],
                         ids=["covered camera", "short hiccup"])  # fmt: skip
def test_a_covered_camera_or_a_short_hiccup_is_still_filmed(tmp_path, cam):
    assert record.record(cam, tmp_path / "clip.mp4", 4, cam.clock)[0] == 40


@pytest.mark.parametrize("left", [0, 2000])
def test_a_clip_that_was_not_written_completely_is_never_called_saved(tmp_path, monkeypatch, left):
    """A full disk: OpenCV writes less than it was given, and says nothing."""
    real = cv2.VideoWriter

    def writer(name, *a):
        video = real(name, *a)

        def release():
            if video.isOpened():
                video.release()
                Path(name).write_bytes(Path(name).read_bytes()[:left])

        return SimpleNamespace(isOpened=lambda: True, write=video.write, release=release)

    monkeypatch.setattr(cv2, "VideoWriter", writer)
    cam = Camera()
    with pytest.raises(RuntimeError, match="not complete. Is the disk full"):
        record.record(cam, tmp_path / "clip.mp4", 4, cam.clock)
    assert list(tmp_path.iterdir()) == []


# Runs a script as Terminal does, but with a pretend camera. After 40 pictures of the recording the window is closed.
CLOSED = """
import os, runpy, signal, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
import bench
bench.FOOTAGE, bench.BENCH_DIR = Path(sys.argv[1], "footage"), Path(sys.argv[1], "bench")
closed = getattr(signal, sys.argv[2])

class Camera:
    left = 40
    def isOpened(self):
        return True
    def read(self):
        if list(bench.FOOTAGE.glob("*.part.mp4")):
            self.left -= 1
            if self.left == 0:
                print("half a clip is on the disk", flush=True)
                unlink = Path.unlink
                def again(path, *a, **k):  # the second signal of the same window comes while the clip is being deleted
                    os.kill(os.getpid(), closed)
                    unlink(path, *a, **k)
                Path.unlink = again
                os.kill(os.getpid(), closed)
        time.sleep(0.02)
        return True, np.random.default_rng().integers(60, 190, (360, 640, 3), np.uint8)
    def release(self):
        print("camera released", flush=True)

bench.open_camera, bench.probe = lambda number: Camera(), lambda number: (640, 360)
sys.argv = sys.argv[3:]
runpy.run_path("scripts/" + sys.argv[0], run_name="__main__")
"""


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
@pytest.mark.parametrize(("closed", "command"), [
    ("SIGHUP", ["record.py", "backup", "--seconds", "20", "--wait", "0"]),
    ("SIGTERM", ["record.py", "backup", "--seconds", "20", "--wait", "0"]),
    ("SIGHUP", ["film_day.py", "film", "--day", "1", "--setup", "1", "--empty", "0"]),
    ("SIGTERM", ["film_day.py", "film", "--day", "1", "--setup", "1", "--empty", "0"]),
])  # fmt: skip
def test_closing_the_window_while_filming_leaves_no_half_clip_of_people(tmp_path, closed, command):
    """It stayed on the disk as "....part.mp4", and nothing told the people who were in it."""
    (tmp_path / "bench").mkdir()
    corners = {"C1-R1-S1": [[40, 40], [300, 40], [300, 340], [40, 340]], "C1-R1-S2": [[340, 40], [600, 40], [600, 340], [340, 340]]}
    (tmp_path / "bench" / "seats.json").write_text(json.dumps({"width": 640, "height": 360, "seats": corners}))
    done = subprocess.run([sys.executable, "-c", CLOSED, str(tmp_path), closed, *command],
                          cwd=REPO, input="\n" * 9, capture_output=True, text=True, timeout=60)  # fmt: skip
    assert "half a clip is on the disk" in done.stdout and "camera released" in done.stdout, done.stdout + done.stderr
    assert "Stopped. Nothing was saved." in done.stderr and "Traceback" not in done.stderr
    assert done.stdout.count("half a clip is on the disk") == 1 and done.stdout.count("Enter = film") <= 1  # and asks nothing more
    assert done.returncode == 1 and not list((tmp_path / "footage").glob("*.mp4"))


def test_half_a_clip_from_last_time_is_named_before_the_next_one(tmp_path, monkeypatch, capsys):
    """The computer went off while filming, or Windows closed the window too fast."""
    monkeypatch.setattr(record, "FOLDER", tmp_path)
    monkeypatch.setattr(record.bench, "open_camera", lambda n: Camera(stop_after=0))
    record.main(["day1_setup02_bar-up_belt-off"])
    assert "half a clip" not in capsys.readouterr().err
    (tmp_path / "day1_setup01_bar-up_belt-off.part.mp4").write_bytes(b"half")
    record.main(["day1_setup02_bar-up_belt-off"])
    said = capsys.readouterr().err
    assert "half a clip" in said and str(tmp_path / "day1_setup01_bar-up_belt-off.part.mp4") in said
    assert (tmp_path / "day1_setup01_bar-up_belt-off.part.mp4").exists()  # another window may be filming it right now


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


def film(monkeypatch, tmp_path, capsys, picture_at, seats=None, name="day1_setup01_bar-up"):
    """Runs the real command on pretend pictures. Returns the WARNING lines."""

    class Scene(Camera):
        def read(self):
            super().read()
            picture = picture_at(self.now).copy()
            picture[0, 0] = self.reads % 255  # a live camera never sends the same picture twice
            return True, picture

    cam = Scene()
    (tmp_path / "bench").mkdir()
    if seats:
        (tmp_path / "bench" / "seats.json").write_text(json.dumps(seats))
    monkeypatch.setattr(record.bench, "BENCH_DIR", tmp_path / "bench")
    monkeypatch.setattr(record, "FOLDER", tmp_path)
    monkeypatch.setattr(record.bench, "open_camera", lambda n: cam)
    monkeypatch.setattr(record.time, "monotonic", cam.clock)
    monkeypatch.setattr(record.record, "__defaults__", (cam.clock,))
    assert record.main([name, "--seconds", "4", "--wait", "1"]) == 0
    assert (tmp_path / f"{name}.mp4").is_file()  # the clip is kept either way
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


FITS = {"width": 640, "height": 480, "seats": {"C1-R1-S1": LEFT, "C1-R1-S2": RIGHT}}  # the pretend camera is 4:3 too
ONE_CLIP = ["day1_setup01_bar-up", "--seconds", "1", "--wait", "0"]


def start(monkeypatch, tmp_path, seats=None, demo_note=None):
    """A pretend camera and an own data folder. Returns the list of camera numbers that get opened."""
    cam, opened = Camera(), []
    (tmp_path / "bench").mkdir()
    if seats:
        (tmp_path / "bench" / "seats.json").write_text(json.dumps(seats))
    if demo_note is not None:
        (tmp_path / "bench" / "camera.json").write_text(demo_note)
    monkeypatch.setattr(record.bench, "BENCH_DIR", tmp_path / "bench")
    monkeypatch.setattr(record, "FOLDER", tmp_path)
    monkeypatch.setattr(record.bench, "open_camera", lambda n: opened.append(n) or cam)
    monkeypatch.setattr(record.time, "monotonic", cam.clock)
    monkeypatch.setattr(record.record, "__defaults__", (cam.clock,))
    return opened


def test_the_demo_notes_its_camera_for_the_filming_tools(tmp_path, monkeypatch):
    monkeypatch.setattr(record.bench, "BENCH_DIR", tmp_path)
    assert record.bench.last_camera() is None and record.which_camera(None) == (0, None)
    record.bench.remember_camera(2)
    assert record.bench.last_camera() == 2 and record.which_camera(None) == (2, None)


def test_it_films_the_camera_the_demo_last_used_and_says_which(tmp_path, monkeypatch, capsys):
    opened = start(monkeypatch, tmp_path, demo_note='{"camera": 3}')
    assert record.main(ONE_CLIP) == 0 and opened == [3]
    said = capsys.readouterr()
    assert "Filming camera 3, picture 64x48." in said.out and "you are filming" not in said.err


def test_another_camera_than_the_demos_is_filmed_with_a_warning(tmp_path, monkeypatch, capsys):
    opened = start(monkeypatch, tmp_path, demo_note='{"camera": 3}')
    assert record.main([*ONE_CLIP, "--camera", "1"]) == 0 and opened == [1]
    assert "WARNING: you are filming camera 1, but the demo last used camera 3" in capsys.readouterr().err


@pytest.mark.parametrize(
    "note",
    [None, "", "{", "[]", '{"other": 1}', '{"camera": "1"}', '{"camera": 12}', '{"camera": -1}', '{"camera": true}',
     '{"camera": 1.0}', '{"camera": 1, "pad": "' + "x" * 2000 + '"}'],
)  # fmt: skip
def test_without_a_readable_note_from_the_demo_it_films_camera_0(tmp_path, monkeypatch, capsys, note):
    opened = start(monkeypatch, tmp_path, demo_note=note)
    assert record.main(ONE_CLIP) == 0 and opened == [0]
    said = capsys.readouterr()
    assert "Filming camera 0, picture 64x48." in said.out and "you are filming" not in said.err


@pytest.mark.parametrize("days_ago", [0, 3])
def test_it_says_which_seats_it_uses_and_warns_when_they_were_not_drawn_today(tmp_path, monkeypatch, capsys, days_ago):
    start(monkeypatch, tmp_path, seats=FITS)
    drawn = time.time() - days_ago * 86400
    os.utime(tmp_path / "bench" / "seats.json", (drawn, drawn))
    assert record.main(ONE_CLIP) == 0
    said = capsys.readouterr()
    assert f"Seats: {tmp_path / 'bench' / 'seats.json'}, drawn " in said.out
    assert ("WARNING: these seats were not drawn today" in said.err) is bool(days_ago)


def test_a_clip_of_a_whole_setup_is_not_filmed_when_the_seats_do_not_fit_the_camera(tmp_path, monkeypatch, capsys):
    start(monkeypatch, tmp_path, seats={**FITS, "width": 480, "height": 640})  # drawn on an upright picture
    assert record.main([*ONE_CLIP, "--setup-clip", "64x48"]) == 1
    err = capsys.readouterr().err
    assert "Not filmed: the seat map was drawn on a 3:4 picture, but this camera gives a 4:3 picture (64x48)" in err
    assert "Step 2 of docs/team/JOSEPH.md" in err and "run with --reset-seats first" not in err
    assert not list(tmp_path.glob("*.mp4"))
    assert record.main(ONE_CLIP) == 0  # one clip by hand is filmed, and it says what that costs
    err = capsys.readouterr().err
    assert "cannot be imported with this seat map" in err and "run with --reset-seats first" not in err


def test_a_clip_of_a_whole_setup_is_not_filmed_with_a_camera_of_another_size(tmp_path, monkeypatch, capsys):
    """The phone camera dropped out and the laptop's own camera took its number: same shape, other view."""
    start(monkeypatch, tmp_path, seats=FITS)
    assert record.main([*ONE_CLIP, "--setup-clip", "128x96"]) == 1
    err = capsys.readouterr().err
    assert "Not filmed: the camera gives a 64x48 picture now, but this setup started with 128x96" in err
    assert not list(tmp_path.glob("*.mp4"))


def test_a_clip_of_a_whole_setup_leaves_the_camera_and_seat_lines_to_film_day(tmp_path, monkeypatch, capsys):
    opened = start(monkeypatch, tmp_path, seats=FITS, demo_note='{"camera": 3}')
    assert record.main([*ONE_CLIP, "--camera", "1", "--setup-clip", "64x48"]) == 0 and opened == [1]
    said = capsys.readouterr()
    assert "Filming camera" not in said.out and "Seats:" not in said.out and "you are filming" not in said.err


def test_the_step_it_sends_people_to_exists():
    guide = (record.bench.REPO / "docs" / "team" / "JOSEPH.md").read_text(encoding="utf-8")
    assert "### Step 2. Fit the seats to your chairs" in guide and "Step 2 of docs/team/JOSEPH.md" in record.REDRAW


def test_the_backup_clip_keeps_its_own_seats_and_may_cover_the_camera(monkeypatch, tmp_path, capsys):
    """For demo day. The demo's seats may be drawn again before the clip is needed, and row 8 of the demo script covers
    the camera on purpose, so a dark picture in the middle is no reason to film it again."""
    seats = {"width": 640, "height": 480, "seats": {"C1-R1-S1": [[0, 0], [300, 0], [300, 480]], "C1-R1-S2": [[320, 0], [640, 0], [640, 480]]}}  # fmt: skip
    covered = np.zeros((480, 640, 3), np.uint8)
    warnings = film(
        monkeypatch, tmp_path, capsys, lambda t: covered if t > 3 else busy_picture(), seats, record.BACKUP
    )
    assert warnings == []
    assert json.loads((tmp_path / "backup_seats.json").read_text()) == seats


def test_only_the_backup_clip_gets_its_own_seats(monkeypatch, tmp_path, capsys):
    """Next to a clip of a filming day such a file would look like the notes of film_day.py."""
    seats = {"width": 640, "height": 480, "seats": {"C1-R1-S1": [[0, 0], [300, 0], [300, 480]], "C1-R1-S2": [[320, 0], [640, 0], [640, 480]]}}  # fmt: skip
    film(monkeypatch, tmp_path, capsys, lambda t: busy_picture(), seats)
    assert not list(tmp_path.glob("*_seats.json"))


OTHER_SHAPE = {"width": 640, "height": 360, "seats": {"C1-R1-S1": [[0, 0], [300, 0], [300, 360]], "C1-R1-S2": [[320, 0], [640, 0], [640, 360]]}}  # fmt: skip


def test_a_backup_clip_never_keeps_the_seats_of_an_older_one(monkeypatch, tmp_path, capsys):
    """The old backup clip was deleted, and the saved seats do not fit the camera of today."""
    (tmp_path / "backup_seats.json").write_text("of the older clip")
    warnings = film(monkeypatch, tmp_path, capsys, lambda t: busy_picture(), OTHER_SHAPE, record.BACKUP)
    assert not (tmp_path / "backup_seats.json").exists() and (tmp_path / "backup.mp4").is_file()
    assert "this backup has no seats and its words would be wrong" in warnings[-1]
    assert "delete this clip and film it again" in warnings[-1]


def test_a_backup_clip_of_a_demo_with_the_default_seats_keeps_those(monkeypatch, tmp_path, capsys):
    """Else it would play with the seats that somebody draws later for another place of the camera."""
    (tmp_path / "backup_seats.json").write_text("of the older clip")
    assert film(monkeypatch, tmp_path, capsys, lambda t: busy_picture(), None, record.BACKUP) == []
    own = json.loads((tmp_path / "backup_seats.json").read_text())
    assert (own["width"], own["height"]) == (640, 480)
    left, right = record.seat_regions(640, 480, own).values()
    assert max(x for x, _ in left) <= 320 <= min(x for x, _ in right)  # the left and the right half of the picture
    assert record.seat_regions(640, 480, own) == record.seat_regions(640, 480, None)
