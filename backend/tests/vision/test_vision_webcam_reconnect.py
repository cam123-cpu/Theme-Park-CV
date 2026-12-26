"""A webcam that drops out is opened again, and nothing from before the gap is carried over."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from app.domain.models import CameraStatus
from app.vision.pipeline import FROZEN_TEXT, SLOW_TEXT, PipelineSettings, VideoSource, _Capture

GONE = OSError("USB device gone")


def _noise(seed, shape=(48, 64, 3)):
    return np.random.default_rng(seed).integers(0, 255, shape, np.uint8)


class ScriptedWebcam:
    """One list of reads per time it is opened; None = cannot be opened. The last item repeats forever.
    Every picture is a different one, as from a live camera."""

    def __init__(self, *sessions, shape=(48, 64, 3)):
        self.sessions, self.shape = list(sessions), shape
        self.opens = self.released = self.pictures = 0
        self.go = threading.Event()  # the webcam only comes back when the test says so

    def make(self, *_args):
        if self.opens and not self.go.is_set():
            return _Session(self, None)
        self.opens += 1
        return _Session(self, self.sessions.pop(0) if self.sessions else None)


class _Session:
    def __init__(self, cam, reads):
        self.cam, self.reads = cam, reads

    def isOpened(self):  # noqa: N802
        return self.reads is not None

    def get(self, _prop):
        return 0.0

    def read(self):
        time.sleep(0.002)
        item = self.reads[0] if len(self.reads) == 1 else self.reads.pop(0)
        if isinstance(item, Exception):
            raise item
        if not item:
            return False, None
        self.cam.pictures += 1
        return True, _noise(self.cam.pictures, self.cam.shape)

    def release(self):
        self.cam.released += 1


def capture(cam, **kw):
    c = _Capture("webcam", 0, False, time.monotonic, 2, 0.001, reconnect_s=0.01, **kw)
    c._make_capture = cam.make
    return c


def until(check, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.005)
    return False


@pytest.mark.parametrize("problem", [False, GONE], ids=["no picture", "device error"])
def test_stays_failed_until_a_frame_arrives_then_recovers(problem):
    cam = ScriptedWebcam(
        [True, True, problem], [False], [True]
    )  # lost; reopens but sends nothing; really back
    c = capture(cam)
    c.start()
    try:
        assert until(lambda: c.failed)
        seen = c.seq
        time.sleep(0.05)
        assert (
            c.failed and c.error and c.seq == seen and c.is_alive()
        )  # still trying, still reported as failed
        cam.go.set()
        assert until(lambda: c.seq > seen)
        assert not c.failed and c.error is None and c.reconnects == 1 and cam.opens == 3
    finally:
        c.stop()
    assert not c.is_alive() and cam.released >= 3  # every opened camera was let go


def _warnings(caplog, *parts):
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    return [m for m in said if all(p in m for p in parts)]


@pytest.mark.parametrize("problem", [False, GONE], ids=["no picture", "device error"])
def test_terminal_says_once_that_the_webcam_was_lost_and_once_that_it_is_back(problem, caplog):
    """JOSEPH.md sends people to Terminal when the screen waits for the camera. Before, a webcam that had been
    working and was unplugged was tried again without a word."""
    cam = ScriptedWebcam([True, True, problem], [problem], [problem], [problem], [True])
    cam.go.set()  # it can be opened every time, but gives no picture until the fifth
    c = capture(cam)
    with caplog.at_level(logging.INFO):
        c.start()
        try:
            assert until(lambda: c.reconnects == 1)
        finally:
            c.stop()
    assert cam.opens == 5
    lost = _warnings(caplog, "webcam 0 was lost", "Trying again every 0.01 s.")
    assert len(lost) == 1, lost
    assert ("USB device gone" if problem else "stopped delivering frames") in lost[0]
    assert len(_warnings(caplog, "webcam 0 is back")) == 1
    assert sum(1 for r in caplog.records if r.exc_info) == (
        1 if problem else 0
    )  # the details, also only once


def test_a_new_kind_of_crash_while_trying_again_is_shown_too(caplog):
    cam = ScriptedWebcam(
        [True, GONE], [GONE], [ValueError("something else")], [ValueError("something else")], [True]
    )
    cam.go.set()
    c = capture(cam)
    with caplog.at_level(logging.INFO):
        c.start()
        try:
            assert until(lambda: c.reconnects == 1)
        finally:
            c.stop()
    assert [str(r.exc_info[1]) for r in caplog.records if r.exc_info] == ["USB device gone", "something else"]
    assert len(_warnings(caplog, "webcam 0 was lost")) == 1


def test_a_webcam_that_is_not_opened_again_is_reported_lost_without_that_promise(caplog):
    cam = ScriptedWebcam([True, False])
    c = _Capture("webcam", 0, False, time.monotonic, 2, 0.001)  # no reconnecting
    c._make_capture = cam.make
    with caplog.at_level(logging.INFO):
        c.run()
    assert c.failed and c.lost and cam.opens == 1
    assert len(_warnings(caplog, "webcam 0 was lost")) == 1 and _warnings(caplog, "Trying again") == []


def test_the_help_table_quotes_what_terminal_says():
    repo = Path(__file__).resolve().parents[3]
    table = (repo / "docs" / "team" / "JOSEPH.md").read_text(encoding="utf-8")
    code = (repo / "backend" / "app" / "vision" / "pipeline.py").read_text(encoding="utf-8")
    for said in ("webcam 0 was lost", "webcam 0 did not open", "Trying again every 2 s.", "webcam 0 is back"):
        assert said in table and said.replace("webcam 0", "webcam %s").replace("2 s.", "%g s.") in code, said
    assert FROZEN_TEXT in table and SLOW_TEXT.format(5).split(". ")[0] in table
    assert PipelineSettings().webcam_reconnect_s == 2.0


def test_a_picture_that_is_too_big_is_not_retried():
    cam = ScriptedWebcam([True], [True])
    cam.go.set()
    c = capture(cam, max_width=32)
    c.run()  # returns, so it gave up
    assert c.failed and cam.opens == 1


def test_stop_ends_the_waiting_quickly():
    cam = ScriptedWebcam([False])
    c = _Capture("webcam", 0, False, time.monotonic, 0, 0.001, reconnect_s=60)
    c._make_capture = cam.make
    c.start()
    assert until(lambda: c.failed)
    t0 = time.monotonic()
    c.stop()
    assert not c.is_alive() and time.monotonic() - t0 < 1


def test_checks_must_be_started_again_after_a_gap(ride_config, monkeypatch, fake_detector):
    cam = ScriptedWebcam([True] * 200 + [GONE], [True])
    monkeypatch.setattr(_Capture, "_make_capture", cam.make)
    settings = PipelineSettings(max_process_fps=200.0, webcam_read_retries=0, webcam_reconnect_s=0.01)
    src = VideoSource(
        ride_config,
        "platform_cam_1",
        "webcam:0",
        detector=fake_detector(),
        settings=settings,
        enable_pose=False,
    )
    got = []

    def poll(status):
        f = src.next_frame(time.time())
        if f is not None:
            got.append(f.observation)
        return bool(got) and got[-1].health.status == status

    try:
        assert until(lambda: src.next_frame(time.time()) is not None)
        src.apply_control({"type": "begin_checks"}, time.time())
        assert src.loading_complete
        assert until(lambda: poll(CameraStatus.FAILED)) and got[-1].seats == []
        cam.go.set()
        assert until(lambda: src._seen_reconnects == 1 or poll(None))
        assert not src.loading_complete
        assert until(lambda: poll(got[0].health.status)) and not got[-1].loading_complete
    finally:
        src.close()


@pytest.mark.parametrize(("first", "tries"), [(True, 3), (False, 31)], ids=["was working", "still waking up"])
def test_slow_failing_reads_give_up_by_the_clock_only_after_a_first_picture(first, tries):
    """On a Mac each failed read takes a second: 31 of them would hide a lost webcam for half a minute."""
    now, reads = [0.0], []

    class SlowCap(_Session):
        def read(self):
            reads.append(1)
            if first and len(reads) == 1:
                return True, np.zeros((48, 64, 3), np.uint8)
            now[0] += 1.0
            return False, None

    c = _Capture("webcam", 0, False, lambda: now[0], 30, 0.0)
    c._loop(SlowCap(None, None))
    assert c.failed and len(reads) - int(first) == tries


# ---------------------------------------------------------------- the very first open fails


def test_a_webcam_whose_first_open_fails_is_tried_again():
    """The launcher has the webcam open a moment before the app, and a Mac can refuse the app's open once.
    Before, the app then gave up for good while the screen said "Waiting for the camera"."""
    cam = ScriptedWebcam(None, [True])  # cannot be opened; later it can
    c = capture(cam)
    c.start()
    try:
        assert until(lambda: c.failed and c.lost)
        assert c.opened is False and "could not open webcam" in c.error and c.seq == 0
        time.sleep(0.05)
        assert c.is_alive() and c.failed  # still trying, and still reported as failed
        cam.go.set()
        assert until(lambda: c.seq > 0)
        assert c.opened is True and not c.failed and not c.lost and c.error is None
        assert c.reconnects == 0  # nothing had been shown yet, so this is a start and not a comeback
    finally:
        c.stop()
    assert not c.is_alive()


def test_a_webcam_that_was_working_still_counts_as_a_comeback_after_a_failed_first_open():
    cam = ScriptedWebcam(None, [True, True, GONE], [True])
    cam.go.set()
    c = capture(cam)
    c.start()
    try:
        assert until(lambda: c.reconnects == 1 and not c.failed)
    finally:
        c.stop()


@pytest.mark.parametrize("kind", ["no reconnecting", "too big"])
def test_a_first_open_that_cannot_work_is_not_tried_again(kind):
    cam = ScriptedWebcam(None, [True]) if kind == "no reconnecting" else ScriptedWebcam([True], [True])
    cam.go.set()
    c = _Capture(
        "webcam", 0, False, time.monotonic, 2, 0.001, reconnect_s=None if kind == "no reconnecting" else 0.01
    )
    c._make_capture = cam.make
    if kind == "too big":
        cam.shape, c.max_width = (48, 64, 3), 32

        class Header(_Session):
            def get(self, prop):
                return {3: 64.0, 4: 48.0}.get(prop, 0.0)  # the camera says 64x48 before any picture

        c._make_capture = lambda *a: Header(cam, [True])
    assert _gives_up(c)
    assert c.opened is False and not c.lost and c.seq == 0
    assert ("refused" in c.error) is (kind == "too big")


def _gives_up(c) -> bool:
    """True when the capture ends by itself. (Run in its own thread: if it kept trying, run() would never return.)"""
    c.start()
    c.join(timeout=1.0)
    ended = not c.is_alive()
    c.stop()
    return ended


def test_a_missing_clip_is_not_tried_again(tmp_path):
    c = _Capture("file", tmp_path / "nothing.mp4", True, time.monotonic, 2, 0.001, reconnect_s=0.01)
    assert _gives_up(c)
    assert c.opened is False and not c.lost and not c.failed and "not found" in c.error


def test_the_app_starts_normally_after_a_failed_first_open(ride_config, monkeypatch, fake_detector):
    """FAILED while it cannot open; then pictures, with no "the webcam came back" and nothing started again."""
    cam = ScriptedWebcam(None, [True])
    monkeypatch.setattr(_Capture, "_make_capture", cam.make)
    settings = PipelineSettings(max_process_fps=200.0, webcam_read_retries=0, webcam_reconnect_s=0.01)
    src = VideoSource(ride_config, "platform_cam_1", "webcam:0", detector=fake_detector(), settings=settings, enable_pose=False)  # fmt: skip
    got = []

    def poll():
        f = src.next_frame(time.time())
        if f is not None:
            got.append(f)
        return f

    try:
        assert until(lambda: poll() is not None and got[-1].observation.health.status == CameraStatus.FAILED)
        assert "could not open webcam" in got[-1].observation.health.error and got[-1].observation.seats == []
        cam.go.set()
        assert until(lambda: poll() is not None and got[-1].observation.health.status != CameraStatus.FAILED)
        assert src._seen_reconnects == 0 and src._webcam_back is False
        assert "webcam came back" not in src.latest_overlay.notes
        assert "recorded clip" not in src.latest_overlay.notes  # that note is for files only
    finally:
        src.close()


# ---------------------------------------------------------------- one and the same picture, again and again


class Pictures:
    """A webcam whose pictures the test chooses: ``next`` gives the picture for each read."""

    def __init__(self, next_picture):
        self.next = next_picture

    def make(self, *_args):
        return self

    def isOpened(self):  # noqa: N802
        return True

    def get(self, _prop):
        return 0.0

    def read(self):
        time.sleep(0.002)
        return True, self.next()

    def release(self):
        pass


def test_a_webcam_that_repeats_one_picture_stops_counting_as_live():
    """A paused phone camera or a virtual camera sends one still picture, each time as a "new" frame. Before,
    the readings stayed on the screen as if live."""
    state = {"frozen": False, "n": 0}

    def picture():
        state["n"] += not state["frozen"]
        return _noise(state["n"])

    c = _Capture("webcam", 0, False, time.monotonic, 2, 0.001, reconnect_s=0.01, frozen_after_s=0.05)
    c._make_capture = Pictures(picture).make
    c.start()
    try:
        assert until(lambda: c.seq > 5) and not c.frozen
        state["frozen"] = True
        assert until(lambda: c.frozen)
        seen = c.seq
        time.sleep(0.08)
        assert c.seq == seen and c.error == "the webcam keeps sending the same picture"
        assert not c.failed and not c.lost and c.is_alive()  # the camera is there: nothing to open again
        state["frozen"] = False
        assert until(lambda: c.seq > seen)
        assert not c.frozen and c.error is None and c.reconnects == 0
    finally:
        c.stop()


def _watch(change_every_s, seconds=10.0, reads_per_s=30):
    """Reads a webcam that shows a new picture only every ``change_every_s`` and repeats it in between. The time
    is made up, so this is exact and takes no time. Returns the reader and how many pictures really were new."""
    now, reads = [0.0], int(seconds * reads_per_s)

    class Slow(Pictures):
        left = reads

        def read(self):
            self.left -= 1
            now[0] += 1 / reads_per_s
            return (True, _noise(int(now[0] / change_every_s))) if self.left >= 0 else (False, None)

    c = _Capture("webcam", 0, False, lambda: now[0], 0, 0.0, frozen_after_s=1.0, min_fps=5)
    c._loop(Slow(None))
    return c, int(now[0] / change_every_s) + 1


@pytest.mark.parametrize("change_every_s", [0.9, 0.5, 0.2, 1 / 15])
def test_a_repeated_picture_is_not_a_new_one(change_every_s):
    """Before, repeats counted as new pictures until they had lasted a second. So a feed that moved every 0.9 s
    looked live at 30 pictures a second, while a reading could be 0.9 s old."""
    c, really_new = _watch(change_every_s)
    assert abs(c.seq - really_new) <= 1
    assert c.capture_fps() == pytest.approx(1 / change_every_s, rel=0.12)
    assert not c.frozen


def test_a_picture_that_changes_every_two_seconds_is_called_frozen_in_between(caplog):
    c, really_new = _watch(2.0, seconds=130)
    assert abs(c.seq - really_new) <= 1 and c.frozen
    # it froze 65 times in these 130 seconds: that fills Terminal, so it is said once a minute
    assert len(_warnings(caplog, "the webcam keeps sending the same picture")) == 3
    assert _warnings(caplog, "it repeats its pictures") == []


@pytest.mark.parametrize(("change_every_s", "said"), [(0.9, 1), (0.4, 1), (0.21, 1), (1 / 6, 0), (1 / 15, 0)])
def test_terminal_says_when_a_camera_repeats_so_much_that_it_is_too_slow(change_every_s, said, caplog):
    """The screen only says "Camera fault" then, and the camera claims 30 pictures a second."""
    _watch(change_every_s, seconds=50)
    lines = _warnings(caplog, "it repeats its pictures")
    assert len(lines) == said and all("fewer than 5 a second are new" in line for line in lines), lines


def test_one_pause_is_not_called_a_slow_camera(caplog):
    """After a pause the newest pictures are far apart once. That is not the camera's speed."""
    now, n = [0.0], [0]

    class Paused(Pictures):
        def read(self):
            n[0] += 1
            now[0] += 1 / 30
            live = n[0] if n[0] < 60 or n[0] > 360 else 60  # ten seconds of one picture in the middle
            return (True, _noise(live // 2)) if n[0] < 500 else (False, None)  # every picture comes twice

    c = _Capture("webcam", 0, False, lambda: now[0], 0, 0.0, frozen_after_s=1.0, min_fps=5)
    c._loop(Paused(None))
    assert len(_warnings(caplog, "keeps sending the same picture")) == 1
    assert _warnings(caplog, "it repeats its pictures") == []


def test_the_demo_uses_the_ride_s_own_limit_for_a_slow_camera(ride_config, monkeypatch, fake_detector):
    monkeypatch.setattr(_Capture, "_make_capture", Pictures(lambda: _noise(1)).make)
    src = VideoSource(ride_config, "platform_cam_1", "webcam:0", detector=fake_detector(), enable_pose=False)
    try:
        assert src._capture.min_fps == ride_config.system_health.min_fps == 5
    finally:
        src.close()


def test_one_changed_pixel_makes_a_picture_new():
    """The quick look compares every 8th pixel only. A still scene may match there and still be live."""
    a = _noise(1)
    b = a.copy()
    b[1, 1, 0] ^= 1
    assert np.array_equal(a[::8, ::8], b[::8, ::8]) and not np.array_equal(a, b)
    n = [0]

    def one_or_the_other():
        n[0] += 1
        return (a, b)[n[0] % 2]

    c = _Capture("webcam", 0, False, time.monotonic, 2, 0.001, reconnect_s=0.01, frozen_after_s=0.03)
    c._make_capture = Pictures(one_or_the_other).make
    c.start()
    try:
        assert until(lambda: c.seq > 40)  # well past 0.03 s
        assert not c.frozen and c.error is None
    finally:
        c.stop()


def test_a_feed_that_moves_only_now_and_then_reads_stale_in_between(ride_config, monkeypatch, fake_detector):
    began = time.monotonic()
    pictures = Pictures(lambda: _noise(int((time.monotonic() - began) / 0.4), (240, 320, 3)))
    monkeypatch.setattr(_Capture, "_make_capture", pictures.make)
    settings = PipelineSettings(max_process_fps=200.0)
    src = VideoSource(ride_config, "platform_cam_1", "webcam:0", detector=fake_detector(), settings=settings, enable_pose=False)  # fmt: skip
    src.stale_timeout_s = 0.1  # the real limit is 0.5 s; everything here is five times as fast
    got = []
    try:
        end = time.monotonic() + 1.5
        while time.monotonic() < end:
            f = src.next_frame(time.time())
            if f is not None:
                got.append(f.observation)
            time.sleep(0.002)
    finally:
        src.close()
    live = [o for o in got if o.health.status != CameraStatus.STALE]
    stale = [o for o in got if o.health.status == CameraStatus.STALE]
    assert 2 <= len(live) <= 5  # one per new picture, not one per repeat
    assert len(stale) >= 2 and all(o.seats == [] for o in stale)  # no seat is read from an old picture


def test_doubled_pictures_and_flat_pictures_stay_live():
    """In low light some webcams send every picture twice: that is not frozen. A covered lens or a closed
    shutter gives one flat picture again and again: the checks further on already say "Can't see" for it."""
    n = [0]

    def doubled():
        n[0] += 1
        return _noise(n[0] // 2)

    for picture in (
        doubled,
        lambda: np.zeros((48, 64, 3), np.uint8),
        lambda: np.full((48, 64, 3), 200, np.uint8),
    ):
        c = _Capture("webcam", 0, False, time.monotonic, 2, 0.001, reconnect_s=0.01, frozen_after_s=0.03)
        c._make_capture = Pictures(picture).make
        c.start()
        try:
            assert until(lambda c=c: c.seq > 40)  # well past 0.03 s of repeats
            assert not c.frozen and c.error is None
        finally:
            c.stop()


def test_repeats_are_only_looked_for_when_asked_and_never_in_clips():
    same = _noise(1)
    c = _Capture("webcam", 0, False, time.monotonic, 2, 0.001, reconnect_s=0.01)  # as the other tests make it
    c._make_capture = Pictures(lambda: same).make
    c.start()
    try:
        assert until(lambda: c.seq > 40) and not c.frozen
    finally:
        c.stop()

    class Clip(Pictures):
        left = 30

        def read(self):
            self.left -= 1
            return (True, same) if self.left >= 0 else (False, None)

        def set(self, *_a):
            return False

    clip = _Capture("file", "x.mp4", False, time.monotonic, 2, 0.001, frozen_after_s=0.0)
    clip._loop(Clip(None))
    assert clip.seq == 30 and clip.ended and not clip.frozen


def test_a_frozen_webcam_reads_stale_and_then_simply_goes_on(ride_config, monkeypatch, fake_detector):
    state = {"frozen": False, "n": 0}

    def picture():
        state["n"] += not state["frozen"]
        return _noise(state["n"], (240, 320, 3))

    monkeypatch.setattr(_Capture, "_make_capture", Pictures(picture).make)
    settings = PipelineSettings(max_process_fps=200.0, webcam_reconnect_s=0.01, webcam_frozen_after_s=0.05)
    src = VideoSource(ride_config, "platform_cam_1", "webcam:0", detector=fake_detector(), settings=settings, enable_pose=False)  # fmt: skip
    got = []

    def poll(status):
        f = src.next_frame(time.time())
        if f is not None:
            got.append(f.observation)
        return bool(got) and got[-1].health.status == status

    try:
        assert until(lambda: src.next_frame(time.time()) is not None)
        src.apply_control({"type": "begin_checks"}, time.time())
        state["frozen"] = True
        assert until(lambda: poll(CameraStatus.STALE))
        assert got[-1].health.error == "the webcam keeps sending the same picture" and got[-1].seats == []
        state["frozen"] = False
        assert until(lambda: not poll(CameraStatus.STALE) and got[-1].seats)  # live again, with seat readings
        assert not src._capture.frozen and src._capture.error is None  # no stale reason is left behind
        assert src._seen_reconnects == 0 and src.loading_complete  # the same camera: nothing is started again
    finally:
        src.close()


def test_the_app_looks_for_frozen_pictures_by_default():
    assert PipelineSettings().webcam_frozen_after_s == 1.0
