"""A webcam that drops out is opened again, and nothing from before the gap is carried over."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from app.domain.models import CameraStatus
from app.vision.pipeline import PipelineSettings, VideoSource, _Capture

GONE = OSError("USB device gone")


class ScriptedWebcam:
    """One list of reads per time it is opened; None = cannot be opened. The last frame repeats forever."""

    def __init__(self, *sessions, shape=(48, 64, 3)):
        self.sessions, self.shape = list(sessions), shape
        self.opens = self.released = 0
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
        return (
            (True, np.random.default_rng(0).integers(0, 255, self.cam.shape, np.uint8))
            if item
            else (False, None)
        )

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


def _noise(seed, shape=(48, 64, 3)):
    return np.random.default_rng(seed).integers(0, 255, shape, np.uint8)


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
