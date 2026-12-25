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
