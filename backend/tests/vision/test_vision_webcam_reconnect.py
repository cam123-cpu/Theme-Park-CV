"""A webcam that drops out is opened again, and nothing from before the gap is carried over."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from app.domain.models import CameraStatus
from app.vision.pipeline import FROZEN_TEXT, SLOW_TEXT, PipelineSettings, VideoSource, _Capture, cannot_read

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
    assert FROZEN_TEXT in table and SLOW_TEXT.split(":")[0] == "its picture is too slow for this demo"
    assert table.count(SLOW_TEXT.split(":")[0]) == 2  # in the camera check before the demo, and in the help table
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


@pytest.mark.parametrize("settle_s", [60.0, 0.0])
def test_a_camera_that_finds_its_size_after_the_first_pictures_did_not_come_back(ride_config, monkeypatch, fake_detector, settle_s):
    """It was announced as "Webcam is back" right after the start. Later on, the same change is worth a warning."""
    monkeypatch.setattr("app.vision.pipeline.SETTLE_S", settle_s)
    cam = ScriptedWebcam([True])
    monkeypatch.setattr(_Capture, "_make_capture", cam.make)
    settings = PipelineSettings(max_process_fps=200.0, webcam_read_retries=0, webcam_reconnect_s=0.01)
    src = VideoSource(ride_config, "platform_cam_1", "webcam:0", detector=fake_detector(), settings=settings, enable_pose=False)  # fmt: skip
    events = []

    def poll():
        f = src.next_frame(time.time())
        events.extend(f.events if f else [])
        return f

    try:
        assert until(poll)
        cam.shape = (96, 128, 3)
        assert until(lambda: poll() and src._source_size == (128, 96))
        assert bool(events) is src._webcam_back is (settle_s == 0.0)
    finally:
        src.close()


def test_a_new_picture_size_starts_the_checks_again(ride_config, monkeypatch, fake_detector):
    """A virtual camera can switch to another camera without ever closing. The seats may be somewhere else then."""
    cam = ScriptedWebcam([True])
    monkeypatch.setattr(_Capture, "_make_capture", cam.make)
    settings = PipelineSettings(max_process_fps=200.0, webcam_read_retries=0, webcam_reconnect_s=0.01)
    src = VideoSource(ride_config, "platform_cam_1", "webcam:0", detector=fake_detector(), settings=settings, enable_pose=False)  # fmt: skip
    events = []

    def poll():
        f = src.next_frame(time.time())
        events.extend(f.events if f else [])
        return f

    try:
        assert until(poll)
        src.apply_control({"type": "begin_checks"}, 0.0)
        shown = cam.pictures
        assert until(lambda: poll() and cam.pictures > shown + 5) and src.loading_complete and not events
        cam.shape = (96, 128, 3)
        assert until(lambda: poll() and events)
        assert [e["type"] for e in events] == ["loading_restarted"] and not src.loading_complete
        src.apply_control({"type": "begin_checks"}, 0.0)
        shown = cam.pictures
        assert until(lambda: poll() and cam.pictures > shown + 5) and src.loading_complete and len(events) == 1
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


SLOW = "its picture is too slow for this demo"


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

    c = _Capture("webcam", 0, False, lambda: now[0], 0, 0.0, frozen_after_s=1.0, min_fps=5, stale_after_s=0.5)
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
    assert _warnings(caplog, SLOW) == []


@pytest.mark.parametrize(
    ("change_every_s", "says"),
    [(0.9, "1.1 new pictures a second, longest wait 0.9 s"), (0.4, "2.5 new"), (0.21, "4."), (0.2, "5 new"),
     (1 / 5.25, ""), (1 / 6, ""), (1 / 15, "")],
)  # fmt: skip
def test_terminal_says_when_a_camera_repeats_so_much_that_it_is_too_slow(change_every_s, says, caplog):
    """The screen only says "Camera fault" then, and the camera claims 30 pictures a second. Right on the limit of 5 a
    second the screen says it on and off, because the measured speed is a little above and below 5 in turn."""
    _watch(change_every_s, seconds=50)
    lines = _warnings(caplog, SLOW)
    assert len(lines) == bool(says) and all(says in line for line in lines), lines
    assert all("(needed: clearly more than 5 a second, no wait over 0.5 s). Give it more light" in line for line in lines)


def _play(times, caplog, pictures=None):
    """Reads a webcam whose pictures come at these made-up times, each one new unless ``pictures`` says which it is.
    Returns the lines about its speed, each with the time at which it was said."""
    now, n, said = [0.0], [-1], []

    class Timed(Pictures):
        def read(self):
            n[0] += 1
            if n[0] >= len(times):
                return False, None
            now[0] = times[n[0]]
            return True, _noise(pictures[n[0]] if pictures else n[0])

    c = _Capture("webcam", 0, False, lambda: now[0], 0, 0.0, frozen_after_s=1.0, min_fps=5, stale_after_s=0.5)
    say = c._say
    c._say = lambda what, at, text: (said.append(at) if what == "slow" and what not in c._said else None, say(what, at, text))
    c._loop(Timed(None))
    return [(round(at, 1), line) for at, line in zip(said, _warnings(caplog, SLOW), strict=True)]


def _bursts(stop_s, seconds=60):
    """Ten new pictures at 30 a second, then a stop, again and again."""
    out, t = [], 0.0
    while t < seconds:
        out += [t + i / 30 for i in range(10)]
        t = out[-1] + stop_s
    return out


@pytest.mark.parametrize(("stop_s", "said"), [(0.3, False), (0.6, True), (0.95, True), (1.5, True)])
def test_a_camera_that_stops_again_and_again_is_explained(stop_s, said, caplog):
    """Fast enough on average, but every stop of more than half a second is a "Camera fault" on the screen. Before,
    Terminal said nothing at all, for as long as it lasted."""
    lines = _play(_bursts(stop_s), caplog)
    assert len(lines) == said
    if said:
        at, line = lines[0]
        assert at < 10 and f"longest wait {stop_s:.2g} s" in line


def test_a_slow_start_is_not_called_a_slow_camera(caplog):
    """Many webcams need a second or two to wake up. Advice to buy another camera is wrong then."""
    waking = [0.0, 0.7, 1.4, 2.1, 2.8]
    live = [3.0 + i / 30 for i in range(20 * 30)]
    twice = [*range(5), *(5 + i // 2 for i in range(len(live)))]  # and afterwards it sends every picture twice
    assert _play(waking + live, caplog, twice) == []


@pytest.mark.parametrize(("stops", "said"), [((10, 14), 0), ((10, 14, 17), 1), ((10, 14, 25, 29, 40, 44), 0)])
def test_only_three_stops_within_ten_seconds_are_worth_a_line(stops, said, caplog):
    live = [i / 30 for i in range(50 * 30)]
    assert len(_play([t for t in live if not any(s < t < s + 0.8 for s in stops)], caplog)) == said


@pytest.mark.parametrize("speed", [30, 7.5])
@pytest.mark.parametrize(("stop_s", "every_s", "said"), [(1.9, 5.2, 1), (1.9, 6, 1), (1.5, 5.2, 1), (1.0, 5.2, 0), (1.9, 12, 0)])
def test_two_long_stops_within_ten_seconds_are_explained_too(speed, stop_s, every_s, said, caplog):
    """A camera that hangs for 1.9 s every 5 seconds: the screen said "Camera fault" most of the time, and Terminal
    said nothing. Stops of 1 s hardly show, and one stop in ten seconds is no reason to buy another camera."""
    live = [i / speed for i in range(int(40 * speed))]
    lines = _play([t for t in live if t % every_s < every_s - stop_s], caplog)
    assert len(lines) == said
    assert all(at < 15 and "too slow for this demo" in line for at, line in lines)


def test_one_long_stop_is_not_a_slow_camera(caplog):
    """A laptop that slept for ten minutes, or a camera that hung once for nine seconds."""
    live = [i / 30 for i in range(5 * 30)]
    assert _play([*live, *(t + 600 for t in live), *(t + 614 for t in live)], caplog) == []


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
    assert _warnings(caplog, SLOW) == []


def test_the_demo_uses_the_ride_s_own_limit_for_a_slow_camera(ride_config, monkeypatch, fake_detector):
    monkeypatch.setattr(_Capture, "_make_capture", Pictures(lambda: _noise(1)).make)
    src = VideoSource(ride_config, "platform_cam_1", "webcam:0", detector=fake_detector(), enable_pose=False)
    try:
        assert src._capture.min_fps == ride_config.system_health.min_fps == 5
        assert src._capture.stale_after_s == ride_config.system_health.stale_frame_timeout_ms / 1000 == 0.5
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


COVERED = "camera looks covered, or the wall behind is too plain"


def _blocks(low, high, size=32):
    """A picture of squares in two greys: hardly any contrast, and still something to see."""
    y, x = np.mgrid[:360, :640] // size
    return np.repeat(np.where((x + y) % 2, high, low).astype(np.uint8)[..., None], 3, axis=2)


STUCK = {  # one and the same picture, again and again: what the screen says about it
    "a closed shutter": (np.zeros((360, 640, 3), np.uint8), "Can't see"),
    "a covered lens": (np.full((360, 640, 3), 200, np.uint8), "Can't see"),
    "pointed at a lamp": (np.full((360, 640, 3), 255, np.uint8), "Can't see"),
    "a dark room": (_blocks(2, 20), "Can't see"),
    "fine noise": (100 + _noise(1, (360, 640, 3)) % 23, "Can't see"),
    "a busy scene": (_noise(1, (360, 640, 3)), "Camera fault"),
    "a grey scene": (_blocks(100, 122), "Camera fault"),
    "a dim grey scene": (_blocks(45, 66), "Camera fault"),
    "a grey scene in small parts": (_blocks(100, 122, 12), "Camera fault"),
}


@pytest.mark.parametrize("name", STUCK)
def test_a_webcam_stuck_on_any_picture_is_never_read_as_live(name, ride_config, monkeypatch, fake_detector):
    """Before, a stuck picture with little contrast counted as "flat", and "flat" was not the rule the checks use. So the
    screen went on saying "No person detected" from one old picture, at full speed and without any fault."""
    picture, says = STUCK[name]
    monkeypatch.setattr(_Capture, "_make_capture", Pictures(lambda: picture).make)
    settings = PipelineSettings(max_process_fps=200.0, webcam_frozen_after_s=0.02)
    src = VideoSource(ride_config, "platform_cam_1", "webcam:0", detector=fake_detector(), settings=settings, enable_pose=False)  # fmt: skip
    src.stale_timeout_s = 0.05
    last = {}

    def shown():
        f = src.next_frame(time.time())
        if f is None:
            return None
        last["health"] = f.observation.health
        if f.observation.health.status == CameraStatus.STALE:
            return "Camera fault"
        blocked = {s.readings.blocked for s in src.latest_overlay.seats}
        assert len(blocked) == 1 and blocked <= {None, "picture too dark or too bright", COVERED}, blocked
        return "a reading" if blocked == {None} else "Can't see"

    try:
        seen, end = [], time.monotonic() + 0.6
        while time.monotonic() < end:
            seen.append(shown())
            time.sleep(0.002)
        seen = [s for s in seen if s]
        assert seen[-1] == says, seen
        if says == "Camera fault":
            assert last["health"].error == FROZEN_TEXT and seen.count("a reading") == 1  # the very first picture
        else:
            assert set(seen) == {"Can't see"} and len(seen) > 5  # it still counts as a camera that works
        assert cannot_read(picture, settings, ride_config.system_health) == (says == "Can't see")
    finally:
        src.close()


def test_doubled_pictures_and_covered_pictures_stay_live(ride_config):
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
        c = _Capture("webcam", 0, False, time.monotonic, 2, 0.001, reconnect_s=0.01, frozen_after_s=0.03,
                     cannot_read=lambda f: cannot_read(f, PipelineSettings(), ride_config.system_health))  # fmt: skip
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
