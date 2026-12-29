"""Camera mode: whatever interrupts loading (Reset, a lost webcam) also cancels "Begin checks"."""

from __future__ import annotations

import time

import numpy as np
import pytest

from app.domain.models import (
    CameraStatus,
    OperatorAction,
    OperatorActionType,
    RunMode,
    StationState,
)
from app.runtime.clock import RunClock
from app.runtime.factories import DefaultRunFactory, VideoSourcePolicy
from app.runtime.run_manager import RunManager, RunRequest
from app.vision.detectors import Detection
from app.vision.pipeline import PipelineSettings, VideoSource, _Capture


class Webcam:
    """Noise pictures while plugged in; nothing at all while it is not."""

    plugged = True

    def open(self, *_args):
        outer, rng = self, np.random.default_rng(0)

        class Cap:
            alive = outer.plugged

            def isOpened(self):  # noqa: N802
                return self.alive

            def get(self, _prop):
                return 0.0

            def read(self):
                time.sleep(0.01)
                self.alive = self.alive and outer.plugged
                return (True, rng.integers(0, 255, (90, 160, 3), np.uint8)) if self.alive else (False, None)

            def release(self):
                pass

        return Cap()


@pytest.fixture
def webcam(monkeypatch):
    cam = Webcam()
    monkeypatch.setattr(_Capture, "_make_capture", cam.open)
    return cam


class Detector:
    """Sees exactly what the test puts in front of the camera, so no model file is needed."""

    name, version, available, error = "fake", "test", True, None

    def __init__(self):
        self.sees = []

    def detect(self, _frame):
        return list(self.sees)


@pytest.fixture
def detector():
    return Detector()


@pytest.fixture
def station(loaded_config, db, webcam, detector):
    class Factory(DefaultRunFactory):
        def create_source(self, config, mode, camera_id, *_args):
            settings = PipelineSettings(
                webcam_read_retries=1, webcam_retry_wait_s=0.001, webcam_reconnect_s=0.02
            )
            return VideoSource(
                config, camera_id, "webcam:0", settings=settings, detector=detector, enable_pose=False
            )

    m = RunManager(loaded_config, db, factory=Factory(), clock_factory=lambda s: RunClock(speed=s), loop_enabled=False,
                   video_policy=VideoSourcePolicy(allow_webcam=True))  # fmt: skip
    m.start_run(RunRequest(mode=RunMode.VIDEO, video_source="webcam:0"))
    yield m
    m.stop_run("test done")


def pump(m, check, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        m.tick()
        if check():
            return True
        time.sleep(0.02)
    return False


def begin_checks(m):
    assert pump(m, lambda: m.run.last_frame is not None and m.run.sm.state == StationState.LOADING)
    assert m.operator_action(
        OperatorAction(action_type=OperatorActionType.BEGIN_CHECKS, timestamp=0)
    ).accepted
    assert pump(m, lambda: m.run.last_frame.observation.loading_complete)
    assert pump(m, lambda: m.run.sm.state not in (StationState.LOADING, StationState.FAULT))


def stays_loading(m, seconds=0.6):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        m.tick()
        if m.run.sm.state != StationState.LOADING:
            return False
        time.sleep(0.02)
    return True


def test_reset_waits_for_begin_checks_again(station):
    begin_checks(station)
    station.control("reset")
    assert pump(station, lambda: station.run.last_frame is not None)
    assert stays_loading(station)
    begin_checks(station)  # and it can be started again


def test_a_lost_webcam_faults_then_waits_for_begin_checks_again(station, webcam):
    begin_checks(station)
    webcam.plugged = False
    assert pump(station, lambda: station.run.sm.state == StationState.FAULT)
    assert station.run.last_frame.observation.health.status in (CameraStatus.FAILED, CameraStatus.STALE)
    webcam.plugged = True
    assert pump(station, lambda: station.run.sm.state != StationState.FAULT)
    assert stays_loading(station)
    begin_checks(station)


def blocking_phones(m):
    return [t for t in m.run.last_result.articles if t.blocks_dispatch and t.operator_resolution is None]


def test_a_dismissed_false_alarm_does_not_hide_another_phone_after_a_webcam_gap(station, webcam, detector):
    """The new phone must not inherit the old object's number, and with it the operator's "false detection"."""
    detector.sees = [Detection("cell phone", 67, 0.95, (20, 20, 50, 40))]
    begin_checks(station)
    assert pump(station, lambda: blocking_phones(station))
    first = blocking_phones(station)[0]
    dismissed = station.operator_action(
        OperatorAction(action_type=OperatorActionType.FALSE_DETECTION_CONFIRMED, timestamp=0, target_id=first.track_id,
                       reason="a shadow, checked by hand")
    )  # fmt: skip
    assert dismissed.accepted, dismissed.message
    webcam.plugged = False
    assert pump(station, lambda: station.run.sm.state == StationState.FAULT)
    detector.sees = [Detection("cell phone", 67, 0.95, (100, 50, 130, 70))]
    webcam.plugged = True
    begin_checks(station)
    assert pump(station, lambda: blocking_phones(station))


def notes(m):
    return m.run.source.latest_overlay.notes


def test_coming_back_is_said_on_the_bench_screen_until_checks_begin_again(station, webcam):
    """A Mac can come back on another camera with the same picture shape. Only a person can tell."""
    begin_checks(station)
    assert "webcam came back" not in notes(station)
    webcam.plugged = False
    assert pump(station, lambda: station.run.sm.state == StationState.FAULT)
    webcam.plugged = True
    assert pump(station, lambda: station.run.sm.state != StationState.FAULT)
    assert pump(station, lambda: "webcam came back" in notes(station))
    seen = station.run.source.latest_overlay.frame_id
    assert pump(station, lambda: station.run.source.latest_overlay.frame_id >= seen + 5)
    assert "webcam came back" in notes(station)  # it stays, picture after picture
    begin_checks(station)
    seen = station.run.source.latest_overlay.frame_id
    assert pump(station, lambda: station.run.source.latest_overlay.frame_id > seen)
    assert "webcam came back" not in notes(station)  # a person looked and went on


def test_coming_back_is_written_to_the_log(station, webcam):
    begin_checks(station)
    webcam.plugged = False
    assert pump(station, lambda: station.run.sm.state == StationState.FAULT)
    webcam.plugged = True
    assert pump(station, lambda: station.run.sm.state != StationState.FAULT)
    assert any("Webcam is back" in e.summary for e in station.run.audit.events)
