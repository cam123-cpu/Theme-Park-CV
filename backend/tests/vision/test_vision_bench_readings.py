"""Bench screen readings: raw scores reach the browser message, and can never change the station decision."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _overlay_fakes import PHONE_IN_A_HAND, RIDER_A, RIDER_B, FakePose, textured_frame

from app.domain.models import BeltState, RestraintState
from app.vision.overlay import seat_readings, vision_message
from app.vision.pipeline import PipelineSettings, VideoSource, _bar_note

OPEN = {"OPEN": 0.97, "PARTIAL": 0.01, "CLOSED": 0.01, "LOCKED": 0.0, "UNKNOWN": 0.01}
LOCKED = {"OPEN": 0.0, "PARTIAL": 0.0, "CLOSED": 0.01, "LOCKED": 0.99, "UNKNOWN": 0.0}


def _factories():
    path = Path(__file__).resolve().parents[1] / "domain" / "factories.py"
    spec = importlib.util.spec_from_file_location("bench_domain_factories", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_bad_scores_and_misaligned_seats_are_not_shown():
    r = seat_readings({"restraint_probs": {"OPEN": float("nan"), "CLOSED": 1.7}, "restraint_gate": "not passed"})
    assert r.restraint_probs is None and r.restraint_gate == "not passed"
    assert r.belt_probs is None and r.belt_gate is None  # no belt model
    assert seat_readings({"restraint_probs": OPEN, "calibration": "calibration mismatch"}).restraint_probs is None


def test_a_model_file_that_did_not_load_is_not_shown_as_no_model():
    """Without this the screen says "No model yet" while the file sits in the models folder."""
    broken = seat_readings({"restraint_model": "placeholder-unknown", "restraint_model_error": "restraint_classifier.onnx unavailable: bad file"})
    assert (broken.restraint_not_loaded, broken.belt_not_loaded) == (True, False)  # there is no belt file at all
    # The gate keeps the contract's words ("passed" / "not passed" / absent): Cam's tests rely on that.
    assert (broken.restraint_gate, broken.belt_gate) == (None, None)
    belt = seat_readings({"belt_model": "none", "belt_model_error": "belt_classifier.onnx unavailable: x"})
    assert (belt.belt_not_loaded, belt.belt_gate, belt.restraint_not_loaded) == (True, None, False)
    assert seat_readings({"restraint_model_error": ""}).restraint_not_loaded is False  # an empty text is no error
    assert seat_readings({"restraint_model_error": 7}).restraint_not_loaded is False
    # a real gate word wins, and an empty or odd error is no error
    assert seat_readings({"restraint_gate": "not passed", "restraint_model_error": "x"}).restraint_gate == "not passed"
    assert seat_readings({"restraint_model_error": ""}).restraint_gate is None
    assert seat_readings({"restraint_model_error": 7}).restraint_gate is None


@pytest.mark.parametrize(
    ("file", "model", "says"),
    [
        (False, None, {"phone_gate": None, "phone_not_loaded": False}),
        (True, None, {"phone_gate": None, "phone_not_loaded": True}),  # a damaged file, or another task's model
        (True, SimpleNamespace(gate=SimpleNamespace(passed=False)), {"phone_gate": "not passed", "phone_not_loaded": False}),
        (True, SimpleNamespace(gate=SimpleNamespace(passed=True)), {"phone_gate": "passed", "phone_not_loaded": False}),
        (True, SimpleNamespace(gate=SimpleNamespace(passed="yes")), {"phone_gate": "not passed", "phone_not_loaded": False}),
    ],
)
def test_the_screen_is_told_which_phone_model_is_looking(monkeypatch, tmp_path, ride_config, fake_detector, file, model, says):
    """A phone model that did not load gave a plain "No phone detected", with nothing but a log line about it."""
    monkeypatch.setattr("app.vision.phone_classifier.models_dir", lambda: tmp_path)
    monkeypatch.setattr("app.vision.phone_classifier.get_phone_classifier", lambda *_: model)
    if file:
        (tmp_path / "phone_classifier.onnx").write_bytes(b"not a model")
    src = _source(ride_config, fake_detector())
    try:
        src._process(textured_frame(seed=0), 0.0, 0.0, time.monotonic())
        seats = vision_message(src.latest_overlay)["data"]["seats"]
    finally:
        src.close()
    assert seats and all({k: s["readings"][k] for k in says} == says for s in seats)


def test_the_live_notes_do_not_say_that_a_loaded_lap_bar_model_is_missing(ride_config, fake_detector):
    """"no trained restraint model" was written there whatever was loaded, which sends the reader after a missing file."""
    src = _source(ride_config, fake_detector())  # with a lap-bar model
    try:
        src._process(textured_frame(seed=0), 0.0, 0.0, time.monotonic())
        assert src.latest_overlay.notes[0] == "restraint: fake (not validated: it can only make a seat stricter)"
    finally:
        src.close()
    assert _bar_note({"restraint_gate": "passed"}) == "it passed its gate"
    assert _bar_note({"restraint_model_error": "bad file"}) == "the model file did not load: UNKNOWN"
    assert _bar_note({}) == "no trained restraint model: UNKNOWN"


def test_what_the_app_decided_travels_with_the_scores_and_not_for_a_seat_it_cannot_see():
    detail = {"restraint_probs": OPEN, "restraint_gate": "not passed"}
    seen = seat_readings(detail, None, "OPEN", "NOT_VISIBLE")
    assert (seen.restraint_state, seen.belt_state) == ("OPEN", "NOT_VISIBLE")
    assert (seat_readings(detail).restraint_state, seat_readings(detail).belt_state) == (None, None)
    hidden = seat_readings(detail, "seat blocked from view", "OPEN", "UNBUCKLED")
    assert (hidden.restraint_probs, hidden.restraint_state, hidden.belt_state) == (None, None, None)
    assert seat_readings({**detail, "calibration": "mismatch"}, None, "OPEN", "UNBUCKLED").restraint_state is None


def test_scores_travel_from_the_models_to_the_browser_message(ride_config, test_video, fake_detector):
    class FakeBelt:
        name, trained = "fake", True

        def classify(self, crop):
            return BeltState.NOT_VISIBLE, 0.0

        def detail(self):
            return {"belt_model": "fake", "belt_gate": "not passed", "belt_probs": {"UNBUCKLED": 0.9, "BUCKLED": 0.1}}

    src = VideoSource(ride_config, "platform_cam_1", str(test_video), detector=fake_detector(), belt=FakeBelt(), enable_pose=False)
    try:
        t0 = time.monotonic()
        while src.latest_overlay is None and time.monotonic() - t0 < 6:
            src.next_frame(time.time())
            time.sleep(0.005)
        seats = vision_message(src.latest_overlay)["data"]["seats"]
    finally:
        src.close()
    assert seats and all(s["readings"]["belt_probs"] == {"UNBUCKLED": 0.9, "BUCKLED": 0.1} for s in seats)
    assert all(s["readings"]["belt_gate"] == "not passed" for s in seats)
    # what the app decided: the fake belt says NOT_VISIBLE, and there is no lap-bar model
    assert all((s["readings"]["belt_state"], s["readings"]["restraint_state"]) == ("NOT_VISIBLE", "UNKNOWN") for s in seats)


@pytest.mark.parametrize("probs", [OPEN, LOCKED])
@pytest.mark.parametrize("unsafe", [False, True])
def test_raw_scores_cannot_change_the_station_decision(ride_config, probs, unsafe):
    f = _factories()
    belt = {"UNBUCKLED": 0.99, "BUCKLED": 0.01} if probs is OPEN else {"UNBUCKLED": 0.0, "BUCKLED": 1.0}
    raw = {"restraint_probs": probs, "restraint_gate": "passed", "belt_probs": belt, "belt_gate": "passed"}
    sid = ride_config.seat_ids()[0]
    base = {"restraint": "OPEN"} if unsafe else {}

    def decide(detail):
        ev = f.StationEvaluator(ride_config, f.CAM, f.RunMode.SIMULATOR, article_engine=f.FakeArticleEngine(ride_config))
        out = []
        for i in range(1, 31):
            r = ev.evaluate(f.make_obs(ride_config, i, seats={sid: {**base, "detail": detail}}), i * f.DT)
            out.append((r.decision, [(c.check_id, c.status) for c in r.checks], [s.status for s in r.seats]))
        return out

    assert decide(raw) == decide({})


class Watching:
    """A lap-bar model that is always sure the bar is locked, even when it is shown a black picture."""

    name, trained = "fake", True

    def classify(self, crop):
        return RestraintState.UNKNOWN, 0.0

    def detail(self):
        return {"restraint_model": "fake", "restraint_gate": "not passed", "restraint_probs": dict(LOCKED)}


def _source(ride_config, detector):
    s = PipelineSettings(max_process_fps=200.0, hand_crops_max=0, tiled_inference="off", load_shedding=False)
    return VideoSource(ride_config, "platform_cam_1", "sample:..", detector=detector, restraint=Watching(),
                       pose=FakePose(), settings=s)  # fmt: skip


@pytest.mark.parametrize(("level", "reason"), [(0, "too dark"), (255, "too dark or too bright"), (120, "looks covered, or the wall behind is too plain")])
def test_a_covered_camera_shows_no_scores(ride_config, fake_detector, level, reason):
    src = _source(ride_config, fake_detector())
    try:
        src._process(textured_frame(seed=0), 0.0, 0.0, time.monotonic())
        assert src.latest_overlay.seats[0].readings.restraint_probs == LOCKED
        src._process(np.full((360, 640, 3), level, np.uint8), 0.1, 0.1, time.monotonic())
        seats = src.latest_overlay.seats
    finally:
        src.close()
    assert seats and all(s.readings.restraint_probs is None and reason in s.readings.blocked for s in seats)


def test_a_phone_lands_on_the_right_seat_and_clears_when_it_is_gone(ride_config):
    frames = [[RIDER_A, RIDER_B, PHONE_IN_A_HAND]] * 6 + [[RIDER_A, RIDER_B]] * 4

    class Script:
        name, version, available, error = "script", "1", True, None

        def __init__(self):
            self.n = 0

        def detect(self, frame):
            self.n += 1
            return list(frames[min(self.n, len(frames)) - 1])

    src = _source(ride_config, Script())
    shown = []
    try:
        for i in range(len(frames)):
            src._process(textured_frame(seed=0), i / 10, i / 10, time.monotonic())
            shown.append({t.seat_id for t in src.latest_overlay.tracks
                          if t.article_class == "PHONE" and not {"lost", "new"} & set(t.flags)})  # fmt: skip
    finally:
        src.close()
    assert shown[5] == {"C1-R1-S1"}  # rider A's seat, not rider B's
    assert shown[-1] == set()


def test_the_feed_says_when_the_pictures_come_from_a_file(ride_config, test_video, fake_detector):
    """The bench screen must never pass a clip off as the live camera (test_vision_webcam_reconnect.py: a webcam does
    not get this note)."""
    src = VideoSource(ride_config, "platform_cam_1", str(test_video), detector=fake_detector(), enable_pose=False)
    try:
        t0 = time.monotonic()
        while src.latest_overlay is None and time.monotonic() - t0 < 6:
            src.next_frame(time.time())
            time.sleep(0.005)
        assert vision_message(src.latest_overlay)["data"]["notes"].count("recorded clip") == 1
    finally:
        src.close()
