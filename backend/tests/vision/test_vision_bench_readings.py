"""Bench screen readings: raw scores reach the browser message, and can never change the station decision."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import pytest

from app.domain.models import BeltState
from app.vision.overlay import seat_readings, vision_message
from app.vision.pipeline import VideoSource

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
