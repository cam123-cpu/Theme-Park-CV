"""Adversarial: stale / frozen / future frames, camera and model failure, dead feeds."""

from __future__ import annotations

import pytest

from app.domain.models import (
    CameraStatus,
    CheckStatus,
    DispatchDecision,
    OperatorAction,
    OperatorActionType,
    StationState,
)
from tests.adversarial.adv_helpers import Station, assert_ready_invariant, check

FRESH = "camera.sim_overhead.freshness"


def test_frozen_timestamps_fault_after_timeout_and_revoke_ready(ride_config):
    st = Station(ride_config)
    st.to_ready()
    t0 = st.now
    timeout = ride_config.system_health.stale_frame_timeout_ms / 1000.0
    states = []
    # Source keeps returning None: the RunManager re-evaluates the last observation with a later now.
    for k in range(1, 12):
        r = st.reevaluate(t0 + 0.1 * k)
        states.append(st.sm.state)
        assert_ready_invariant(r, st.sm)
        if 0.1 * k > timeout + 1e-9:
            assert r.decision == DispatchDecision.FAULT
            assert check(r, FRESH).status == CheckStatus.FAULT
            assert st.sm.state == StationState.FAULT
            assert not st.sm.operator_confirmed
    assert StationState.FAULT in states


def test_frozen_frame_resent_with_fresh_ids_but_old_capture_time_faults(ride_config):
    st = Station(ride_config)
    st.to_ready()
    frozen_ts = st.now
    for _ in range(8):
        r = st.feed(st.obs(health={"frame_timestamp": frozen_ts}), now=st.now + 0.1)
    assert r.decision == DispatchDecision.FAULT
    assert st.sm.state == StationState.FAULT


def test_reevaluating_same_frame_never_advances_stability(ride_config):
    st = Station(ride_config)
    st.run(3)  # 3/5 stable frames
    last = st.now
    for k in range(1, 4):  # within the stale timeout, re-evaluate the same frame
        r = st.reevaluate(last + 0.1 * k)
        assert r.decision != DispatchDecision.CLEAR
    seat = check(r, "seat.C1-R1-S1.restraint")
    assert seat.stability.verifying and seat.stability.consecutive_pass == 3


def test_none_frames_then_late_reevaluation_faults_even_from_clear(ride_config):
    st = Station(ride_config)
    st.to_ready()
    r = st.reevaluate(st.now + 5.0)
    assert r.decision == DispatchDecision.FAULT
    assert not st.dispatch().accepted


@pytest.mark.parametrize("ahead_s", [0.6, 3.0, 3600.0])
def test_future_timestamp_is_a_clock_fault(ride_config, ahead_s):
    st = Station(ride_config)
    st.run(6)
    o = st.obs()
    o = o.model_copy(update={"health": o.health.model_copy(update={"frame_timestamp": o.timestamp + ahead_s})})
    r = st.feed(o, now=o.timestamp)
    assert check(r, FRESH).status == CheckStatus.FAULT
    assert r.decision == DispatchDecision.FAULT


@pytest.mark.parametrize("status", [CameraStatus.FAILED, CameraStatus.STALE])
def test_camera_failure_mid_ready_is_immediate_fault(ride_config, status):
    st = Station(ride_config)
    st.to_ready()
    r = st.step(health={"status": status, "error": "signal lost"})
    assert r.decision == DispatchDecision.FAULT
    assert st.sm.state == StationState.FAULT and not st.sm.operator_confirmed
    res = st.dispatch()
    assert not res.accepted


def test_model_unavailable_is_fault_and_cannot_be_overridden(ride_config):
    st = Station(ride_config)
    st.to_ready()
    r = st.step(health={"model_available": False, "error": "weights missing"})
    assert r.decision == DispatchDecision.FAULT
    assert check(r, "model.health").status == CheckStatus.FAULT
    res = st.action(OperatorActionType.OVERRIDE, target_id="model.health", reason="model is fine trust me")
    assert not res.accepted


def test_camera_id_mismatch_and_nan_fps_fault(ride_config):
    st = Station(ride_config)
    st.run(6)
    r = st.step(health={"camera_id": "some_other_cam"})
    assert check(r, FRESH).status == CheckStatus.FAULT
    r = st.step(health={"fps": float("nan")})
    assert check(r, FRESH).status == CheckStatus.FAULT
    r = st.step(health={"frame_timestamp": float("nan")})
    assert check(r, FRESH).status == CheckStatus.FAULT


def test_health_only_dead_feed_observation_with_no_seats(ride_config):
    """VideoSource dead-feed shape: status STALE, seats=[], old frame_timestamp."""
    st = Station(ride_config)
    st.to_ready()
    o = st.obs(health={"status": CameraStatus.STALE, "frame_timestamp": st.now - 2.0, "fps": 0.0})
    o = o.model_copy(update={"seats": [], "gates": [], "persons": []})
    r = st.feed(o)
    assert r.decision == DispatchDecision.FAULT
    for s in ride_config.seat_ids():
        assert check(r, f"seat.{s}.occupancy").status == CheckStatus.UNKNOWN


def test_fault_then_recovery_requires_fresh_confirmation(ride_config):
    st = Station(ride_config)
    st.to_ready()
    st.step(health={"status": CameraStatus.FAILED})
    assert st.sm.state == StationState.FAULT
    for _ in range(10):
        r = st.step()
        assert st.sm.state != StationState.READY  # never silently returns to READY
    assert r.decision == DispatchDecision.CLEAR and st.sm.state == StationState.CHECKING
    assert not st.dispatch().accepted
    assert st.confirm().accepted and st.sm.state == StationState.READY


def test_dispatch_refused_when_last_result_is_stale(ride_config):
    st = Station(ride_config)
    st.to_ready()
    late = st.now + 2.0
    res, _ = st.sm.on_operator_action(
        OperatorAction(action_type=OperatorActionType.DISPATCH, timestamp=late), st.result, late)
    assert not res.accepted and "stale" in res.message
    assert st.sm.state == StationState.READY  # refused, nothing consumed
