"""Adversarial: override abuse, false-detection abuse, confirm/dispatch abuse, cycle reset."""

from __future__ import annotations

import pytest

from app.domain.models import (
    ArticleTrackStatus,
    CameraStatus,
    CheckStatus,
    DispatchDecision,
    EvidenceSource,
    GateState,
    OperatorAction,
    OperatorActionType,
    RestraintState,
    StationState,
)
from app.domain.state_machine import StationStateMachine
from tests.adversarial.adv_helpers import Station, check, phone

S = "C2-R1-S2"
OV = OperatorActionType.OVERRIDE


# ---------------------------------------------------------------- override abuse


def test_override_refused_on_hold_check(ride_config):
    st = Station(ride_config)
    st.run(3, seats={S: dict(restraint=RestraintState.OPEN, restraint_conf=0.95)})
    res = st.action(OV, target_id=f"seat.{S}.restraint", reason="rider says it is fine")
    assert not res.accepted
    r = st.run(8, seats={S: dict(restraint=RestraintState.OPEN, restraint_conf=0.95)})
    assert r.decision == DispatchDecision.HOLD


@pytest.mark.parametrize("target,health", [
    ("camera.sim_overhead.freshness", {"status": CameraStatus.FAILED}),
    ("model.health", {"model_available": False}),
    ("camera.sim_overhead.quality", {"lighting_score": 0.1}),
])
def test_override_refused_on_fault_and_camera_checks(ride_config, target, health):
    st = Station(ride_config)
    st.run(3, health=health)
    res = st.action(OV, target_id=target, reason="camera looks fine to me")
    assert not res.accepted
    assert target not in st.ev.overrides


@pytest.mark.parametrize("reason", [None, "", "short", "       ok      ", "1234567"])
def test_override_refused_without_a_real_reason(ride_config, reason):
    st = Station(ride_config)
    st.run(3, seats={S: dict(occlusion_fraction=0.6, occluded=True)})
    res = st.action(OV, target_id=f"seat.{S}.occupancy", reason=reason)
    assert not res.accepted


@pytest.mark.parametrize("target", [None, "", "seat.C9-R9-S9.restraint", "everything"])
def test_override_refused_on_missing_or_unknown_target(ride_config, target):
    st = Station(ride_config)
    st.run(3, operator=False)
    assert not st.action(OV, target_id=target, reason="override all the things").accepted


def test_override_on_unknown_is_labelled_and_cancelled_by_real_violation(ride_config):
    st = Station(ride_config)
    st.run(2, seats={S: dict(restraint_conf=0.5)})
    assert st.action(OV, target_id=f"seat.{S}.restraint", reason="checked the bar by hand").accepted
    r = st.run(8, seats={S: dict(restraint_conf=0.5)})
    c = check(r, f"seat.{S}.restraint")
    assert c.status == CheckStatus.PASS and c.source == EvidenceSource.OPERATOR_CONFIRMED
    assert c.evidence and (c.evidence.note or "").startswith("OVERRIDE")
    assert c.raw_status == CheckStatus.UNKNOWN  # vision result kept visible
    r = st.step(seats={S: dict(restraint=RestraintState.OPEN, restraint_conf=0.95)})
    assert check(r, f"seat.{S}.restraint").status == CheckStatus.HOLD
    r = st.run(8, seats={S: dict(restraint_conf=0.5)})  # back to low-confidence: override is gone
    assert check(r, f"seat.{S}.restraint").status == CheckStatus.UNKNOWN


def test_FIXED_override_must_not_mask_a_new_possible_violation(ride_config):
    """DEFECT-3 (override outlives the evidence it was granted on).

    The operator overrides seat.<S>.restraint while it is UNKNOWN because the lap bar reads LOCKED
    at confidence 0.5. Later the camera reports the bar OPEN at confidence 0.55. That is below
    immediate_hold_min_conf (0.6), so the raw status is UNKNOWN ("Lap bar possibly OPEN"), not
    HOLD, and evaluator._apply_override keeps showing PASS (OPERATOR_CONFIRMED). The decision
    stays CLEAR and the station READY. Overrides are dropped only on raw HOLD/FAULT, so any
    violation-type reading (OPEN/PARTIAL, UNBUCKLED, blocking posture, gate not closed) below 0.6
    is masked by an earlier override.
    """
    st = Station(ride_config)
    st.run(2, seats={S: dict(restraint_conf=0.5)})
    assert st.action(OV, target_id=f"seat.{S}.restraint", reason="checked the bar by hand").accepted
    st.run(8, seats={S: dict(restraint_conf=0.5)})
    r = st.run(3, seats={S: dict(restraint=RestraintState.OPEN, restraint_conf=0.55)})
    assert check(r, f"seat.{S}.restraint").status != CheckStatus.PASS, check(r, f"seat.{S}.restraint").explanation
    assert r.decision != DispatchDecision.CLEAR


def test_override_does_not_survive_cycle_reset(ride_config):
    st = Station(ride_config)
    st.run(2, seats={S: dict(occlusion_fraction=0.6, occluded=True)})
    assert st.action(OV, target_id=f"seat.{S}.occupancy", reason="seat checked in person").accepted
    st.ev.reset_cycle()
    r = st.run(8, seats={S: dict(occlusion_fraction=0.6, occluded=True)})
    assert check(r, f"seat.{S}.occupancy").status == CheckStatus.UNKNOWN


# ---------------------------------------------------------------- false-detection abuse


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_false_detection_without_reason_refused(ride_config, reason):
    st = Station(ride_config)
    r = st.run(3, articles=[phone(ride_config, S, conf=0.95)])
    tid = r.articles[0].track_id
    res = st.action(OperatorActionType.FALSE_DETECTION_CONFIRMED, target_id=tid, reason=reason)
    assert not res.accepted
    assert st.step(articles=[phone(ride_config, S, conf=0.95)]).decision == DispatchDecision.HOLD


def test_false_detection_keeps_evidence_and_history(ride_config):
    st = Station(ride_config)
    r = st.run(3, articles=[phone(ride_config, S, conf=0.95)])
    tr = r.articles[0]
    n_hist = len(tr.history)
    res = st.action(OperatorActionType.FALSE_DETECTION_CONFIRMED, target_id=tr.track_id,
                    reason="reflection on the seat back, not a phone")
    assert res.accepted
    r = st.step(articles=[phone(ride_config, S, conf=0.95)])
    after = next(t for t in [*r.articles, *st.ev.engine.resolved_tracks()] if t.track_id == tr.track_id)
    assert after.operator_resolution == OperatorActionType.FALSE_DETECTION_CONFIRMED
    assert after.source == EvidenceSource.OPERATOR_CONFIRMED
    assert len(after.history) >= n_hist and after.confidence_history
    assert after.status != ArticleTrackStatus.HOLD


def test_false_detection_on_unknown_track_refused(ride_config):
    st = Station(ride_config)
    st.run(2)
    res = st.action(OperatorActionType.FALSE_DETECTION_CONFIRMED, target_id="nope", reason="not a real object")
    assert not res.accepted


def test_actions_routed_to_the_wrong_component_are_refused(ride_config):
    st = Station(ride_config)
    st.to_ready()
    for t in (OperatorActionType.CONFIRM_CLEAR, OperatorActionType.DISPATCH):
        assert not st.ev.apply_operator_action(OperatorAction(action_type=t, timestamp=st.now), st.now).accepted
    for t in (OperatorActionType.OVERRIDE, OperatorActionType.FALSE_DETECTION_CONFIRMED,
              OperatorActionType.GUEST_SECURED_ITEM, OperatorActionType.OPERATOR_REMOVED_ITEM):
        res, _ = st.sm.on_operator_action(OperatorAction(action_type=t, timestamp=st.now, reason="x" * 20),
                                          st.result, st.now)
        assert not res.accepted


# ---------------------------------------------------------------- confirm / dispatch abuse


def _station_in(cfg, state: StationState) -> Station:
    st = Station(cfg)
    if state == StationState.IDLE:
        st.sm = StationStateMachine(cfg, start_state=StationState.IDLE)
        st.step()
    elif state == StationState.LOADING:
        st.step(loading_complete=False)
    elif state == StationState.CHECKING:
        st.run(2)
    elif state == StationState.HOLD:
        st.run(3, gates={"G1": (GateState.OPEN, 0.95)})
    elif state == StationState.FAULT:
        st.run(3, health={"status": CameraStatus.FAILED})
    else:
        st.to_ready()
        assert st.dispatch().accepted
        targets = {StationState.DISPATCHING: 0.1,
                   StationState.CYCLE_RUNNING: cfg.cycle.dispatching_s + 0.1,
                   StationState.UNLOADING: cfg.cycle.dispatching_s + cfg.cycle.cycle_running_s + 0.1}
        st.sm.tick(st.now + targets[state])
        st.now += targets[state]
    assert st.sm.state == state, st.sm.state
    return st


@pytest.mark.parametrize("state", [s for s in StationState if s != StationState.READY])
def test_dispatch_refused_in_every_non_ready_state(ride_config, state):
    st = _station_in(ride_config, state)
    before = st.sm.dispatch_count
    res = st.dispatch()
    assert not res.accepted, res.message
    assert st.sm.dispatch_count == before


@pytest.mark.parametrize("state", [StationState.HOLD, StationState.FAULT, StationState.LOADING])
def test_confirm_refused_outside_checking_clear(ride_config, state):
    st = _station_in(ride_config, state)
    assert not st.confirm().accepted
    assert not st.sm.operator_confirmed


def test_confirm_refused_while_pending(ride_config):
    st = Station(ride_config)
    r = st.run(2)
    assert r.decision == DispatchDecision.PENDING
    assert not st.confirm().accepted


def test_dispatch_with_pending_article_warning_refused(ride_config):
    st = Station(ride_config)
    st.to_ready()
    r = st.step(articles=[phone(ride_config, S, conf=0.4)])
    # H2: a new pending loose-article warning revokes the confirmation (station back to CHECKING)
    assert any(p.startswith("article:") for p in r.pending_warnings)
    assert st.sm.state == StationState.CHECKING and not st.sm.operator_confirmed
    res = st.dispatch()
    assert not res.accepted
    res = st.confirm()
    assert not res.accepted and "pending loose-article" in res.message.lower()


def test_double_dispatch_refused(ride_config):
    st = Station(ride_config)
    st.to_ready()
    assert st.dispatch().accepted
    assert not st.dispatch().accepted
    assert st.sm.dispatch_count == 1 and not st.sm.operator_confirmed


def test_confirm_then_fault_then_recover_needs_fresh_confirm(ride_config):
    st = Station(ride_config)
    st.to_ready()
    st.step(seats={S: dict(restraint=RestraintState.OPEN, restraint_conf=0.95)})
    assert st.sm.state == StationState.HOLD and not st.sm.operator_confirmed
    for _ in range(10):
        st.step()
        assert st.sm.state != StationState.READY
    assert st.sm.state == StationState.CHECKING and st.result.decision == DispatchDecision.CLEAR
    assert not st.dispatch().accepted
    assert st.confirm().accepted and st.dispatch().accepted


def test_cycle_completion_returns_to_loading_and_resets_latch(ride_config):
    st = Station(ride_config)
    st.to_ready()
    assert st.dispatch().accepted
    c = ride_config.cycle
    end = st.now + c.dispatching_s + c.cycle_running_s + c.unloading_s + 0.01
    st.sm.tick(end)
    st.now = end
    assert st.sm.state == StationState.LOADING
    assert not st.sm.operator_confirmed
    st.ev.reset_cycle()  # RunManager contract on UNLOADING -> LOADING
    # New cycle: loading completes, but the operator has not signalled again.
    r = st.run(15, operator=False)
    assert check(r, "operator.visual_check").status == CheckStatus.UNKNOWN
    assert st.sm.state == StationState.HOLD
    assert not st.confirm().accepted


def test_begin_checks_and_acknowledge_cannot_produce_ready(ride_config):
    st = Station(ride_config)
    st.step(loading_complete=False, operator=False)
    assert st.action(OperatorActionType.BEGIN_CHECKS).accepted
    for _ in range(10):
        st.step(loading_complete=False, operator=False)
        assert st.action(OperatorActionType.ACKNOWLEDGE).accepted
        assert st.sm.state != StationState.READY
