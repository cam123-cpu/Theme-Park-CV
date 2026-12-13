"""Station state machine tests (ARCHITECTURE §6)."""

from __future__ import annotations

import pytest

from app.domain.models import (
    CheckStatus,
    DispatchDecision,
    OperatorAction,
    OperatorActionType,
    RestraintState,
    StationState,
)
from app.domain.state_machine import StationStateMachine
from tests.domain.factories import Runner, new_evaluator

S_ = StationState
A = OperatorActionType
OPEN = {"C2-R1-S2": dict(restraint=RestraintState.OPEN, restraint_conf=0.94)}


def act(t: OperatorActionType, ts: float = 0.0, **kw) -> OperatorAction:
    return OperatorAction(action_type=t, timestamp=ts, **kw)


class Rig:
    def __init__(self, cfg, start=S_.LOADING):
        self.cfg = cfg
        self.ev, self.eng = new_evaluator(cfg)
        self.r = Runner(self.ev, cfg)
        self.sm = StationStateMachine(cfg, start_state=start)
        self.res = None
        self.now = 0.0

    def step(self, loading_complete=True, **kw):
        self.res = self.r.step(loading_complete=loading_complete, **kw)
        self.now = self.res.timestamp
        tr = self.sm.on_evaluation(self.res, loading_complete, self.now)
        tr += self.sm.tick(self.now)
        return tr

    def settle(self, **kw):
        out = []
        for _ in range(self.cfg.stability.pass_stable_frames):
            out += self.step(**kw)
        return out

    def do(self, t, **kw):
        result, tr = self.sm.on_operator_action(act(t, self.now, **kw), self.res, self.now)
        return result, tr

    def to_ready(self):
        self.settle()
        assert self.sm.state == S_.CHECKING and self.res.decision == DispatchDecision.CLEAR
        res, _ = self.do(A.CONFIRM_CLEAR)
        assert res.accepted, res.message
        assert self.sm.state == S_.READY


@pytest.fixture
def rig(ride_config):
    return Rig(ride_config)


def test_loading_waits_for_loading_complete(rig):
    for _ in range(10):
        assert rig.step(loading_complete=False) == []
    assert rig.sm.state == S_.LOADING and "Loading" in rig.sm.state_reason
    tr = rig.step()
    assert tr[0].from_state == S_.LOADING and tr[0].to_state == S_.CHECKING


def test_fault_during_loading_goes_to_fault_and_back_to_loading(rig):
    rig.step(loading_complete=False, health=dict(model_available=False))
    assert rig.sm.state == S_.FAULT
    rig.step(loading_complete=False)
    assert rig.sm.state == S_.LOADING


def test_clear_awaits_confirmation(rig):
    rig.settle()
    assert rig.sm.state == S_.CHECKING
    assert rig.sm.state_reason == "All checks pass — awaiting operator confirmation"
    assert not rig.sm.operator_confirmed


def test_confirm_rejected_unless_checking_and_clear(rig):
    rig.step()  # PENDING
    res, _ = rig.do(A.CONFIRM_CLEAR)
    assert not res.accepted and "PENDING" in res.message
    rig.settle()
    rig.step(seats=OPEN)
    assert rig.sm.state == S_.HOLD
    res, _ = rig.do(A.CONFIRM_CLEAR)
    assert not res.accepted
    assert res.message == "Confirm refused: station is HOLD — 1 blocking reason"


def test_confirm_then_ready_then_dispatch(rig):
    rig.to_ready()
    assert rig.sm.operator_confirmed
    res, tr = rig.do(A.DISPATCH)
    assert res.accepted and tr[-1].to_state == S_.DISPATCHING
    assert not rig.sm.operator_confirmed and rig.sm.dispatch_count == 1


def test_confirm_twice_rejected(rig):
    rig.to_ready()
    res, _ = rig.do(A.CONFIRM_CLEAR)
    assert not res.accepted and "already confirmed" in res.message


def test_confirmation_revoked_on_any_non_clear(rig):
    rig.to_ready()
    tr = rig.step(seats=OPEN)
    assert rig.sm.state == S_.HOLD and not rig.sm.operator_confirmed
    assert "revoked" in tr[0].reason
    rig.settle()
    assert rig.sm.state == S_.CHECKING  # needs a fresh confirmation


def test_confirmation_revoked_by_pending(rig):
    rig.to_ready()
    rig.step(seats=OPEN)
    rig.step()  # PENDING
    assert rig.sm.state == S_.CHECKING and not rig.sm.operator_confirmed


def test_dispatch_rejected_unless_ready(rig):
    rig.settle()
    res, _ = rig.do(A.DISPATCH)
    assert not res.accepted and "not confirmed" in res.message
    rig.step(seats=OPEN)
    rig.step(seats=OPEN, gates={"G1": ("OPEN", 0.9)})
    res, _ = rig.do(A.DISPATCH)
    assert res.message == "Dispatch refused: station is HOLD — 2 blocking reasons"


def test_dispatch_rejected_with_pending_article_warning(rig):
    rig.to_ready()
    rig.eng.pending = ["trk-1"]
    rig.step()
    # H2: a pending warning that appears after the confirmation revokes it
    assert rig.sm.state == S_.CHECKING and not rig.sm.operator_confirmed
    assert "pending loose-article" in rig.sm.state_reason
    res, _ = rig.do(A.DISPATCH)
    assert not res.accepted
    res, _ = rig.do(A.CONFIRM_CLEAR)
    assert res.message == "Confirm refused: 1 pending loose-article warning must be resolved first"
    acts = rig.sm.available_actions(rig.res, rig.now)
    assert not acts.can_dispatch and not acts.can_confirm and acts.confirm_disabled_reason == res.message


def test_non_article_pending_warning_does_not_refuse_dispatch(rig):
    rig.settle(seats={"C1-R1-S1": dict(posture="ARMS_RAISED", posture_conf=0.9)})
    rig.do(A.CONFIRM_CLEAR)
    res, _ = rig.do(A.DISPATCH)
    assert res.accepted


def test_dispatch_with_stale_result_rejected(rig):
    rig.to_ready()
    result, _ = rig.sm.on_operator_action(act(A.DISPATCH), rig.res, rig.now + 5)
    assert not result.accepted and "stale" in result.message


def test_dispatch_without_result_rejected(rig):
    rig.to_ready()
    result, _ = rig.sm.on_operator_action(act(A.DISPATCH), None, rig.now)
    assert not result.accepted


def test_cycle_timers_and_return_to_loading(rig, ride_config):
    rig.to_ready()
    t0 = rig.now
    rig.do(A.DISPATCH)
    c = ride_config.cycle
    assert rig.sm.tick(t0 + c.dispatching_s - 0.01) == []
    tr = rig.sm.tick(t0 + c.dispatching_s)
    assert tr[0].to_state == S_.CYCLE_RUNNING
    # evaluation ignored during cycle phases
    rig.res = rig.r.step(seats=OPEN)
    assert rig.sm.on_evaluation(rig.res, True, t0 + c.dispatching_s + 1) == []
    assert rig.sm.state == S_.CYCLE_RUNNING
    tr = rig.sm.tick(t0 + c.dispatching_s + c.cycle_running_s)
    assert tr[0].to_state == S_.UNLOADING
    tr = rig.sm.tick(t0 + c.dispatching_s + c.cycle_running_s + c.unloading_s)
    assert tr[0].to_state == S_.LOADING and rig.sm.state_reason.startswith("Loading")


def test_large_tick_cascades_with_exact_boundaries(rig, ride_config):
    rig.to_ready()
    t0 = rig.now
    rig.do(A.DISPATCH)
    tr = rig.sm.tick(t0 + 1000)
    c = ride_config.cycle
    assert [x.to_state for x in tr] == [S_.CYCLE_RUNNING, S_.UNLOADING, S_.LOADING]
    assert tr[0].t == pytest.approx(t0 + c.dispatching_s)
    assert tr[-1].t == pytest.approx(t0 + c.dispatching_s + c.cycle_running_s + c.unloading_s)
    assert rig.sm.phase_started_at == pytest.approx(tr[-1].t)


def test_fault_and_recovery_path(rig):
    rig.to_ready()
    rig.step(health=dict(status="FAILED"))
    assert rig.sm.state == S_.FAULT and not rig.sm.operator_confirmed
    assert rig.sm.state_reason.startswith("FAULT")
    rig.step()  # camera back, freshness verifying -> PENDING
    assert rig.sm.state == S_.CHECKING
    rig.settle()
    assert rig.sm.state == S_.CHECKING  # never auto-READY after a fault
    rig.do(A.CONFIRM_CLEAR)
    assert rig.sm.state == S_.READY


def test_fault_beats_loading_incomplete(rig):
    rig.settle()
    rig.step(loading_complete=False, health=dict(model_available=False))
    assert rig.sm.state == S_.FAULT


def test_loading_complete_false_returns_to_loading(rig):
    rig.to_ready()
    tr = rig.step(loading_complete=False)
    assert rig.sm.state == S_.LOADING and not rig.sm.operator_confirmed and "revoked" in tr[0].reason


def test_begin_checks(rig):
    res, tr = rig.do(A.BEGIN_CHECKS)
    assert res.accepted and rig.sm.state == S_.CHECKING
    # loading_complete from the source stays false (video mode) but BEGIN_CHECKS latched it
    rig.step(loading_complete=False)
    assert rig.sm.state != S_.LOADING
    res, _ = rig.do(A.BEGIN_CHECKS)
    assert not res.accepted and "not LOADING" in res.message


def test_acknowledge_always_accepted_and_evaluator_actions_rejected(rig):
    assert rig.do(A.ACKNOWLEDGE)[0].accepted
    for t in (A.OVERRIDE, A.GUEST_SECURED_ITEM, A.OPERATOR_REMOVED_ITEM, A.FALSE_DETECTION_CONFIRMED):
        res, tr = rig.do(t)
        assert not res.accepted and "evaluator" in res.message and tr == []


def test_idle_rejects_actions_and_ignores_evaluation(ride_config):
    rig = Rig(ride_config, start=S_.IDLE)
    assert rig.step() == []
    res, _ = rig.do(A.CONFIRM_CLEAR)
    assert not res.accepted and "no active run" in res.message


def test_available_actions(rig):
    rig.settle()
    a = rig.sm.available_actions(rig.res, rig.now)
    assert a.can_confirm and not a.can_dispatch and a.dispatch_disabled_reason
    rig.do(A.CONFIRM_CLEAR)
    a = rig.sm.available_actions(rig.res, rig.now)
    assert not a.can_confirm and a.can_dispatch


def test_confirmation_not_required_policy(ride_config):
    cfg = ride_config.model_copy(deep=True)
    cfg.station_policy.operator_confirmation_required = False
    rig = Rig(cfg)
    rig.settle()
    assert rig.sm.state == S_.READY
    assert rig.do(A.DISPATCH)[0].accepted


def test_hold_state_reason_names_top_reason(rig):
    rig.settle()
    rig.step(seats=OPEN)
    assert rig.sm.state_reason == "HOLD — Lap bar open — C2-R1-S2"
    assert rig.res.blocking_reasons[0].status == CheckStatus.HOLD


def test_reset(rig):
    rig.to_ready()
    rig.sm.reset()
    assert rig.sm.state == S_.LOADING and not rig.sm.operator_confirmed
