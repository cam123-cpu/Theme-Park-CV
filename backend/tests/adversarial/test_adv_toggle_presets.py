"""Adversarial: rapid fault toggling and immediate HOLD from READY (domain + real simulator)."""

from __future__ import annotations

import pytest

from app.domain.evaluator import StationEvaluator
from app.domain.models import (
    BeltState,
    CameraStatus,
    DispatchDecision,
    GateState,
    OperatorAction,
    OperatorActionType,
    Posture,
    RestraintState,
    RunMode,
    StationState,
)
from app.domain.state_machine import StationStateMachine
from app.simulator import SimulatorSource
from app.simulator.faults import FAULT_PRESETS
from tests.adversarial.adv_helpers import Station, assert_ready_invariant, phone
from tests.adversarial.test_adv_evidence import zone_point
from tests.domain.factories import person_with_foot

S = "C2-R1-S2"
BAD = (DispatchDecision.HOLD, DispatchDecision.FAULT)


def test_rapid_restraint_toggle_every_frame_never_ready(ride_config):
    st = Station(ride_config)
    st.to_ready()
    confirmed_seen = 0
    for i in range(60):
        open_ = i % 2 == 0
        r = st.step(seats={S: dict(restraint=RestraintState.OPEN if open_ else RestraintState.LOCKED,
                                   restraint_conf=0.95)})
        if st.confirm().accepted:  # presenter mashes confirm every frame
            confirmed_seen += 1
        assert_ready_invariant(r, st.sm)
        if open_:
            assert r.decision == DispatchDecision.HOLD
            assert st.sm.state != StationState.READY and not st.sm.operator_confirmed
        else:  # one good frame is never enough to become stable again
            assert r.decision != DispatchDecision.CLEAR
        assert not st.dispatch().accepted
    assert confirmed_seen == 0
    assert st.sm.confirmation_revoked_at is not None


@pytest.mark.parametrize("period", [2, 3, 4, 5])
def test_toggle_with_gaps_shorter_than_stability_never_clears(ride_config, period):
    """Fault present 1 frame out of every `period` (<= pass_stable_frames): never CLEAR."""
    assert period <= ride_config.stability.pass_stable_frames
    st = Station(ride_config)
    st.to_ready()
    for i in range(50):
        fault = i % period == 0
        r = st.step(gates={"G2": (GateState.OPEN if fault else GateState.CLOSED, 0.95)})
        st.confirm()
        assert_ready_invariant(r, st.sm)
        assert r.decision != DispatchDecision.CLEAR


def _domain_faults(cfg):
    x, y = zone_point(cfg)
    return {
        "restraint_open": dict(seats={S: dict(restraint=RestraintState.OPEN, restraint_conf=0.9)}),
        "restraint_partial": dict(seats={S: dict(restraint=RestraintState.PARTIAL, restraint_conf=0.9)}),
        "belt_unbuckled": dict(seats={S: dict(belt=BeltState.UNBUCKLED, belt_conf=0.9)}),
        "lean_out": dict(seats={S: dict(posture=Posture.LEANING_OUT, posture_conf=0.9)}),
        "standing": dict(seats={S: dict(posture=Posture.STANDING, posture_conf=0.9)}),
        "slumped": dict(seats={S: dict(posture=Posture.SLUMPED, posture_conf=0.9)}),
        "gate_open": dict(gates={"G3": (GateState.OPEN, 0.9)}),
        "gate_closing": dict(gates={"G3": (GateState.CLOSING, 0.9)}),
        "gate_obstructed": dict(gates={"G5": (GateState.OBSTRUCTED, 0.9)}),
        "person_in_zone": dict(persons=[person_with_foot(x, y)]),
        "train_misaligned": dict(train={"aligned": False, "offset_px": 80.0}),
        "camera_failed": dict(health={"status": CameraStatus.FAILED}),
        "model_down": dict(health={"model_available": False}),
        "phone_in_hand": dict(articles=[phone(cfg, S, conf=0.9)]),
        "occluded": dict(seats={S: dict(occlusion_fraction=0.8, occluded=True)}),
        "dark": dict(health={"lighting_score": 0.1}),
    }


DOMAIN_FAULTS = [
    "restraint_open", "restraint_partial", "belt_unbuckled", "lean_out", "standing", "slumped", "gate_open",
    "gate_closing", "gate_obstructed", "person_in_zone", "train_misaligned", "camera_failed", "model_down",
    "phone_in_hand", "occluded", "dark"]


@pytest.mark.parametrize("name", DOMAIN_FAULTS)
def test_domain_critical_fault_holds_within_one_frame_from_ready(ride_config, name):
    st = Station(ride_config)
    st.to_ready()
    r = st.step(**_domain_faults(ride_config)[name])
    assert r.decision in BAD, name
    assert st.sm.state in (StationState.HOLD, StationState.FAULT)
    assert not st.sm.operator_confirmed
    assert not st.dispatch().accepted


# ---------------------------------------------------------------- real simulator presets

NOT_IMMEDIATE = {
    "operator_skip_check": "takes effect next cycle by design",
    "move_phone_to_bin_C2-R1-S2": "resolution preset, not a fault",
    "person_in_restricted_zone": "guest walks in; covered by test_sim_person_walk_in_holds_on_zone_entry",
}
IMMEDIATE = [p["id"] for p in FAULT_PRESETS if p["id"] not in NOT_IMMEDIATE]


def _sim_to_ready(cfg, scenarios, sid="all_clear"):
    src = SimulatorSource(cfg, sid, scenarios=scenarios)
    ev = StationEvaluator(cfg, cfg.primary_camera_simulator, RunMode.SIMULATOR)
    sm = StationStateMachine(cfg)
    for _ in range(200):
        frame = src.step()
        now = src.sim_time
        r = ev.evaluate(frame.observation, now)
        sm.on_evaluation(r, frame.observation.loading_complete, now)
        if sm.available_actions(r, now).can_confirm:
            sm.on_operator_action(OperatorAction(action_type=OperatorActionType.CONFIRM_CLEAR, timestamp=now), r, now)
        if sm.state == StationState.READY:
            for _ in range(5):  # stay READY a little
                frame = src.step()
                now = src.sim_time
                r = ev.evaluate(frame.observation, now)
                sm.on_evaluation(r, frame.observation.loading_complete, now)
            assert sm.state == StationState.READY
            return src, ev, sm
    raise AssertionError("simulator never reached READY")


def _sim_step(src, ev, sm):
    frame = src.step()
    now = src.sim_time
    r = ev.evaluate(frame.observation, now)
    sm.on_evaluation(r, frame.observation.loading_complete, now)
    return frame, r


@pytest.mark.parametrize("preset_id", IMMEDIATE)
def test_sim_preset_from_ready_holds_on_next_frame(ride_config, scenarios, preset_id):
    src, ev, sm = _sim_to_ready(ride_config, scenarios)
    res = src.apply_control({"type": "inject", "preset_id": preset_id}, src.sim_time)
    assert res["ok"], res
    _, r = _sim_step(src, ev, sm)
    assert r.decision in BAD, (preset_id, r.decision, [b.check_id for b in r.blocking_reasons])
    assert sm.state in (StationState.HOLD, StationState.FAULT) and not sm.operator_confirmed


def test_sim_person_walk_in_holds_on_zone_entry(ride_config, scenarios):
    from app.domain.policies import point_in_polygon
    from app.domain.models import ZoneType
    src, ev, sm = _sim_to_ready(ride_config, scenarios)
    assert src.apply_control({"type": "inject", "preset_id": "person_in_restricted_zone"}, src.sim_time)["ok"]
    zones = [z for z in src.camera.zones if z.zone_type == ZoneType.RESTRICTED]
    entered = False
    for _ in range(40):
        _, r = _sim_step(src, ev, sm)
        inside = any(point_in_polygon(p.x, p.y, z.polygon) for p in src.world.persons.values() for z in zones)
        if inside:
            entered = True
            assert r.decision in BAD and sm.state != StationState.READY
        assert_ready_invariant(r, sm)
    assert entered


@pytest.fixture(scope="module")
def scenarios():
    from app.simulator import load_scenarios
    return load_scenarios()
