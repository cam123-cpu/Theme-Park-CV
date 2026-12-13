"""MultiCameraEvaluator fusion rules (ARCHITECTURE §11), driven by real simulator frames.

Frames come from the demo config's three simulated cameras; individual cameras' observations
are mutated where a rule needs a reading the simulator would not produce on its own.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from app.domain.models import (
    BeltState,
    CheckStatus,
    DispatchDecision,
    EvaluationResult,
    FrameObservation,
    Occupancy,
    OperatorAction,
    OperatorActionType,
    Posture,
    RestraintState,
    RunMode,
)
from app.fusion import MultiCameraEvaluator, create_evaluator
from app.fusion.evaluator import RULE_COVERAGE, RULE_DISAGREE, RULE_REDUNDANCY
from app.simulator import SimulatorSource, load_scenarios

OVERHEAD, PLATFORM, EXIT = "sim_overhead", "sim_platform_oblique", "sim_exit_oblique"
Mut = Callable[[str, FrameObservation], FrameObservation]


@pytest.fixture(scope="module")
def scenarios():
    return load_scenarios()


class Rig:
    def __init__(self, config, scenarios, scenario="all_clear", cameras=None):
        self.src = SimulatorSource(config, scenario, scenarios=scenarios)
        self.ev = MultiCameraEvaluator(config, cameras or config.simulator_camera_ids(), RunMode.SIMULATOR)
        self.result: EvaluationResult | None = None
        self.frame = None

    def step(self, n: int = 1, mut: Mut | None = None, drop_extra: bool = False) -> EvaluationResult:
        for _ in range(n):
            f = self.src.step()
            obs, extra = f.observation, dict(f.extra_observations)
            if mut is not None:
                obs = mut(OVERHEAD, obs)
                extra = {cid: mut(cid, o) for cid, o in extra.items()}
            if drop_extra:
                extra = {}
            self.frame = f
            self.result = self.ev.evaluate(obs, self.src.sim_time, extra)
        return self.result

    def until(self, t: float, mut: Mut | None = None) -> EvaluationResult:
        while self.src.world.t < t - 1e-6:
            self.step(mut=mut)
        return self.result

    def check(self, cid: str):
        return next(c for c in self.result.checks if c.check_id == cid)

    def cmd(self, action: str, **params):
        res = self.src.apply_control({"type": "command", "action": action, "params": params}, 0)
        assert res["ok"], res
        return res


def seat_mut(camera: str, seat: str, **upd) -> Mut:
    def m(cid: str, obs: FrameObservation) -> FrameObservation:
        if cid != camera:
            return obs
        seats = [s.model_copy(update=upd) if s.seat_id == seat else s for s in obs.seats]
        return obs.model_copy(update={"seats": seats})
    return m


@pytest.fixture
def rig(ride_config, scenarios):
    r = Rig(ride_config, scenarios)
    r.until(9.0)
    assert r.result.decision == DispatchDecision.CLEAR
    return r


def test_factory_builds_multi_camera_for_demo_config(ride_config):
    ev = create_evaluator(ride_config, OVERHEAD, RunMode.SIMULATOR)
    assert isinstance(ev, MultiCameraEvaluator) and ev.camera_ids == [OVERHEAD, PLATFORM, EXIT]
    single = ride_config.model_copy(update={"simulator_cameras": []})
    assert not isinstance(create_evaluator(single, OVERHEAD, RunMode.SIMULATOR), MultiCameraEvaluator)
    assert not isinstance(create_evaluator(ride_config, "platform_cam_1", RunMode.VIDEO), MultiCameraEvaluator)


def test_views_list_every_camera(rig):
    c = rig.check("seat.C2-R1-S2.restraint")
    assert c.status == CheckStatus.PASS
    assert [v.camera_id for v in c.views] == [OVERHEAD, PLATFORM, EXIT]
    assert all(v.role == "pass" and v.usable for v in c.views)
    gate = rig.check("station.gate.G1")
    assert [v.role for v in gate.views] == ["pass", "pass", "not_covered"]  # exit camera: no gates
    zone = rig.check("station.restricted_zone")
    assert zone.status == CheckStatus.PASS and zone.views[2].role == "not_covered"
    assert {c.check_id for c in rig.result.checks} >= {f"camera.{c}.freshness" for c in (OVERHEAD, PLATFORM, EXIT)}


# rule 1 ----------------------------------------------------------------------------------
def test_hazard_on_one_camera_holds_with_disagreement(rig):
    rig.cmd("view_disagreement", seat="C2-R1-S2", camera=PLATFORM, restraint="OPEN")
    r = rig.step()
    c = rig.check("seat.C2-R1-S2.restraint")
    assert r.decision == DispatchDecision.HOLD and c.status == CheckStatus.HOLD
    assert c.explanation.startswith("camera disagreement: sim_overhead PASS vs sim_platform_oblique HOLD")
    assert c.rule_id == RULE_DISAGREE
    assert {v.camera_id: v.role for v in c.views} == {OVERHEAD: "pass", PLATFORM: "hazard", EXIT: "pass"}
    assert r.blocking_reasons[0].check_id == "seat.C2-R1-S2.restraint"
    # a disagreement HOLD is never overridable
    res = rig.ev.apply_operator_action(OperatorAction(action_type=OperatorActionType.OVERRIDE, timestamp=0,
                                                      target_id=c.check_id, reason="looked at it myself"), 0)
    assert not res.accepted


# rule 2 ----------------------------------------------------------------------------------
def test_low_confidence_hazard_on_one_camera_is_unknown_critical(rig):
    mut = seat_mut(EXIT, "C1-R2-S1", restraint=RestraintState.OPEN, restraint_conf=0.5)
    r = rig.step(mut=mut)
    c = rig.check("seat.C1-R2-S1.restraint")
    assert c.status == CheckStatus.UNKNOWN and c.severity.value == "CRITICAL"
    assert "camera disagreement" in c.explanation and r.decision == DispatchDecision.HOLD
    assert {v.camera_id: v.role for v in c.views}[EXIT] == "hazard_unknown"


@pytest.mark.parametrize("field,value", [("occupancy_conf", float("nan")), ("restraint_conf", 3.0)])
def test_malformed_confidence_on_one_camera_blocks(rig, field, value):
    rig.step(mut=seat_mut(PLATFORM, "C3-R1-S2", **{field: value}))
    kind = field.removesuffix("_conf")
    c = rig.check(f"seat.C3-R1-S2.{kind}")
    assert c.status == CheckStatus.UNKNOWN  # the other angles' PASS does not outvote a malformed reading
    assert {v.camera_id: v.role for v in c.views}[PLATFORM] == "hazard_unknown"
    assert rig.result.decision == DispatchDecision.HOLD


# rule 3 ----------------------------------------------------------------------------------
def test_occlusion_resolved_by_second_angle(rig):
    rig.cmd("occlude_seat", seat="C1-R1-S2", fraction=0.7, camera=OVERHEAD)
    r = rig.step(5)
    c = rig.check("seat.C1-R1-S2.occupancy")
    assert r.decision == DispatchDecision.CLEAR and c.status == CheckStatus.PASS
    assert {v.camera_id: v.role for v in c.views}[OVERHEAD] == "no_view"
    assert "Verified by" in c.explanation and "no clear view from sim_overhead" in c.explanation


@pytest.mark.parametrize("holds,status", [(True, CheckStatus.HOLD), (False, CheckStatus.UNKNOWN)])
def test_conflicting_positive_readings(ride_config, scenarios, holds, status):
    cfg = ride_config.model_copy(update={"fusion": ride_config.fusion.model_copy(
        update={"disagreement_holds": holds})})
    rig = Rig(cfg, scenarios)
    rig.until(9.0)
    # exit camera confidently reads the seat EMPTY (no rider evidence) while the others see a rider
    mut = seat_mut(EXIT, "C2-R2-S1", occupancy=Occupancy.EMPTY, occupancy_conf=0.95, rider_bbox=None,
                   rider_track_id=None, posture=Posture.UNKNOWN, posture_conf=0.0,
                   belt=BeltState.NOT_APPLICABLE, belt_conf=0.95)
    r = rig.step(mut=mut)
    occ = rig.check("seat.C2-R2-S1.occupancy")
    assert occ.status == status and occ.rule_id == RULE_DISAGREE
    assert "PASS:OCCUPIED" in occ.explanation and "PASS:EMPTY" in occ.explanation
    for kind in ("belt", "posture"):  # occupancy not confirmed -> dependants cannot be positive
        assert rig.check(f"seat.C2-R2-S1.{kind}").status in (CheckStatus.HOLD, CheckStatus.UNKNOWN)
    assert r.decision == DispatchDecision.HOLD


def test_fused_streak_after_a_hazard(rig):
    """An angle that saw a hazard and then loses sight cannot clear faster than one camera."""
    rig.cmd("view_disagreement", seat="C2-R1-S2", camera=PLATFORM, restraint="OPEN")
    rig.step(3)
    assert rig.result.decision == DispatchDecision.HOLD
    rig.src.apply_control({"type": "clear_faults"}, 0)
    rig.cmd("occlude_seat", seat="C2-R1-S2", fraction=0.7, camera=PLATFORM)  # hazard camera now blind
    decisions = [rig.step().decision for _ in range(6)]
    n = rig.ev.config.stability.pass_stable_frames
    assert decisions[: n - 1] == [DispatchDecision.PENDING] * (n - 1)
    assert decisions[n - 1] == DispatchDecision.CLEAR
    c = rig.check("seat.C2-R1-S2.restraint")
    assert c.status == CheckStatus.PASS


# rule 4 ----------------------------------------------------------------------------------
def test_no_usable_camera_covers_check(rig):
    for cam in (OVERHEAD, PLATFORM, EXIT):
        rig.cmd("occlude_seat", seat="C3-R2-S2", fraction=0.7, camera=cam)
    r = rig.step()
    c = rig.check("seat.C3-R2-S2.occupancy")
    assert c.status == CheckStatus.UNKNOWN and r.decision == DispatchDecision.HOLD
    assert all(v.role == "no_view" for v in c.views)


def test_coverage_gap_after_camera_drops_out(ride_config, scenarios):
    cfg = ride_config.model_copy(update={"fusion": ride_config.fusion.model_copy(
        update={"require_all_cameras": False})})
    rig = Rig(cfg, scenarios, cameras=[OVERHEAD, EXIT])
    rig.until(9.0)
    assert rig.result.decision == DispatchDecision.CLEAR
    rig.cmd("camera_fail")  # overhead: the only camera with gates and the restricted zone
    r = rig.step()
    assert r.decision == DispatchDecision.HOLD
    for cid in ("station.restricted_zone", "station.gate.G1"):
        c = rig.check(cid)
        assert c.status == CheckStatus.UNKNOWN and c.rule_id == RULE_COVERAGE
        assert "sim_overhead excluded" in c.explanation
    fresh = rig.check("camera.sim_overhead.freshness")
    assert fresh.status == CheckStatus.WARN and not fresh.blocks_dispatch and fresh.rule_id == RULE_REDUNDANCY
    assert rig.check("seat.C1-R1-S1.restraint").status == CheckStatus.PASS  # exit camera still verifies seats


# rule 5 ----------------------------------------------------------------------------------
def test_camera_fault_require_all_faults(rig):
    rig.cmd("camera_fail", camera=EXIT)
    r = rig.step()
    assert r.decision == DispatchDecision.FAULT
    assert r.blocking_reasons[0].check_id == "camera.sim_exit_oblique.freshness"
    rig.cmd("camera_restore", camera=EXIT)
    decisions = [rig.step().decision for _ in range(8)]
    assert decisions[-1] == DispatchDecision.CLEAR


def test_camera_fault_dropped_when_not_required(ride_config, scenarios):
    cfg = ride_config.model_copy(update={"fusion": ride_config.fusion.model_copy(
        update={"require_all_cameras": False})})
    rig = Rig(cfg, scenarios)
    rig.until(9.0)
    rig.cmd("camera_freeze", camera=EXIT)
    rig.step(8)
    r = rig.result
    assert r.decision == DispatchDecision.CLEAR
    fresh = rig.check("camera.sim_exit_oblique.freshness")
    assert fresh.status == CheckStatus.WARN and not fresh.blocks_dispatch and "Redundancy degraded" in fresh.explanation
    assert "camera.sim_exit_oblique.freshness" in r.pending_warnings
    assert rig.ev.dropped == [EXIT]
    seat = rig.check("seat.C1-R1-S1.restraint")
    assert {v.camera_id: v.role for v in seat.views}[EXIT] == "dropped"
    # every camera faulted -> nothing to drop -> FAULT
    rig.cmd("camera_fail")
    rig.cmd("camera_fail", camera=PLATFORM)
    assert rig.step().decision == DispatchDecision.FAULT


def test_glare_camera_excluded_quality_warns(rig):
    rig.cmd("glare", camera=EXIT, value=0.7)
    r = rig.step(3)
    q = rig.check("camera.sim_exit_oblique.quality")
    assert q.status == CheckStatus.WARN and not q.blocks_dispatch
    assert r.decision == DispatchDecision.CLEAR
    assert {v.camera_id: v.role for v in rig.check("seat.C1-R1-S1.belt").views}[EXIT] == "no_view"


def test_station_lighting_drop_blocks_like_single_camera(rig):
    rig.cmd("set_lighting", value=0.3)
    r = rig.step(2)
    assert r.decision == DispatchDecision.HOLD
    q = rig.check("camera.sim_overhead.quality")
    assert q.status == CheckStatus.UNKNOWN and q.blocks_dispatch  # no usable camera left


def test_missing_extra_observation_goes_stale(rig):
    rig.step(drop_extra=True)
    assert rig.result.decision == DispatchDecision.CLEAR  # within the stale timeout
    rig.step(6, drop_extra=True)
    r = rig.result
    assert r.decision == DispatchDecision.FAULT
    ids = {b.check_id for b in r.blocking_reasons}
    assert {"camera.sim_platform_oblique.freshness", "camera.sim_exit_oblique.freshness"} <= ids


# rule 6 ----------------------------------------------------------------------------------
def test_verifying_while_best_view_is_verifying(ride_config, scenarios):
    rig = Rig(ride_config, scenarios)
    rig.until(6.3)
    pending = [c for c in rig.result.checks if c.status == CheckStatus.WARN and c.stability.verifying]
    assert pending, "seats should be verifying during the operator check"
    assert all(c.blocks_dispatch for c in pending)
    assert rig.result.decision in (DispatchDecision.PENDING, DispatchDecision.HOLD)


# overrides -------------------------------------------------------------------------------
def _override(ev, check_id, reason="checked in person by operator"):
    return ev.apply_operator_action(OperatorAction(action_type=OperatorActionType.OVERRIDE, timestamp=0,
                                                   target_id=check_id, reason=reason), 0)


def test_override_needs_every_covering_camera(rig):
    rig.cmd("occlude_seat", seat="C1-R1-S2", fraction=0.6)  # jacket: every angle
    rig.step(2)
    target = "seat.C1-R1-S2.occupancy"
    assert rig.check(target).status == CheckStatus.UNKNOWN
    res = _override(rig.ev, target)
    assert res.accepted, res.message
    assert all(target in ev.overrides for ev in rig.ev.evaluators.values())
    rig.step()
    c = rig.check(target)
    assert c.status == CheckStatus.PASS and c.source.value == "OPERATOR_CONFIRMED"
    assert all(v.role == "override" for v in c.views)


def test_override_rejected_and_rolled_back_when_one_camera_refuses(rig):
    rig.cmd("occlude_seat", seat="C1-R1-S2", fraction=0.6)
    mut = seat_mut(EXIT, "C1-R1-S2", occupancy_conf=0.0)  # exit camera did not observe it at all
    rig.step(2, mut=mut)
    target = "seat.C1-R1-S2.occupancy"
    res = _override(rig.ev, target)
    assert not res.accepted and "sim_exit_oblique" in res.message
    assert not any(target in ev.overrides for ev in rig.ev.evaluators.values())
    # the rollback gave the slots back: two overrides are still possible on other checks
    assert all(ev._overrides_granted == 0 for ev in rig.ev.evaluators.values())  # noqa: SLF001


def test_override_refused_when_fused_check_not_unknown(rig):
    res = _override(rig.ev, "seat.C1-R1-S2.occupancy")
    assert not res.accepted and "PASS" in res.message


# loose articles --------------------------------------------------------------------------
def test_article_tracks_prefixed_and_actions_routed(rig):
    rig.src.apply_control({"type": "inject", "preset_id": "phone_in_hand_C2-R1-S2"}, 0)
    r = rig.step(2)
    assert r.decision == DispatchDecision.HOLD
    tracks = {t.track_id.split(":")[0]: t for t in r.articles if t.source_object_id == "inj_phone_C2-R1-S2"}
    assert set(tracks) == {OVERHEAD, PLATFORM, EXIT}
    assert all(":" in t.track_id for t in r.articles)
    c = rig.check("seat.C2-R1-S2.loose_article")
    assert c.status == CheckStatus.HOLD and all(v.role == "hazard" for v in c.views)
    target = tracks[PLATFORM].track_id
    res = rig.ev.apply_operator_action(OperatorAction(action_type=OperatorActionType.GUEST_SECURED_ITEM,
                                                      timestamp=0, target_id=target), 0)
    assert res.accepted, res.message and res.action.target_id == target
    # fanned out: the same object's track on every camera went to RECHECK (still blocking)
    for cid, ev in rig.ev.evaluators.items():
        assert [t.status.value for t in ev.engine.tracks()] == ["RECHECK"], cid
    rig.src.apply_control({"type": "resolve_article", "object_id": "inj_phone_C2-R1-S2",
                           "resolution": "secured"}, 0)
    rig.step()
    assert rig.check("seat.C2-R1-S2.loose_article").blocks_dispatch
    for _ in range(40):
        r = rig.step()
    assert r.decision == DispatchDecision.CLEAR


def test_article_action_unknown_target_rejected(rig):
    res = rig.ev.apply_operator_action(OperatorAction(action_type=OperatorActionType.OPERATOR_REMOVED_ITEM,
                                                      timestamp=0, target_id="nope"), 0)
    assert not res.accepted and "<camera>:<track>" in res.message


def test_false_detection_is_per_camera(rig):
    rig.src.apply_control({"type": "inject", "preset_id": "drop_object_platform"}, 0)
    r = rig.step(2)
    ids = [t.track_id for t in r.articles if t.source_object_id == "inj_platform_sunglasses"]
    assert len(ids) >= 2
    res = rig.ev.apply_operator_action(OperatorAction(action_type=OperatorActionType.FALSE_DETECTION_CONFIRMED,
                                                      timestamp=0, target_id=ids[0], reason="shadow on floor"), 0)
    assert res.accepted, res.message
    r = rig.step(2)
    assert r.decision == DispatchDecision.HOLD  # the other angles still see the object
    assert rig.check("station.platform_objects").status == CheckStatus.HOLD


def test_reset_and_reset_cycle_fan_out(rig):
    rig.cmd("occlude_seat", seat="C1-R1-S2", fraction=0.6)
    rig.step(2)
    assert _override(rig.ev, "seat.C1-R1-S2.occupancy").accepted
    rig.ev.reset_cycle()
    assert not rig.ev.overrides and rig.ev._overrides_granted == 0  # noqa: SLF001
    rig.ev.reset()
    assert rig.ev.last_result is None
    assert all(ev.last_result is None for ev in rig.ev.evaluators.values())


@pytest.mark.parametrize("action_type,preset,obj", [
    (OperatorActionType.GUEST_SECURED_ITEM, "phone_in_hand_C2-R1-S2", "inj_phone_C2-R1-S2"),
    (OperatorActionType.OPERATOR_REMOVED_ITEM, "phone_in_hand_C2-R1-S2", "inj_phone_C2-R1-S2"),
    (OperatorActionType.FALSE_DETECTION_CONFIRMED, "drop_object_platform", "inj_platform_sunglasses"),
])
def test_article_feedback_names_the_targeted_prefixed_track(rig, action_type, preset, obj):
    rig.src.apply_control({"type": "inject", "preset_id": preset}, 0)
    r = rig.step(2)
    target = next(t.track_id for t in r.articles
                  if t.source_object_id == obj and t.track_id.startswith(f"{PLATFORM}:"))
    local = target.split(":", 1)[1]
    act = OperatorAction(action_type=action_type, timestamp=0, target_id=target, reason="shadow on the floor")
    res = rig.ev.apply_operator_action(act, 0)
    assert res.accepted, res.message
    assert target in res.message and res.action.target_id == target
    assert local not in res.message.replace(target, "")  # no bare camera-local id left
    if action_type == OperatorActionType.FALSE_DETECTION_CONFIRMED:  # a repeat is refused, also prefixed
        again = rig.ev.apply_operator_action(act, 0)
        assert not again.accepted and target in again.message
