"""Fusion safety review, round 2 (F1-F4): regression tests asserting the safe behaviour.

F1  the FALSE_DETECTION budget (MAX_FALSE_DETECTIONS_PER_CYCLE) is station-wide across cameras,
    keyed by physical object (DECISIONS #27).
F2  ``view_disagreement`` only injects hazard-direction readings (DECISIONS #25).
F3  a seat view occluded at exactly ``max_occlusion_fraction`` is not seen: an article the
    simulator hides at the limit never clears by absence (DECISIONS #32).
F4  an occupancy PASS that flips OCCUPIED -> EMPTY re-earns its stable streak (DECISIONS #32).
"""

from __future__ import annotations

import pytest

from app.config import load_ride_config
from app.domain.evaluator import StationEvaluator
from app.domain.models import CheckStatus, OperatorAction, OperatorActionType, RunMode
from app.domain.state_machine import StationStateMachine
from app.fusion import MultiCameraEvaluator
from app.loose_articles.engine import MAX_FALSE_DETECTIONS_PER_CYCLE
from app.simulator import SimulatorSource, load_scenarios

CFG = load_ride_config().config
CAMS = CFG.simulator_camera_ids()
REASON = "reflection, verified in person"


@pytest.fixture(scope="module")
def scenarios():
    return load_scenarios()


class Run:
    def __init__(self, scenarios, multi: bool = True, sid: str = "all_clear") -> None:
        self.src = SimulatorSource(CFG, sid, scenarios=scenarios)
        self.multi = multi
        self.ev = (MultiCameraEvaluator(CFG, CAMS, RunMode.SIMULATOR) if multi
                   else StationEvaluator(CFG, CFG.primary_camera_simulator, RunMode.SIMULATOR))
        self.sm = StationStateMachine(CFG, mode=RunMode.SIMULATOR)
        self.res = None

    def step(self, n: int = 1):
        for _ in range(n):
            f = self.src.step()
            now = self.src.sim_time
            self.res = (self.ev.evaluate(f.observation, now, f.extra_observations) if self.multi
                        else self.ev.evaluate(f.observation, now))
            self.sm.on_evaluation(self.res, f.observation.loading_complete, now)
            self.sm.tick(now)
            self.src.on_station_state(self.sm.state, now)
        return self.res

    def step_mut(self, cam: str, seat: str, **upd):
        """One step with ``cam``'s reading of ``seat`` replaced by ``upd``."""
        f = self.src.step()
        now = self.src.sim_time

        def mut(o):
            return o.model_copy(update={"seats": [x.model_copy(update=upd) if x.seat_id == seat else x
                                                  for x in o.seats]})
        primary = mut(f.observation) if cam == f.observation.camera_id else f.observation
        extra = {c: (mut(o) if c == cam else o) for c, o in f.extra_observations.items()}
        self.res = self.ev.evaluate(primary, now, extra)
        return self.res

    def until(self, t: float) -> None:
        while self.src.world.t < t - 1e-6:
            self.step()

    def cmd(self, action: str, **params) -> dict:
        return self.src.apply_control({"type": "command", "action": action, "params": params}, self.src.sim_time)

    def act(self, atype: str, target: str, reason: str | None = None):
        a = OperatorAction(action_type=OperatorActionType(atype), timestamp=self.src.sim_time,
                           target_id=target, reason=reason)
        return self.ev.apply_operator_action(a, self.src.sim_time)

    def sm_act(self, atype: str):
        a = OperatorAction(action_type=OperatorActionType(atype), timestamp=self.src.sim_time, operator_id="t")
        res, _ = self.sm.on_operator_action(a, self.res, self.src.sim_time)
        self.src.on_station_state(self.sm.state, self.src.sim_time)
        return res

    def check(self, cid: str):
        return next(c for c in self.res.checks if c.check_id == cid)

    def decision(self) -> str:
        return self.res.decision.value


# ----------------------------------------------------------------------------- F1
def _nine_articles(run: Run, multi: bool) -> None:
    run.until(8.0)
    for i, s in enumerate(CFG.seat_ids()[:9]):
        assert run.cmd("add_article", object_id=f"a{i}", seat=s, location="HAND", **{"class": "PHONE"})["ok"]
        if multi:  # each article visible to exactly one angle
            owner = CAMS[i % len(CAMS)]
            for c in CAMS:
                if c != owner:
                    assert run.cmd("occlude_seat", seat=s, camera=c, fraction=0.7)["ok"]
    run.step(40)


def _dismiss_all(run: Run) -> list:
    return [run.act("FALSE_DETECTION_CONFIRMED", a.track_id, REASON) for a in list(run.res.articles)]


def test_f1_single_camera_cap_holds(scenarios):
    r = Run(scenarios, multi=False)
    _nine_articles(r, False)
    assert sum(x.accepted for x in _dismiss_all(r)) == MAX_FALSE_DETECTIONS_PER_CYCLE
    r.step(30)
    assert r.decision() == "HOLD"


def test_f1_fused_cap_is_station_wide(scenarios):
    r = Run(scenarios, multi=True)
    _nine_articles(r, True)
    assert len({a.source_object_id for a in r.res.articles}) == 9
    results = _dismiss_all(r)
    assert sum(x.accepted for x in results) == MAX_FALSE_DETECTIONS_PER_CYCLE
    refused = [x for x in results if not x.accepted]
    assert refused and all("station-wide limit" in x.message for x in refused)
    r.step(30)
    assert r.decision() == "HOLD"
    assert r.sm_act("CONFIRM_CLEAR").accepted is False or r.sm_act("DISPATCH").accepted is False


def test_f1_same_object_on_several_angles_costs_one_slot(scenarios):
    r = Run(scenarios, multi=True)
    r.until(8.0)
    seats = CFG.seat_ids()
    # Four distinct objects, each visible to every camera that covers its seat.
    for i in range(4):
        assert r.cmd("add_article", object_id=f"b{i}", seat=seats[i], location="HAND", **{"class": "PHONE"})["ok"]
    r.step(40)
    by_obj: dict[str, list[str]] = {}
    for a in r.res.articles:
        by_obj.setdefault(a.source_object_id, []).append(a.track_id)
    multi_view = [o for o, ts in by_obj.items() if len(ts) > 1]
    assert multi_view, "need an object seen by more than one camera"
    first = multi_view[0]
    # Dismissing every angle of one object uses one station slot.
    for tid in by_obj[first]:
        assert r.act("FALSE_DETECTION_CONFIRMED", tid, REASON).accepted
    others = [o for o in sorted(by_obj) if o != first]
    accepted = [o for o in others if r.act("FALSE_DETECTION_CONFIRMED", by_obj[o][0], REASON).accepted]
    assert len(accepted) == MAX_FALSE_DETECTIONS_PER_CYCLE - 1  # 3rd distinct object refused (4 objects total)
    # Another angle of an already-dismissed object is still allowed (same physical object).
    for o in accepted:
        for tid in by_obj[o][1:]:
            assert r.act("FALSE_DETECTION_CONFIRMED", tid, REASON).accepted


def test_f1_budget_resets_with_cycle(scenarios):
    r = Run(scenarios, multi=True)
    _nine_articles(r, True)
    _dismiss_all(r)
    assert len(r.ev._false_detection_objects) == MAX_FALSE_DETECTIONS_PER_CYCLE
    r.ev.reset_cycle()
    assert not r.ev._false_detection_objects
    _dismiss_all(r)
    r.ev.reset()
    assert not r.ev._false_detection_objects


# ----------------------------------------------------------------------------- F2
@pytest.mark.parametrize("state", ["LOCKED", "CLOSED"])
def test_f2_safe_direction_misread_refused(scenarios, state):
    r = Run(scenarios, multi=True)
    r.until(9.0)
    res = r.cmd("view_disagreement", seat="C2-R1-S2", camera="sim_platform_oblique", restraint=state)
    assert not res["ok"]
    assert not r.src.world.cam_state("sim_platform_oblique").misreads


def test_f2_lying_angle_cannot_clear_open_bar(scenarios):
    s = "C2-R1-S2"
    r = Run(scenarios, multi=True)
    r.until(9.0)
    assert r.cmd("set_restraint", seat=s, state="OPEN")["ok"]
    assert r.cmd("occlude_seat", seat=s, camera="sim_overhead", fraction=0.7)["ok"]
    assert r.cmd("occlude_seat", seat=s, camera="sim_exit_oblique", fraction=0.7)["ok"]
    assert not r.cmd("view_disagreement", seat=s, camera="sim_platform_oblique", restraint="LOCKED")["ok"]
    r.step(15)
    assert r.decision() == "HOLD"


@pytest.mark.parametrize("state", ["OPEN", "PARTIAL", "UNKNOWN"])
def test_f2_hazard_direction_misread_still_accepted(scenarios, state):
    r = Run(scenarios, multi=True)
    r.until(9.0)
    assert r.cmd("view_disagreement", seat="C2-R1-S2", camera="sim_platform_oblique", restraint=state)["ok"]
    r.step(5)
    if state != "UNKNOWN":  # an UNKNOWN angle is "no view": the other angles still decide
        assert r.decision() == "HOLD"


def test_f2_scenario_validation_rejects_safe_misread():
    from app.simulator.actions import validate_action
    with pytest.raises(ValueError, match="hazard direction"):
        validate_action("view_disagreement", {"seat": "C2-R1-S2", "camera": "sim_platform_oblique",
                                              "restraint": "LOCKED"})


# ----------------------------------------------------------------------------- F3
def _occlude_at(scenarios, multi: bool, frac: float) -> Run:
    s = "C2-R1-S2"
    r = Run(scenarios, multi=multi)
    r.until(9.0)
    assert r.cmd("add_article", object_id="ph", seat=s, location="HAND", **{"class": "PHONE"})["ok"]
    r.step(10)
    assert r.check(f"seat.{s}.loose_article").status == CheckStatus.HOLD
    for c in (CAMS if multi else [CFG.primary_camera_simulator]):
        assert r.cmd("occlude_seat", seat=s, camera=c, fraction=frac)["ok"]
    r.step(20)
    return r


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("frac", [CFG.confidence.max_occlusion_fraction, 0.36])
def test_f3_article_hidden_at_limit_never_clears_by_absence(scenarios, multi, frac):
    r = _occlude_at(scenarios, multi, frac)
    assert "ph" in r.src.world.articles
    assert r.check("seat.C2-R1-S2.loose_article").status != CheckStatus.PASS
    assert r.decision() == "HOLD"


def test_f3_policy_and_engine_boundary_agree():
    from app.domain import policies as pol
    from app.domain.models import EvidenceSource, Occupancy, SeatObservation
    from app.simulator.observe import heavy_occlusion
    limit = CFG.confidence.max_occlusion_fraction
    seat = SeatObservation(seat_id="C2-R1-S2", occupancy=Occupancy.OCCUPIED, occupancy_conf=0.9,
                           source=EvidenceSource.SIMULATED_GROUND_TRUTH, occluded=True, occlusion_fraction=limit)
    assert pol.seat_occlusion_reason(seat, CFG) is not None
    assert pol.occlusion_at_limit(limit, limit) and not pol.occlusion_at_limit(limit - 0.01, limit)
    assert not pol.occlusion_at_limit(0.0, 0.0)

    class _W:
        config = CFG
    assert heavy_occlusion(_W()) == limit


# ----------------------------------------------------------------------------- F4
@pytest.mark.parametrize("multi", [False, True])
def test_f4_seat_emptying_reearns_stable_streak(scenarios, multi):
    s = "C2-R2-S1"
    r = Run(scenarios, multi=multi)
    r.until(9.0)
    assert r.cmd("set_belt", seat=s, state="NOT_APPLICABLE")["ok"]  # occupied + no belt -> blocking
    r.step(30)
    assert r.decision() == "HOLD"
    assert r.cmd("set_occupied", seat=s, occupied=False)["ok"]
    n = 0
    while r.decision() != "CLEAR" and n < 40:
        r.step()
        n += 1
    assert r.decision() == "CLEAR"
    assert n >= CFG.stability.pass_stable_frames


def test_f4_fused_newly_occupied_angle_not_outvoted_while_verifying(scenarios):
    """Stable EMPTY angles must not outvote one angle that newly reads OCCUPIED while its
    restarted streak verifies: that is a disagreement (blocking), never CLEAR."""
    from app.domain.models import Occupancy
    s = "C2-R2-S1"
    r = Run(scenarios, multi=True)
    r.until(9.0)
    assert r.cmd("set_occupied", seat=s, occupied=False)["ok"]
    r.step(30)
    assert r.decision() == "CLEAR"
    exit_cam = "sim_exit_oblique"
    for _ in range(CFG.stability.pass_stable_frames + 2):
        r.step_mut(exit_cam, s, occupancy=Occupancy.OCCUPIED, occupancy_conf=0.95)
        assert r.decision() != "CLEAR"
        assert r.check(f"seat.{s}.occupancy").blocks_dispatch
