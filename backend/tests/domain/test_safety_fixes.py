"""Regression tests for the safety-fix pass (contradictions, malformed confidences, overrides,
stale confirm, reused frame ids). Real evaluator + real loose-article engine + state machine."""

from __future__ import annotations

import pytest

from app.config import load_ride_config
from app.config.loader import REPO_ROOT
from app.domain import policies as pol
from app.domain.evaluator import StationEvaluator
from app.domain.models import (
    BBox,
    BeltState,
    CameraHealth,
    CameraStatus,
    CheckStatus,
    DispatchDecision,
    EvidenceSource,
    FrameObservation,
    GateState,
    Keypoint,
    Occupancy,
    OperatorAction,
    OperatorActionType,
    PersonRole,
    Posture,
    RestraintState,
    RunMode,
    SeatObservation,
    Severity,
    StationState,
    TrainObservation,
    ZoneType,
)
from app.domain.state_machine import StationStateMachine
from tests.adversarial.adv_helpers import CAM, Station, check, phone
from tests.domain.factories import operator_person, person_with_foot, seat_bbox

S = "C2-R1-S2"
NAN, INF = float("nan"), float("inf")
OV = OperatorActionType.OVERRIDE
BAD = (CheckStatus.UNKNOWN, CheckStatus.HOLD, CheckStatus.FAULT)


def zone_point(cfg):
    z = next(z for z in cfg.camera(CAM).zones if z.zone_type == ZoneType.RESTRICTED)
    xs, ys = [p[0] for p in z.polygon], [p[1] for p in z.polygon]
    return sum(xs) / len(xs), sum(ys) / len(ys)


# ------------------------------------------------------------------ 1. contradictory seat evidence


@pytest.mark.parametrize("evidence", [
    {"rider_bbox": "seat"},
    {"rider_track_id": "r-ghost"},
    {"posture": Posture.UPRIGHT, "posture_conf": 0.9},
    {"posture": Posture.STANDING, "posture_conf": 0.95},
    {"belt": BeltState.BUCKLED, "belt_conf": 0.9},
    {"belt": BeltState.UNBUCKLED, "belt_conf": 0.9},
    {"keypoints": [Keypoint(name="nose", x=500, y=400, confidence=0.9)]},
])
def test_empty_seat_with_any_rider_evidence_is_contradictory(ride_config, evidence):
    over = dict(evidence)
    if over.get("rider_bbox") == "seat":
        over["rider_bbox"] = seat_bbox(ride_config, S)
    st = Station(ride_config)
    r = st.run(8, empty=(S,), seats={S: over})
    occ = check(r, f"seat.{S}.occupancy")
    assert occ.status == CheckStatus.UNKNOWN and occ.blocks_dispatch
    assert "contradictory evidence: seat reported empty but rider evidence present" in occ.explanation
    for kind in ("restraint", "belt", "posture"):
        c = check(r, f"seat.{S}.{kind}")
        assert c.status in BAD and c.blocks_dispatch, (kind, c.status, c.explanation)
    assert r.decision == DispatchDecision.HOLD


def test_plain_empty_seat_still_not_applicable(ride_config):
    r = Station(ride_config).run(8, empty=(S,))
    assert check(r, f"seat.{S}.occupancy").status == CheckStatus.PASS
    assert check(r, f"seat.{S}.belt").status == CheckStatus.NOT_APPLICABLE
    assert check(r, f"seat.{S}.posture").status == CheckStatus.NOT_APPLICABLE


# ------------------------------------------------------------------ 2. malformed confidences


@pytest.mark.parametrize("value", [NAN, INF, -INF, -0.1, 1.5, 5.0])
def test_valid_conf_rejects_malformed(value):
    assert not pol.valid_conf(value)
    assert not pol.conf_meets(value, 0.0)


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_valid_conf_accepts_unit_interval(value):
    assert pol.valid_conf(value)


@pytest.mark.parametrize("conf", [NAN, INF, -0.2, 1.5])
def test_person_in_restricted_zone_with_invalid_confidence_is_unknown(ride_config, conf):
    st = Station(ride_config)
    st.to_ready()
    x, y = zone_point(ride_config)
    r = st.run(3, persons=[person_with_foot(x, y, conf=conf, track_id="bad")])
    c = check(r, "station.restricted_zone")
    assert c.status == CheckStatus.UNKNOWN and c.blocks_dispatch
    assert "invalid detector confidence" in c.explanation
    assert r.decision != DispatchDecision.CLEAR and st.sm.state != StationState.READY


def test_invalid_confidence_person_outside_zones_is_ignored(ride_config):
    r = Station(ride_config).run(8, persons=[person_with_foot(560, 600, conf=NAN)])
    assert check(r, "station.restricted_zone").status == CheckStatus.PASS


@pytest.mark.parametrize("field,kind,value", [
    ("restraint_conf", "restraint", 5.0), ("restraint_conf", "restraint", INF),
    ("belt_conf", "belt", 1.01), ("posture_conf", "posture", 2.0), ("occupancy_conf", "occupancy", 1.5),
])
def test_out_of_range_seat_confidence_is_unknown_never_high(ride_config, field, kind, value):
    r = Station(ride_config).run(8, seats={S: {field: value}})
    c = check(r, f"seat.{S}.{kind}")
    assert c.status == CheckStatus.UNKNOWN and c.blocks_dispatch, c.explanation
    assert r.decision == DispatchDecision.HOLD


def test_open_restraint_at_conf_above_one_is_not_immediate_hold_but_blocks(ride_config):
    r = Station(ride_config).step(seats={S: dict(restraint=RestraintState.OPEN, restraint_conf=5.0)})
    assert check(r, f"seat.{S}.restraint").status == CheckStatus.UNKNOWN
    assert r.decision == DispatchDecision.HOLD


@pytest.mark.parametrize("over", [
    {"occlusion_fraction": 1.5}, {"occlusion_fraction": -0.2, "occluded": False},
    {"keypoints": [Keypoint(name="nose", x=1, y=1, confidence=NAN)]},
])
def test_malformed_seat_fractions_and_keypoints_block(ride_config, over):
    r = Station(ride_config).run(8, seats={S: over})
    assert r.decision == DispatchDecision.HOLD


@pytest.mark.parametrize("gate", [(GateState.CLOSED, 1.5), (GateState.CLOSED, INF)])
def test_gate_closed_with_invalid_confidence_is_unknown(ride_config, gate):
    r = Station(ride_config).run(8, gates={"G1": gate})
    assert check(r, "station.gate.G1").status == CheckStatus.UNKNOWN


@pytest.mark.parametrize("fps", [NAN, INF, -1.0])
def test_non_finite_fps_is_freshness_fault(ride_config, fps):
    r = Station(ride_config).step(health={"fps": fps})
    assert check(r, "camera.sim_overhead.freshness").status == CheckStatus.FAULT
    assert r.decision == DispatchDecision.FAULT


@pytest.mark.parametrize("health", [{"lighting_score": 1.5}, {"global_occlusion": -0.5}, {"global_occlusion": INF}])
def test_out_of_range_quality_values_are_unknown(ride_config, health):
    r = Station(ride_config).run(8, health=health)
    assert check(r, "camera.sim_overhead.quality").status == CheckStatus.UNKNOWN


@pytest.mark.parametrize("gesture_conf", [5.0, INF])
def test_gesture_with_out_of_range_confidence_never_latches(ride_config, gesture_conf):
    st = Station(ride_config)
    op = operator_person(conf=gesture_conf)
    r = st.run(10, operator=False, persons=[op])
    assert check(r, "operator.visual_check").status == CheckStatus.UNKNOWN


# ------------------------------------------------------------------ 4. overrides and the evidence behind them


def _override(st, target, reason="checked it by hand at the seat"):
    return st.action(OV, target_id=target, reason=reason)


def test_override_withdrawn_when_observed_value_changes_even_if_still_unknown(ride_config):
    st = Station(ride_config)
    st.run(2, seats={S: dict(restraint_conf=0.5)})
    assert _override(st, f"seat.{S}.restraint").accepted
    r = st.run(3, seats={S: dict(restraint_conf=0.5)})
    assert check(r, f"seat.{S}.restraint").status == CheckStatus.PASS
    r = st.step(seats={S: dict(restraint=RestraintState.CLOSED, restraint_conf=0.5)})  # new reading, still UNKNOWN
    c = check(r, f"seat.{S}.restraint")
    assert c.status == CheckStatus.UNKNOWN and "withdrawn" in c.explanation
    assert any(t.check_id == c.check_id and t.to_status == CheckStatus.UNKNOWN for t in r.check_transitions)
    r = st.run(3, seats={S: dict(restraint_conf=0.5)})  # back to the original reading: override is gone for good
    assert check(r, f"seat.{S}.restraint").status == CheckStatus.UNKNOWN
    assert st.ev.overrides == {}


def test_override_withdrawn_when_raw_status_passes(ride_config):
    st = Station(ride_config)
    st.run(2, seats={S: dict(restraint_conf=0.5)})
    assert _override(st, f"seat.{S}.restraint").accepted
    st.run(2)  # confident LOCKED reading: raw PASS
    assert st.ev.overrides == {}
    r = st.run(3, seats={S: dict(restraint_conf=0.5)})
    assert check(r, f"seat.{S}.restraint").status == CheckStatus.UNKNOWN


def test_operator_visual_check_cannot_be_overridden(ride_config):
    st = Station(ride_config)
    st.run(3, operator=False)
    res = _override(st, "operator.visual_check")
    assert not res.accepted and "visual check" in res.message


# (a) hazard readings are never overridable, whatever the confidence
@pytest.mark.parametrize("target,kw", [
    (f"seat.{S}.restraint", dict(seats={S: dict(restraint=RestraintState.OPEN, restraint_conf=0.55)})),
    (f"seat.{S}.restraint", dict(seats={S: dict(restraint=RestraintState.PARTIAL, restraint_conf=0.3)})),
    (f"seat.{S}.belt", dict(seats={S: dict(belt=BeltState.UNBUCKLED, belt_conf=0.5)})),
    (f"seat.{S}.posture", dict(seats={S: dict(posture=Posture.STANDING, posture_conf=0.5)})),
    ("station.gate.G1", dict(gates={"G1": (GateState.OPEN, 0.5)})),
    ("station.gate.G1", dict(gates={"G1": (GateState.OBSTRUCTED, 0.4)})),
    ("station.train_alignment", dict(train={"aligned": False, "confidence": 0.5})),
])
def test_override_refused_for_low_confidence_hazard_reading(ride_config, target, kw):
    st = Station(ride_config)
    r = st.run(3, **kw)
    c = check(r, target)
    assert c.status == CheckStatus.UNKNOWN and c.severity == Severity.CRITICAL, c.explanation
    assert c.explanation.startswith("Possible")
    assert not _override(st, target).accepted


def test_override_refused_for_restricted_zone_and_loose_articles(ride_config):
    st = Station(ride_config)
    x, y = zone_point(ride_config)
    st.run(3, persons=[person_with_foot(x, y, conf=NAN)])
    assert not _override(st, "station.restricted_zone").accepted
    st2 = Station(ride_config)
    st2.run(3, seats={S: dict(occlusion_fraction=0.6, occluded=True)})
    assert check(st2.result, f"seat.{S}.loose_article").status == CheckStatus.UNKNOWN
    assert not _override(st2, f"seat.{S}.loose_article").accepted


# (b) checks that were never observed are not overridable
@pytest.mark.parametrize("target,kw", [
    (f"seat.{S}.occupancy", dict(drop_seats=(S,))),
    (f"seat.{S}.restraint", dict(seats={S: dict(restraint=RestraintState.UNKNOWN, restraint_conf=0.0,
                                               detail={"restraint_model": "placeholder-unknown"})})),
    (f"seat.{S}.restraint", dict(seats={S: dict(restraint_conf=0.5,
                                               detail={"restraint_model": "placeholder-unknown"})})),
    (f"seat.{S}.belt", dict(seats={S: dict(belt=BeltState.NOT_VISIBLE, belt_conf=0.0)})),
    ("station.gate.G1", dict(drop_gates=("G1",))),
    ("station.train_alignment", dict(train={"aligned": False, "confidence": 0.0})),
])
def test_override_refused_for_unobserved_checks(ride_config, target, kw):
    st = Station(ride_config)
    r = st.run(3, **kw)
    assert check(r, target).status == CheckStatus.UNKNOWN
    res = _override(st, target)
    assert not res.accepted and "not observed" in res.message, res.message


# (d) unobserved explanations
@pytest.mark.parametrize("target,kw", [
    ("station.train_alignment", dict(train={"aligned": False, "confidence": 0.0})),
    ("station.gate.G1", dict(drop_gates=("G1",))),
    (f"seat.{S}.restraint", dict(seats={S: dict(restraint=RestraintState.UNKNOWN, restraint_conf=0.0,
                                               detail={"restraint_model": "placeholder-unknown"})})),
    (f"seat.{S}.occupancy", dict(drop_seats=(S,))),
])
def test_unobserved_checks_say_not_observed(ride_config, target, kw):
    c = check(Station(ride_config).step(**kw), target)
    assert c.status == CheckStatus.UNKNOWN
    assert "not observed by this camera — cannot verify" in c.explanation
    assert c.evidence is not None and c.evidence.note == pol.NOT_OBSERVED_NOTE


def test_degraded_safe_reading_is_still_overridable(ride_config):
    st = Station(ride_config)
    st.run(2, seats={S: dict(occlusion_fraction=0.6, occluded=True)})
    assert _override(st, f"seat.{S}.occupancy").accepted


# (c) cap per cycle
def test_override_cap_per_cycle(ride_config):
    seats = ["C1-R1-S1", "C1-R1-S2", "C1-R2-S1"]
    st = Station(ride_config)
    st.run(2, seats={s: dict(restraint_conf=0.5) for s in seats})
    results = [_override(st, f"seat.{s}.restraint") for s in seats]
    assert [r.accepted for r in results] == [True] * pol.MAX_OVERRIDES_PER_CYCLE + [False] * (
        len(seats) - pol.MAX_OVERRIDES_PER_CYCLE)
    assert "limit" in results[-1].message
    st.ev.reset_cycle()
    st.run(2, seats={s: dict(restraint_conf=0.5) for s in seats})
    assert _override(st, f"seat.{seats[-1]}.restraint").accepted


# Net effect: webcam bench in VIDEO mode cannot be overridden to CLEAR
def _bench_obs(cfg, frame_id: int) -> FrameObservation:
    cam = cfg.camera("webcam_bench")
    mi = EvidenceSource.MODEL_INFERENCE
    seats = []
    for sid, poly in cam.seat_regions.items():
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        seats.append(SeatObservation(
            seat_id=sid, occupancy=Occupancy.OCCUPIED, occupancy_conf=0.9, rider_track_id=f"p-{sid}",
            rider_bbox=BBox(x1=min(xs) + 20, y1=min(ys) + 20, x2=max(xs) - 20, y2=max(ys) - 20),
            posture=Posture.UPRIGHT, posture_conf=0.85, restraint=RestraintState.UNKNOWN, restraint_conf=0.0,
            belt=BeltState.NOT_VISIBLE, belt_conf=0.0, source=mi,
            detail={"restraint_model": "placeholder-unknown", "belt_model": "none"}))
    ts = frame_id * 0.1
    return FrameObservation(
        frame_id=frame_id, timestamp=ts, camera_id="webcam_bench", mode=RunMode.VIDEO, source=mi,
        source_version="test", seats=seats, persons=[], gates=[],
        train=TrainObservation(present=True, aligned=False, confidence=0.0, source=mi),
        health=CameraHealth(camera_id="webcam_bench", status=CameraStatus.OK, frame_timestamp=ts, fps=15.0,
                            inference_latency_ms=20.0, model_name="yolox-nano-onnx", model_version="0.1.1rc0"),
        loading_complete=True)


def test_webcam_bench_video_no_override_sequence_reaches_clear():
    cfg = load_ride_config(REPO_ROOT / "config" / "rides" / "webcam_bench.yaml").config
    ev = StationEvaluator(cfg, "webcam_bench", RunMode.VIDEO)
    sm = StationStateMachine(cfg)
    accepted: list[str] = []
    for f in range(1, 40):
        obs = _bench_obs(cfg, f)
        r = ev.evaluate(obs, obs.timestamp)
        sm.on_evaluation(r, True, obs.timestamp)
        for c in r.checks:
            if c.status in BAD:
                res = ev.apply_operator_action(OperatorAction(
                    action_type=OV, timestamp=obs.timestamp, target_id=c.check_id,
                    reason="I looked at it myself, trust me"), obs.timestamp)
                if res.accepted:
                    accepted.append(c.check_id)
        assert r.decision != DispatchDecision.CLEAR, [c.check_id for c in r.checks if c.status in BAD]
        assert sm.state != StationState.READY
        assert not sm.available_actions(r, obs.timestamp).can_confirm
    assert accepted == []  # nothing on the bench is degraded-but-real evidence


# ------------------------------------------------------------------ 6. reused frame ids


def test_reused_frame_id_with_new_article_is_processed(ride_config):
    st = Station(ride_config)
    st.to_ready()
    o = st.obs()
    st.feed(o)
    changed = o.model_copy(update={"articles": [phone(ride_config, S, conf=0.95)]})  # same frame_id/timestamp
    r = st.feed(changed)
    assert r.articles and r.decision == DispatchDecision.HOLD


def test_reevaluating_identical_observation_does_not_advance_stability(ride_config):
    st = Station(ride_config)
    o = st.obs()
    for k in range(5):
        r = st.feed(o, now=o.timestamp + 0.01 * k)
    gate = check(r, "station.gate.G1")
    assert gate.status == CheckStatus.WARN and gate.stability.consecutive_pass == 1


# ------------------------------------------------------------------ 7. stale confirm


def test_confirm_refused_when_last_evaluation_is_stale(ride_config):
    st = Station(ride_config)
    for _ in range(30):
        st.step()
        if st.result.decision == DispatchDecision.CLEAR and st.sm.state == StationState.CHECKING:
            break
    assert st.sm.state == StationState.CHECKING and st.result.decision == DispatchDecision.CLEAR
    late = st.now + ride_config.system_health.stale_frame_timeout_ms / 1000.0 + 0.5
    acts = st.sm.available_actions(st.result, late)
    assert not acts.can_confirm and "stale" in acts.confirm_disabled_reason
    res, _ = st.sm.on_operator_action(
        OperatorAction(action_type=OperatorActionType.CONFIRM_CLEAR, timestamp=late), st.result, late)
    assert not res.accepted and "stale" in res.message
    assert st.sm.state == StationState.CHECKING
    assert st.confirm().accepted  # fresh: accepted


def test_role_guest_gesture_never_latches(ride_config):
    guest = operator_person(role=PersonRole.GUEST)
    r = Station(ride_config).run(10, operator=False, persons=[guest])
    assert check(r, "operator.visual_check").status == CheckStatus.UNKNOWN
