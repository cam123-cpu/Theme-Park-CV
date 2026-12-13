"""Raw rule tests (ARCHITECTURE §3): pass / hold / unknown branches for every check."""

from __future__ import annotations

import math

import pytest

from app.domain.checks import CheckContext, compute_station_checks, point_in_polygon
from app.domain.models import (
    BeltState,
    CameraStatus,
    CheckStatus,
    EvidenceSource,
    GateState,
    Occupancy,
    PersonRole,
    Posture,
    RestraintState,
    StationCheck,
)
from tests.domain.factories import CAM, make_obs, operator_person, person_with_foot

S = "C2-R1-S2"
P, W, H, U, NA, F = (CheckStatus.PASS, CheckStatus.WARN, CheckStatus.HOLD, CheckStatus.UNKNOWN,
                     CheckStatus.NOT_APPLICABLE, CheckStatus.FAULT)


def raw(cfg, obs, now=None, latched=False, camera=CAM) -> dict[str, StationCheck]:
    ctx = CheckContext(obs, cfg, cfg.camera(camera), obs.timestamp if now is None else now)
    return {c.check_id: c for c in compute_station_checks(ctx, latched, 1, "op-1", 0.9)}


def seat(cfg, kind, now=None, **seat_over):
    return raw(cfg, make_obs(cfg, seats={S: seat_over}), now)[f"seat.{S}.{kind}"]


# ------------------------------------------------------------------ all fields


def test_every_check_has_all_fields_filled(ride_config):
    checks = raw(ride_config, make_obs(ride_config))
    assert len(checks) == 3 + 1 + 6 + 1 + 1 + 12 * 4
    for c in checks.values():
        assert c.explanation and c.recommended_action and c.rule_id.startswith("R-")
        assert c.policy_version == ride_config.policy_version
        assert c.evidence is not None and c.evidence.frame_id == 1
        assert c.status == c.raw_status


def test_all_good_frame_is_raw_pass(ride_config):
    checks = raw(ride_config, make_obs(ride_config), latched=True)
    assert {c.status for c in checks.values()} == {P}


# ------------------------------------------------------------------ occupancy


def test_occupancy_pass_and_low_conf_unknown(ride_config):
    assert seat(ride_config, "occupancy").status == P
    c = seat(ride_config, "occupancy", occupancy_conf=0.5)
    assert c.status == U and "below" in c.explanation


def test_occupancy_unknown_state(ride_config):
    c = seat(ride_config, "occupancy", occupancy=Occupancy.UNKNOWN, occupancy_conf=0.99)
    assert c.status == U and c.blocks_dispatch


@pytest.mark.parametrize("frac", [0.36, 0.9, float("nan")])
def test_occlusion_above_limit_makes_seat_checks_unknown(ride_config, frac):
    checks = raw(ride_config, make_obs(ride_config, seats={S: dict(occlusion_fraction=frac, occluded=True)}))
    for k in ("occupancy", "restraint", "belt", "posture"):
        assert checks[f"seat.{S}.{k}"].status == U, k


def test_occluded_flag_without_fraction_is_unknown(ride_config):
    assert seat(ride_config, "occupancy", occluded=True, occlusion_fraction=0.0).status == U


def test_occlusion_within_limit_still_passes(ride_config):
    assert seat(ride_config, "restraint", occluded=True, occlusion_fraction=0.2).status == P


def test_occluded_open_restraint_still_holds_not_overridable_unknown(ride_config):
    c = seat(ride_config, "restraint", occlusion_fraction=0.8, restraint=RestraintState.OPEN, restraint_conf=0.9)
    assert c.status == H


# ------------------------------------------------------------------ restraint


@pytest.mark.parametrize("state", [RestraintState.CLOSED, RestraintState.LOCKED])
def test_restraint_pass_states(ride_config, state):
    c = seat(ride_config, "restraint", restraint=state, restraint_conf=0.9)
    assert c.status == P and c.confidence == 0.9 and c.source == EvidenceSource.SIMULATED_GROUND_TRUTH


@pytest.mark.parametrize("state", [RestraintState.OPEN, RestraintState.PARTIAL])
def test_restraint_open_partial_holds_critical(ride_config, state):
    c = seat(ride_config, "restraint", restraint=state, restraint_conf=0.94)
    assert c.status == H and c.severity.value == "CRITICAL" and c.blocks_dispatch
    assert c.explanation == f"Lap bar {state.value} on occupied seat {S} (confidence 0.94)"
    assert c.recommended_action == f"Lower and lock the lap bar on {S}, then recheck"
    assert c.rule_id == "R-SEAT-RESTRAINT-01"
    assert c.evidence.bboxes and c.evidence.object_ids == [f"r-{S}"]


def test_restraint_open_low_conf_is_unknown(ride_config):
    assert seat(ride_config, "restraint", restraint=RestraintState.OPEN, restraint_conf=0.4).status == U


@pytest.mark.parametrize("conf", [0.79, 0.0, float("nan")])
def test_restraint_low_confidence_never_pass(ride_config, conf):
    assert seat(ride_config, "restraint", restraint=RestraintState.LOCKED, restraint_conf=conf).status == U


def test_restraint_unknown_state(ride_config):
    assert seat(ride_config, "restraint", restraint=RestraintState.UNKNOWN, restraint_conf=0.99).status == U


def test_restraint_occupancy_unknown_is_unknown(ride_config):
    assert seat(ride_config, "restraint", occupancy_conf=0.3).status == U


def test_restraint_closed_not_in_pass_states_holds(ride_config):
    cfg = ride_config.model_copy(deep=True)
    cfg.seat_policy.restraint_pass_states = [RestraintState.LOCKED]
    assert seat(cfg, "restraint", restraint=RestraintState.CLOSED, restraint_conf=0.95).status == H


@pytest.mark.parametrize("policy,expected,blocks", [("WARN", W, False), ("PASS", P, False), ("HOLD", H, True)])
def test_empty_seat_open_restraint_policy(ride_config, policy, expected, blocks):
    cfg = ride_config.model_copy(deep=True)
    cfg.seat_policy.empty_seat_restraint_policy = policy
    obs = make_obs(cfg, empty={S}, seats={S: dict(restraint=RestraintState.OPEN, restraint_conf=0.9)})
    c = raw(cfg, obs)[f"seat.{S}.restraint"]
    assert c.status == expected and c.blocks_dispatch is blocks


def test_empty_seat_closed_restraint_passes(ride_config):
    c = raw(ride_config, make_obs(ride_config, empty={S}))[f"seat.{S}.restraint"]
    assert c.status == P


# ------------------------------------------------------------------ belt


def test_belt_branches(ride_config):
    assert seat(ride_config, "belt").status == P
    assert seat(ride_config, "belt", belt=BeltState.UNBUCKLED, belt_conf=0.9).status == H
    assert seat(ride_config, "belt", belt=BeltState.NOT_VISIBLE).status == U
    assert seat(ride_config, "belt", belt=BeltState.BUCKLED, belt_conf=0.5).status == U
    assert seat(ride_config, "belt", belt=BeltState.NOT_APPLICABLE).status == U  # required but N/A reported


def test_belt_empty_seat_not_applicable(ride_config):
    c = raw(ride_config, make_obs(ride_config, empty={S}))[f"seat.{S}.belt"]
    assert c.status == NA and not c.blocks_dispatch


def test_belt_not_required(ride_config):
    cfg = ride_config.model_copy(deep=True)
    cfg.seat_policy.belt_required = False
    assert seat(cfg, "belt", belt=BeltState.UNBUCKLED, belt_conf=0.99).status == NA


# ------------------------------------------------------------------ posture


@pytest.mark.parametrize("posture", [Posture.LEANING_OUT, Posture.STANDING, Posture.SLUMPED])
def test_blocking_postures_hold(ride_config, posture):
    assert seat(ride_config, "posture", posture=posture, posture_conf=0.9).status == H


def test_warning_posture_is_non_blocking_warn(ride_config):
    c = seat(ride_config, "posture", posture=Posture.ARMS_RAISED, posture_conf=0.9)
    assert c.status == W and not c.blocks_dispatch


@pytest.mark.parametrize("posture", [Posture.MISSING, Posture.UNKNOWN])
def test_missing_posture_unknown(ride_config, posture):
    assert seat(ride_config, "posture", posture=posture, posture_conf=0.99).status == U


def test_upright_low_conf_unknown_and_empty_na(ride_config):
    assert seat(ride_config, "posture", posture_conf=0.6).status == U
    assert raw(ride_config, make_obs(ride_config, empty={S}))[f"seat.{S}.posture"].status == NA


# ------------------------------------------------------------------ coverage


def test_seat_missing_from_camera_regions_is_unknown(ride_config):
    cfg = ride_config.model_copy(deep=True)
    del cfg.camera(CAM).seat_regions[S]
    checks = raw(cfg, make_obs(ride_config))  # the source still reports the seat
    for k in ("occupancy", "restraint", "belt", "posture"):
        c = checks[f"seat.{S}.{k}"]
        assert c.status == U and "not covered by camera" in c.explanation


def test_video_camera_covers_only_four_seats(ride_config):
    obs = make_obs(ride_config, camera_id="platform_cam_1")
    checks = raw(ride_config, obs, camera="platform_cam_1")
    assert checks["seat.C1-R1-S1.restraint"].status == P
    assert checks["seat.C3-R2-S2.restraint"].status == U
    assert checks["station.gate.G1"].status == U  # no gates on video camera


def test_seat_missing_from_frame_is_unknown(ride_config):
    checks = raw(ride_config, make_obs(ride_config, drop_seats=(S,)))
    assert checks[f"seat.{S}.restraint"].status == U


def test_conflicting_duplicate_seat_observations_unknown(ride_config):
    obs = make_obs(ride_config)
    dup = obs.seats[5].model_copy(update={"restraint": RestraintState.OPEN})
    obs = obs.model_copy(update={"seats": [*obs.seats, dup]})
    assert raw(ride_config, obs)[f"seat.{obs.seats[5].seat_id}.restraint"].status == U


# ------------------------------------------------------------------ gates


@pytest.mark.parametrize("state", [GateState.OPEN, GateState.CLOSING, GateState.OBSTRUCTED])
def test_gate_not_closed_holds(ride_config, state):
    c = raw(ride_config, make_obs(ride_config, gates={"G3": (state, 0.9)}))["station.gate.G3"]
    assert c.status == H and c.severity.value == "CRITICAL" and c.subject_id == "G3"


def test_gate_unknown_missing_lowconf(ride_config):
    assert raw(ride_config, make_obs(ride_config, gates={"G3": (GateState.UNKNOWN, 0.9)}))["station.gate.G3"].status == U
    assert raw(ride_config, make_obs(ride_config, drop_gates=("G3",)))["station.gate.G3"].status == U
    assert raw(ride_config, make_obs(ride_config, gates={"G3": (GateState.CLOSED, 0.5)}))["station.gate.G3"].status == U


def test_duplicate_gate_observation_worst_wins(ride_config):
    from app.domain.models import GateObservation
    obs = make_obs(ride_config)
    bad = GateObservation(gate_id="G1", state=GateState.OPEN, confidence=0.9, source=obs.source)
    obs = obs.model_copy(update={"gates": [*obs.gates, bad]})
    assert raw(ride_config, obs)["station.gate.G1"].status == H


# ------------------------------------------------------------------ restricted zone


@pytest.mark.parametrize("role", [PersonRole.GUEST, PersonRole.OPERATOR, PersonRole.UNKNOWN])
def test_person_foot_in_restricted_zone_holds(ride_config, role):
    obs = make_obs(ride_config, persons=[person_with_foot(1200, 400, role=role)])
    c = raw(ride_config, obs)["station.restricted_zone"]
    assert c.status == H and c.subject_id == "dispatch_envelope" and c.evidence.object_ids == ["p-1"]


def test_restricted_zone_uses_foot_point_not_bbox_overlap(ride_config):
    # Head inside the envelope (y 262-470) but feet on the operator panel below: not an intrusion.
    obs = make_obs(ride_config, persons=[person_with_foot(1200, 560)])
    assert raw(ride_config, obs)["station.restricted_zone"].status == P
    # Foot exactly on the zone boundary counts as inside.
    obs = make_obs(ride_config, persons=[person_with_foot(1168, 470)])
    assert raw(ride_config, obs)["station.restricted_zone"].status == H


def test_restricted_zone_low_conf_person_ignored(ride_config):
    obs = make_obs(ride_config, persons=[person_with_foot(1200, 400, conf=0.1)])
    assert raw(ride_config, obs)["station.restricted_zone"].status == P


def test_point_in_polygon():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon(5, 5, sq) and point_in_polygon(0, 5, sq) and not point_in_polygon(11, 5, sq)


# ------------------------------------------------------------------ train


def test_train_alignment(ride_config):
    assert raw(ride_config, make_obs(ride_config))["station.train_alignment"].status == P
    assert raw(ride_config, make_obs(ride_config, train=dict(aligned=False)))["station.train_alignment"].status == H
    assert raw(ride_config, make_obs(ride_config, train=dict(present=False)))["station.train_alignment"].status == H
    assert raw(ride_config, make_obs(ride_config, train=dict(confidence=0.5)))["station.train_alignment"].status == U


# ------------------------------------------------------------------ operator


def test_operator_visual_check_latched_vs_not(ride_config):
    obs = make_obs(ride_config)
    assert raw(ride_config, obs, latched=True)["operator.visual_check"].status == P
    c = raw(ride_config, obs, latched=False)["operator.visual_check"]
    assert c.status == U and c.explanation == "Operator visual check not observed"


def test_operator_check_not_required(ride_config):
    cfg = ride_config.model_copy(deep=True)
    cfg.station_policy.require_operator_visual_check = False
    assert raw(cfg, make_obs(cfg))["operator.visual_check"].status == NA


# ------------------------------------------------------------------ camera / model


def test_stale_frame_by_later_now_is_fault(ride_config):
    obs = make_obs(ride_config, frame_id=10)
    c = raw(ride_config, obs, now=obs.timestamp + 0.6)[f"camera.{CAM}.freshness"]
    assert c.status == F and c.source == EvidenceSource.SYSTEM_HEALTH and "ms old" in c.explanation
    assert raw(ride_config, obs, now=obs.timestamp + 0.4)[f"camera.{CAM}.freshness"].status == P


@pytest.mark.parametrize("over", [dict(status=CameraStatus.FAILED), dict(status=CameraStatus.STALE),
                                  dict(fps=2.0), dict(fps=float("nan")), dict(camera_id="other")])
def test_camera_failures_fault(ride_config, over):
    assert raw(ride_config, make_obs(ride_config, health=over))[f"camera.{CAM}.freshness"].status == F


def test_future_timestamp_fault(ride_config):
    obs = make_obs(ride_config, frame_id=50)
    assert raw(ride_config, obs, now=obs.timestamp - 5)[f"camera.{CAM}.freshness"].status == F


def test_model_unavailable_fault(ride_config):
    c = raw(ride_config, make_obs(ride_config, health=dict(model_available=False, error="weights missing")))["model.health"]
    assert c.status == F and "weights missing" in c.explanation


@pytest.mark.parametrize("over", [dict(lighting_score=0.2), dict(global_occlusion=0.6),
                                  dict(lighting_score=math.nan)])
def test_lighting_or_global_occlusion_unknown(ride_config, over):
    c = raw(ride_config, make_obs(ride_config, health=over))[f"camera.{CAM}.quality"]
    assert c.status == U and c.source == EvidenceSource.SYSTEM_HEALTH


def test_operator_gesture_requires_operator_role_and_conf(ride_config):
    from app.domain.checks import operator_gesture_seen
    assert operator_gesture_seen(make_obs(ride_config), ride_config) is not None
    obs = make_obs(ride_config, operator=False, persons=[operator_person(role=PersonRole.GUEST)])
    assert operator_gesture_seen(obs, ride_config) is None
    obs = make_obs(ride_config, operator=False, persons=[operator_person(conf=0.5)])
    assert operator_gesture_seen(obs, ride_config) is None
