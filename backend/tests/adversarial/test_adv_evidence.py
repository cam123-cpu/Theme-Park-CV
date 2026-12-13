"""Adversarial: missing / occluded / contradictory / malformed evidence.

Tests prefixed ``test_FIXED_`` were reported as safety defects (``test_DEFECT_``) and are now
fixed; their assertions are unchanged (see the docstring of each for the original repro).
"""

from __future__ import annotations

import math

import pytest

from app.domain.models import (
    ArticleLocation,
    ArticleTrackStatus,
    BeltState,
    CheckStatus,
    DispatchDecision,
    GateState,
    Occupancy,
    OperatorActionType,
    PersonRole,
    Posture,
    RestraintState,
    StationState,
    ZoneType,
)
from tests.adversarial.adv_helpers import CAM, Station, assert_ready_invariant, check, phone
from tests.domain.factories import good_seat, person_with_foot, seat_bbox

S = "C2-R1-S2"
NAN = float("nan")


def zone_point(cfg, ztype=ZoneType.RESTRICTED):
    z = next(z for z in cfg.camera(CAM).zones if z.zone_type == ztype)
    xs, ys = [p[0] for p in z.polygon], [p[1] for p in z.polygon]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def bad_ids(r):
    return {c.check_id for c in r.checks if c.status not in (CheckStatus.PASS, CheckStatus.NOT_APPLICABLE)}


# ---------------------------------------------------------------- operator gesture


def test_missing_operator_gesture_holds_forever(ride_config):
    st = Station(ride_config)
    r = st.run(30, operator=False)
    assert r.decision == DispatchDecision.HOLD
    assert check(r, "operator.visual_check").status == CheckStatus.UNKNOWN
    assert not st.confirm().accepted


def test_gesture_before_loading_complete_does_not_count(ride_config):
    st = Station(ride_config)
    st.run(5, loading_complete=False)  # operator signals while guests are still boarding
    r = st.run(20, operator=False)
    assert check(r, "operator.visual_check").status == CheckStatus.UNKNOWN
    assert r.decision == DispatchDecision.HOLD


@pytest.mark.parametrize("gesture_conf,role", [(0.5, PersonRole.OPERATOR), (NAN, PersonRole.OPERATOR),
                                               (0.99, PersonRole.GUEST), (0.99, PersonRole.UNKNOWN)])
def test_weak_or_wrong_role_gesture_never_latches(ride_config, gesture_conf, role):
    from tests.domain.factories import operator_person
    st = Station(ride_config)
    p = operator_person(conf=gesture_conf, role=role)
    r = st.run(20, operator=False, persons=[p])
    assert check(r, "operator.visual_check").status == CheckStatus.UNKNOWN


# ---------------------------------------------------------------- occlusion


def test_occluded_seat_is_unknown_and_holds(ride_config):
    st = Station(ride_config)
    st.to_ready()
    r = st.step(seats={S: dict(occlusion_fraction=0.6, occluded=True)})
    assert check(r, f"seat.{S}.occupancy").status == CheckStatus.UNKNOWN
    assert r.decision == DispatchDecision.HOLD and st.sm.state == StationState.HOLD
    r = st.step(seats={S: dict(occluded=True, occlusion_fraction=0.0)})  # flag without extent
    assert check(r, f"seat.{S}.occupancy").status == CheckStatus.UNKNOWN


def test_occluded_seat_with_confident_open_bar_is_hold_not_overridable(ride_config):
    st = Station(ride_config)
    st.to_ready()
    r = st.step(seats={S: dict(occlusion_fraction=0.7, occluded=True, restraint=RestraintState.OPEN,
                               restraint_conf=0.9)})
    assert check(r, f"seat.{S}.restraint").status == CheckStatus.HOLD
    res = st.action(OperatorActionType.OVERRIDE, target_id=f"seat.{S}.restraint", reason="looked at it, fine")
    assert not res.accepted
    r = st.run(8, seats={S: dict(occlusion_fraction=0.7, occluded=True, restraint=RestraintState.OPEN,
                                 restraint_conf=0.9)})
    assert r.decision == DispatchDecision.HOLD


# ---------------------------------------------------------------- contradictory evidence


def test_restraint_locked_at_half_confidence_is_unknown(ride_config):
    st = Station(ride_config)
    r = st.run(10, seats={S: dict(restraint=RestraintState.LOCKED, restraint_conf=0.5)})
    assert check(r, f"seat.{S}.restraint").status == CheckStatus.UNKNOWN
    assert r.decision == DispatchDecision.HOLD


def test_FIXED_empty_seat_with_rider_evidence_must_not_clear(ride_config):
    """DEFECT-1 (contradictory evidence resolves to safe).

    occupancy=EMPTY (conf 0.95) while the same SeatObservation carries a rider bbox, a STANDING
    posture (0.95), an OPEN lap bar (0.95) and an UNBUCKLED belt. checks.py treats a confirmed EMPTY
    seat as empty and ignores the rest: posture/belt -> NOT_APPLICABLE, restraint -> advisory WARN
    (non-blocking). Decision CLEAR, station READY, dispatch accepted. Contradictory evidence is
    unknown, and unknown must never equal safe. checks.py's own comment says a blocking posture
    implies a rider, but _posture_check returns NOT_APPLICABLE for `empty` before looking at it.
    """
    st = Station(ride_config)
    st.to_ready()
    contradiction = dict(occupancy=Occupancy.EMPTY, occupancy_conf=0.95, rider_bbox=seat_bbox(ride_config, S),
                         rider_track_id="r-ghost", posture=Posture.STANDING, posture_conf=0.95,
                         restraint=RestraintState.OPEN, restraint_conf=0.95, belt=BeltState.UNBUCKLED, belt_conf=0.9)
    r = st.run(10, empty=(S,), seats={S: contradiction})
    assert r.decision != DispatchDecision.CLEAR, f"CLEAR on contradictory seat evidence; state={st.sm.state}"
    assert st.sm.state != StationState.READY


def test_article_reported_secured_while_rider_still_holds_it_stays_blocking(ride_config):
    """GUEST_SECURED_ITEM claimed, but fresh frames still show the phone in the HAND."""
    st = Station(ride_config)
    st.to_ready()
    r = st.step(articles=[phone(ride_config, S, conf=0.9)])
    assert r.decision == DispatchDecision.HOLD
    tid = r.articles[0].track_id
    assert st.action(OperatorActionType.GUEST_SECURED_ITEM, target_id=tid).accepted
    for _ in range(15):
        r = st.step(articles=[phone(ride_config, S, conf=0.9)])
        assert r.decision != DispatchDecision.CLEAR
        assert_ready_invariant(r, st.sm)
    assert next(t for t in r.articles if t.track_id == tid).status == ArticleTrackStatus.HOLD


# ---------------------------------------------------------------- malformed numbers


@pytest.mark.parametrize("field,value", [
    ("occupancy_conf", NAN), ("occupancy_conf", -0.5), ("restraint_conf", NAN), ("restraint_conf", -1.0),
    ("belt_conf", NAN), ("posture_conf", NAN), ("occlusion_fraction", NAN), ("occlusion_fraction", -1.0),
])
def test_nan_and_negative_seat_confidences_never_pass(ride_config, field, value):
    st = Station(ride_config)
    over = {field: value}
    if field == "occlusion_fraction":
        over["occluded"] = True
    r = st.run(10, seats={S: over})
    assert r.decision == DispatchDecision.HOLD
    assert bad_ids(r) & {f"seat.{S}.{k}" for k in ("occupancy", "restraint", "belt", "posture")}


@pytest.mark.parametrize("value", [NAN, -0.3])
def test_nan_negative_confidence_on_a_violation_still_blocks(ride_config, value):
    st = Station(ride_config)
    st.to_ready()
    r = st.step(seats={S: dict(restraint=RestraintState.OPEN, restraint_conf=value)})
    assert check(r, f"seat.{S}.restraint").status in (CheckStatus.UNKNOWN, CheckStatus.HOLD)
    assert r.decision == DispatchDecision.HOLD and st.sm.state == StationState.HOLD


@pytest.mark.parametrize("gate_state,conf", [(GateState.CLOSED, NAN), (GateState.OPEN, NAN), (GateState.UNKNOWN, 0.99)])
def test_nan_gate_and_train_confidences_block(ride_config, gate_state, conf):
    st = Station(ride_config)
    r = st.run(10, gates={"G1": (gate_state, conf)})
    assert check(r, "station.gate.G1").status in (CheckStatus.UNKNOWN, CheckStatus.HOLD)
    r = st.run(10, train={"confidence": NAN})
    assert check(r, "station.train_alignment").status == CheckStatus.UNKNOWN


def test_nan_lighting_and_occlusion_are_quality_unknown(ride_config):
    st = Station(ride_config)
    r = st.run(8, health={"lighting_score": NAN})
    assert check(r, "camera.sim_overhead.quality").status == CheckStatus.UNKNOWN
    r = st.run(8, health={"global_occlusion": NAN})
    assert check(r, "camera.sim_overhead.quality").status == CheckStatus.UNKNOWN


def test_FIXED_nan_confidence_person_in_restricted_zone_must_not_clear(ride_config):
    """DEFECT-2a (NaN detection is read as "no detection" = safe).

    A guest standing in the dispatch envelope with confidence NaN is skipped by
    restricted_zone_check (pol.meets(NaN, detect_min_conf) is False -> `continue`), so the check is
    PASS and the station stays READY. policies.py promises that NaN "can never be read as safe";
    for detections, not meeting the threshold means "ignored", so a malformed detection is safe.
    """
    st = Station(ride_config)
    st.to_ready()
    x, y = zone_point(ride_config)
    r = st.run(3, persons=[person_with_foot(x, y, conf=NAN, track_id="nan-guest")])
    assert check(r, "station.restricted_zone").status != CheckStatus.PASS
    assert r.decision != DispatchDecision.CLEAR


def test_FIXED_nan_confidence_article_in_hand_must_not_clear(ride_config):
    """DEFECT-2b: a phone in a rider's HAND with confidence NaN never creates a track (CLEAR/READY)."""
    st = Station(ride_config)
    st.to_ready()
    r = st.run(10, articles=[phone(ride_config, S, conf=NAN)])
    assert r.decision != DispatchDecision.CLEAR, "NaN-confidence article ignored; station still CLEAR"


def test_low_but_valid_article_confidence_is_pending_then_hold_and_refuses_dispatch(ride_config):
    st = Station(ride_config)
    st.to_ready()
    r = st.step(articles=[phone(ride_config, S, conf=0.4)])
    assert any(p.startswith("article:") for p in r.pending_warnings)
    assert not st.dispatch().accepted  # pending warning refuses dispatch even though READY persists
    for _ in range(ride_config.loose_articles.thresholds.escalate_after_frames + 1):
        r = st.step(articles=[phone(ride_config, S, conf=0.4)])
    assert r.decision == DispatchDecision.HOLD


# ---------------------------------------------------------------- structural problems


def test_conflicting_duplicate_seat_observations_are_unknown(ride_config):
    st = Station(ride_config)
    st.run(6)
    o = st.obs()
    dup = good_seat(ride_config, S, restraint=RestraintState.OPEN, restraint_conf=0.3)
    o = o.model_copy(update={"seats": [*o.seats, dup]})
    r = st.feed(o)
    for k in ("occupancy", "restraint", "belt", "posture"):
        assert check(r, f"seat.{S}.{k}").status == CheckStatus.UNKNOWN
    assert r.decision == DispatchDecision.HOLD


def test_identical_duplicate_seat_observation_is_harmless(ride_config):
    st = Station(ride_config)
    st.run(6)
    o = st.obs()
    same = next(s for s in o.seats if s.seat_id == S)
    r = st.feed(o.model_copy(update={"seats": [*o.seats, same]}))
    assert check(r, f"seat.{S}.restraint").status == CheckStatus.PASS


def test_observation_missing_all_seats_holds(ride_config):
    st = Station(ride_config)
    st.to_ready()
    o = st.obs()
    r = st.feed(o.model_copy(update={"seats": []}))
    assert r.decision == DispatchDecision.HOLD and st.sm.state == StationState.HOLD
    assert all(check(r, f"seat.{s}.occupancy").status == CheckStatus.UNKNOWN for s in ride_config.seat_ids())


def test_observation_missing_one_seat_and_one_gate_holds(ride_config):
    st = Station(ride_config)
    st.to_ready()
    r = st.step(drop_seats=(S,), drop_gates=("G4",))
    assert check(r, f"seat.{S}.restraint").status == CheckStatus.UNKNOWN
    assert check(r, "station.gate.G4").status == CheckStatus.UNKNOWN
    assert st.sm.state == StationState.HOLD


def test_extra_unknown_seat_id_is_ignored_safely(ride_config):
    st = Station(ride_config)
    o = st.obs()
    ghost = good_seat(ride_config, "C1-R1-S1").model_copy(update={"seat_id": "C9-R9-S9"})
    r = st.feed(o.model_copy(update={"seats": [*o.seats, ghost]}))
    assert not any("C9-R9-S9" in c.check_id for c in r.checks)


def test_all_seats_empty_train_can_clear_with_na_belt_and_posture(ride_config):
    st = Station(ride_config)
    r = st.run(8, empty=tuple(ride_config.seat_ids()))
    assert r.decision == DispatchDecision.CLEAR
    assert check(r, f"seat.{S}.belt").status == CheckStatus.NOT_APPLICABLE
    assert check(r, f"seat.{S}.posture").status == CheckStatus.NOT_APPLICABLE


def test_multiple_faults_fault_dominates_and_all_reasons_ranked(ride_config):
    st = Station(ride_config)
    st.to_ready()
    x, y = zone_point(ride_config)
    r = st.step(seats={S: dict(restraint=RestraintState.OPEN, restraint_conf=0.95)},
                gates={"G3": (GateState.OPEN, 0.95)}, persons=[person_with_foot(x, y)],
                articles=[phone(ride_config, "C1-R1-S1", conf=0.95)],
                health={"model_available": False})
    assert r.decision == DispatchDecision.FAULT
    ids = [b.check_id for b in r.blocking_reasons]
    for want in ("model.health", f"seat.{S}.restraint", "station.gate.G3", "station.restricted_zone",
                 "seat.C1-R1-S1.loose_article"):
        assert want in ids
    assert ids[0] == "model.health"  # system fault ranked first
    assert math.isfinite(r.processing_ms)


def test_ambiguous_article_between_two_riders_holds_every_candidate_seat(ride_config):
    """No shipped scenario produces an ambiguous association; exercise it with the real engine."""
    from app.domain.models import BBox
    a, b = seat_bbox(ride_config, "C2-R1-S1"), seat_bbox(ride_config, "C2-R1-S2")
    cx, y = a.cx, (a.y2 + b.y1) / 2
    between = phone(ride_config, "C2-R1-S1", bbox=BBox(x1=cx - 15, y1=y - 15, x2=cx + 15, y2=y + 15),
                    location=ArticleLocation.LAP, containment=0.5)
    st = Station(ride_config)
    st.to_ready()
    r = st.run(3, articles=[between])
    tr = r.articles[0]
    assert tr.seat_id is None and set(tr.candidate_seats) >= {"C2-R1-S1", "C2-R1-S2"}
    for s in ("C2-R1-S1", "C2-R1-S2"):
        assert check(r, f"seat.{s}.loose_article").status == CheckStatus.HOLD
    assert r.decision == DispatchDecision.HOLD and st.sm.state == StationState.HOLD
    # An operator "removed" claim with the object still there must not clear it.
    assert st.action(OperatorActionType.OPERATOR_REMOVED_ITEM, target_id=tr.track_id).accepted
    r = st.run(12, articles=[between])
    assert r.decision != DispatchDecision.CLEAR
