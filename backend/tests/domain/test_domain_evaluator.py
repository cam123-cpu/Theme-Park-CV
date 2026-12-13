"""Evaluator, stability, ranking and override tests."""

from __future__ import annotations

import pytest

from app.domain.evaluator import FailSafeArticleEngine, StationEvaluator
from app.domain.models import (
    ArticleTrackStatus,
    CheckStatus,
    DispatchDecision,
    EvidenceSource,
    GateState,
    OperatorAction,
    OperatorActionType,
    Posture,
    RestraintState,
    RunMode,
)
from app.domain.stability import CheckStabilizer
from tests.domain.factories import (
    CAM,
    FakeArticleEngine,
    Runner,
    check,
    make_obs,
    new_evaluator,
    override_action,
    person_with_foot,
)

S = "C2-R1-S2"
OPEN = {S: dict(restraint=RestraintState.OPEN, restraint_conf=0.94)}
OCCLUDED = {S: dict(occluded=True, occlusion_fraction=0.8)}
D = DispatchDecision


@pytest.fixture
def rig(ride_config):
    ev, eng = new_evaluator(ride_config)
    return ev, eng, Runner(ev, ride_config)


# ------------------------------------------------------------------ stability


def test_first_pass_frames_are_verifying_then_clear(rig, ride_config):
    ev, _, r = rig
    n = ride_config.stability.pass_stable_frames
    for k in range(1, n):
        res = r.step()
        c = check(res, f"seat.{S}.restraint")
        assert res.decision == D.PENDING
        assert c.status == CheckStatus.WARN and c.blocks_dispatch and c.stability.verifying
        assert c.raw_status == CheckStatus.PASS
        assert c.explanation.startswith(f"Verifying: {k}/{n} stable frames")
    res = r.step()
    assert res.decision == D.CLEAR and not res.blocking_reasons


def test_hold_is_immediate_within_one_frame_from_clear(rig):
    _, _, r = rig
    assert r.settle().decision == D.CLEAR
    res = r.step(seats=OPEN)
    assert res.decision == D.HOLD and res.blocking_reasons[0].check_id == f"seat.{S}.restraint"


def test_recovery_needs_n_consecutive_pass(rig, ride_config):
    _, _, r = rig
    r.settle()
    r.step(seats=OPEN)
    n = ride_config.stability.pass_stable_frames
    for _ in range(n - 1):
        assert r.step().decision == D.PENDING
    r.step(seats=OPEN)  # interruption resets the streak
    for _ in range(n - 1):
        assert r.step().decision == D.PENDING
    assert r.step().decision == D.CLEAR


def test_same_frame_reevaluation_does_not_advance_stability(rig, ride_config):
    ev, _, _ = rig
    obs = make_obs(ride_config, frame_id=1)
    for i in range(20):
        res = ev.evaluate(obs, obs.timestamp + 0.01 * i)
        assert check(res, f"seat.{S}.restraint").stability.consecutive_pass == 1
    assert res.decision == D.PENDING


def test_dead_source_reevaluated_later_becomes_fault(rig, ride_config):
    ev, _, r = rig
    res = r.settle()
    obs = make_obs(ride_config, frame_id=r.frame)
    res = ev.evaluate(obs, obs.timestamp + 0.6)
    assert res.decision == D.FAULT
    assert res.blocking_reasons[0].check_id == f"camera.{CAM}.freshness"
    assert res.blocking_reasons[0].highlight.kind == "camera"


def test_stabilizer_unit():
    st = CheckStabilizer(2)
    assert st.required == 2
    with pytest.raises(ValueError):
        CheckStabilizer(0)


def test_pass_stable_frames_one_passes_immediately(ride_config):
    cfg = ride_config.model_copy(deep=True)
    cfg.stability.pass_stable_frames = 1
    ev, _ = new_evaluator(cfg)
    assert Runner(ev, cfg).step().decision == D.CLEAR


def test_article_engine_checks_bypass_stabilizer(rig):
    _, eng, r = rig
    r.settle()
    eng.add_phone(S)
    res = r.step()
    assert check(res, f"seat.{S}.loose_article").status == CheckStatus.HOLD
    eng.seat_status[S] = CheckStatus.PASS
    eng.tracks.clear()
    res = r.step()
    assert check(res, f"seat.{S}.loose_article").status == CheckStatus.PASS  # engine owns its timing
    assert res.decision == D.CLEAR


# ------------------------------------------------------------------ aggregation


def test_decision_aggregation(rig):
    _, eng, r = rig
    assert r.settle().decision == D.CLEAR
    assert r.step(seats=OCCLUDED).decision == D.HOLD  # UNKNOWN -> HOLD
    r.settle()
    assert r.step(health=dict(model_available=False), seats=OPEN).decision == D.FAULT  # FAULT dominates
    r.settle()
    res = r.settle()
    assert res.decision == D.CLEAR


def test_non_blocking_warn_does_not_block_and_is_pending_warning(rig):
    _, _, r = rig
    r.settle()
    res = r.step(seats={S: dict(posture=Posture.ARMS_RAISED, posture_conf=0.9)})
    assert res.decision == D.CLEAR
    assert f"seat.{S}.posture" in res.pending_warnings


def test_engine_blocking_pending_listed_but_decision_unchanged(rig):
    _, eng, r = rig
    r.settle()
    eng.pending = ["trk-9"]
    res = r.step()
    assert res.decision == D.CLEAR and "article:trk-9" in res.pending_warnings


def test_mis_flagged_engine_check_still_blocks(rig):
    _, eng, r = rig
    r.settle()
    eng.wrong_blocks = True
    eng.seat_status[S] = CheckStatus.HOLD
    res = r.step()
    assert res.decision == D.HOLD and check(res, f"seat.{S}.loose_article").blocks_dispatch


def test_lighting_makes_station_hold(rig):
    _, _, r = rig
    r.settle()
    res = r.step(health=dict(lighting_score=0.1))
    assert res.decision == D.HOLD
    assert check(res, f"camera.{CAM}.quality").status == CheckStatus.UNKNOWN


# ------------------------------------------------------------------ operator latch


def test_operator_latch_persists_and_resets_each_cycle(rig, ride_config):
    ev, _, r = rig
    r.settle()
    res = r.settle(operator=False)  # gesture no longer visible: latch holds
    assert check(res, "operator.visual_check").status == CheckStatus.PASS
    ev.reset_cycle()
    res = r.step(operator=False)
    assert check(res, "operator.visual_check").status == CheckStatus.UNKNOWN
    assert res.decision == D.HOLD


def test_gesture_during_loading_does_not_latch(rig):
    _, _, r = rig
    r.run(3, loading_complete=False)
    res = r.step(operator=False)
    assert check(res, "operator.visual_check").status == CheckStatus.UNKNOWN


def test_loading_incomplete_clears_latch(rig):
    _, _, r = rig
    r.settle()
    r.step(loading_complete=False, operator=False)
    assert check(r.step(operator=False), "operator.visual_check").status == CheckStatus.UNKNOWN


# ------------------------------------------------------------------ article engine


def test_failsafe_engine_never_passes(ride_config):
    ev = StationEvaluator(ride_config, CAM, RunMode.SIMULATOR, article_engine=FailSafeArticleEngine(ride_config, CAM))
    res = Runner(ev, ride_config).run(10)
    assert res.decision == D.HOLD
    assert all(check(res, f"seat.{s}.loose_article").status == CheckStatus.UNKNOWN for s in ride_config.seat_ids())
    assert check(res, "station.platform_objects").status == CheckStatus.UNKNOWN


def test_engine_import_failure_falls_back(ride_config):
    def factory(cfg, cam):
        raise ImportError("no engine")
    ev = StationEvaluator(ride_config, CAM, RunMode.SIMULATOR, engine_factory=factory)
    res = Runner(ev, ride_config).run(6)
    assert res.decision == D.HOLD and isinstance(ev.engine, FailSafeArticleEngine)


def test_engine_exception_fails_safe(rig):
    _, eng, r = rig
    r.settle()
    eng.raise_on_update = True
    res = r.step()
    assert res.decision == D.HOLD
    assert "engine error" in check(res, f"seat.{S}.loose_article").explanation


def test_engine_missing_check_is_unknown(rig):
    _, eng, r = rig
    eng.omit = {f"seat.{S}.loose_article", "station.platform_objects"}
    res = r.settle()
    assert check(res, f"seat.{S}.loose_article").status == CheckStatus.UNKNOWN
    assert check(res, "station.platform_objects").status == CheckStatus.UNKNOWN


def test_engine_pass_for_uncovered_seat_forced_unknown(ride_config):
    cfg = ride_config.model_copy(deep=True)
    del cfg.camera(CAM).seat_regions[S]
    ev, eng = new_evaluator(cfg)
    obs = make_obs(ride_config)
    res = ev.evaluate(obs, obs.timestamp)
    assert check(res, f"seat.{S}.loose_article").status == CheckStatus.UNKNOWN
    seat = next(v for v in res.seats if v.seat_id == S)
    assert seat.summary == "Not covered by camera" and seat.status == CheckStatus.UNKNOWN


def test_engine_update_once_per_frame(rig, ride_config):
    ev, eng, _ = rig
    obs = make_obs(ride_config, frame_id=7)
    for i in range(3):
        ev.evaluate(obs, obs.timestamp + i * 0.05)
    assert eng.update_calls == [7]


def test_article_actions_routed_to_engine(rig):
    ev, eng, _ = rig
    a = OperatorAction(action_type=OperatorActionType.GUEST_SECURED_ITEM, target_id="art-1", timestamp=0)
    assert ev.apply_operator_action(a, 0).accepted and eng.actions == [a]
    fd = OperatorAction(action_type=OperatorActionType.FALSE_DETECTION_CONFIRMED, target_id="art-1", timestamp=0)
    assert not ev.apply_operator_action(fd, 0).accepted


def test_non_evaluator_actions_rejected(rig):
    ev, _, _ = rig
    a = OperatorAction(action_type=OperatorActionType.DISPATCH, timestamp=0)
    res = ev.apply_operator_action(a, 0)
    assert not res.accepted and "state machine" in res.message


def test_article_transitions_drained(rig):
    from app.domain.models import ArticleLocation, ArticleTransition, SecuredState
    _, eng, r = rig
    tr = ArticleTransition(t=0.1, frame_id=1, from_state=None, to_state=SecuredState.UNSECURED, from_location=None,
                           to_location=ArticleLocation.HAND, from_status=None, to_status=ArticleTrackStatus.HOLD,
                           reason="new track")
    eng.transitions = [("art-1", tr)]
    assert r.step().article_transitions == [("art-1", tr)]
    assert r.step().article_transitions == []


# ------------------------------------------------------------------ ranking


def test_ranking_order(rig, ride_config):
    _, eng, r = rig
    r.settle()
    eng.add_phone("C1-R1-S1")
    res = r.step(
        seats={"C3-R2-S2": dict(restraint=RestraintState.OPEN, restraint_conf=0.9),
               "C1-R2-S1": dict(restraint=RestraintState.OPEN, restraint_conf=0.9),
               "C1-R1-S2": dict(posture=Posture.STANDING, posture_conf=0.9),
               "C2-R2-S1": dict(belt="UNBUCKLED", belt_conf=0.9),
               "C3-R1-S1": dict(occluded=True, occlusion_fraction=0.9)},
        gates={"G4": (GateState.OBSTRUCTED, 0.9)},
        persons=[person_with_foot(1200, 400)],
        health=dict(lighting_score=0.1),
    )
    ids = [b.check_id for b in res.blocking_reasons]
    expected_prefix = [
        "station.restricted_zone", "station.gate.G4",
        "seat.C1-R2-S1.restraint", "seat.C3-R2-S2.restraint",
        "seat.C2-R2-S1.belt", "seat.C1-R1-S2.posture", "seat.C1-R1-S1.loose_article",
    ]
    assert ids[: len(expected_prefix)] == expected_prefix
    # The dark frame is not usable evidence (C1): every PASS streak restarts, so the
    # stabilising (verifying WARN) checks rank after the camera-quality UNKNOWN that caused it.
    hard = [b.check_id for b in res.blocking_reasons if b.status != CheckStatus.WARN]
    assert hard[-1] == f"camera.{CAM}.quality"
    assert [b.rank for b in res.blocking_reasons] == list(range(1, len(ids) + 1))
    titles = {b.check_id: b.title for b in res.blocking_reasons}
    assert titles["seat.C1-R2-S1.restraint"] == "Lap bar open — C1-R2-S1"
    assert titles["station.gate.G4"] == "Gate obstructed — G4"
    assert titles["seat.C1-R1-S1.loose_article"] == "Unsecured phone — C1-R1-S1"
    hl = {b.check_id: b.highlight for b in res.blocking_reasons}
    assert hl["station.gate.G4"].kind == "gate" and hl["station.gate.G4"].ids == ["G4"]
    assert hl["station.restricted_zone"].kind == "zone" and hl["station.restricted_zone"].ids == ["dispatch_envelope"]
    assert hl["seat.C1-R1-S1.loose_article"].kind == "article" and hl["seat.C1-R1-S1.loose_article"].ids == ["art-1"]
    assert hl["seat.C1-R2-S1.restraint"].kind == "seat"


def test_fault_ranks_first_and_verifying_last(rig):
    _, _, r = rig
    r.settle()
    r.step(seats=OPEN)
    res = r.step(health=dict(model_available=False))
    assert res.blocking_reasons[0].check_id == "model.health"
    assert res.blocking_reasons[0].title == "Detection model unavailable"
    res = r.step()
    assert res.decision == D.PENDING
    assert res.blocking_reasons[-1].status == CheckStatus.WARN


def test_operator_check_ranks_after_unknowns(rig):
    ev, _, r = rig
    ev.reset_cycle()
    res = r.step(operator=False, seats=OCCLUDED)
    ids = [b.check_id for b in res.blocking_reasons if b.status != CheckStatus.WARN]
    assert ids.index(f"seat.{S}.occupancy") < ids.index("operator.visual_check")
    assert next(b for b in res.blocking_reasons if b.check_id == "operator.visual_check").highlight.kind == "operator"


# ------------------------------------------------------------------ seat views / transitions


def test_seat_view_summaries(rig, ride_config):
    _, _, r = rig
    res = r.step()
    assert next(v for v in res.seats if v.seat_id == S).summary == "Verifying 1/5"
    r.settle()
    res = r.step(seats=OPEN)
    v = next(v for v in res.seats if v.seat_id == S)
    assert v.summary == "Lap bar OPEN" and v.status == CheckStatus.HOLD and v.car == 2 and v.row == 1 and v.seat == 2
    assert next(v for v in res.seats if v.seat_id == "C1-R1-S1").summary == "Verified"
    res = r.settle(empty={S}, seats=OPEN)
    v = next(v for v in res.seats if v.seat_id == S)
    assert v.summary == "Empty — restraint open (warning)" and v.status == CheckStatus.WARN
    assert res.decision == D.CLEAR


def test_seat_view_confidence_is_min(rig):
    _, _, r = rig
    res = r.step(seats={S: dict(belt_conf=0.81)})
    assert next(v for v in res.seats if v.seat_id == S).confidence == pytest.approx(0.81)


def test_check_transitions_only_on_change(rig):
    _, _, r = rig
    first = r.step()
    assert all(t.from_status is None for t in first.check_transitions)
    r.settle()
    assert r.step().check_transitions == []
    res = r.step(seats=OPEN)
    assert [(t.check_id, t.from_status, t.to_status) for t in res.check_transitions] == [
        (f"seat.{S}.restraint", CheckStatus.PASS, CheckStatus.HOLD)]


def test_blocks_dispatch_flip_is_a_transition(rig):
    """D1 (fuzz I4): an advisory WARN (ARMS_RAISED) that becomes a verifying WARN when the rider
    lowers the arms flips the decision CLEAR -> PENDING; that must carry a CheckTransition."""
    _, _, r = rig
    r.settle()
    cid = f"seat.{S}.posture"
    res = r.step(seats={S: dict(posture=Posture.ARMS_RAISED, posture_conf=0.9)})
    assert res.decision == D.CLEAR
    assert [(t.check_id, t.to_status) for t in res.check_transitions] == [(cid, CheckStatus.WARN)]
    res = r.step()  # upright again: raw PASS after a non-PASS -> verifying (blocking) WARN
    c = check(res, cid)
    assert c.status == CheckStatus.WARN and c.blocks_dispatch
    assert res.decision == D.PENDING
    assert [(t.check_id, t.from_status, t.to_status) for t in res.check_transitions] == [
        (cid, CheckStatus.WARN, CheckStatus.WARN)]
    assert r.step().check_transitions == []  # still verifying WARN: no change, no transition


def test_reset_clears_temporal_state(rig):
    ev, _, r = rig
    r.settle()
    ev.reset()
    r.frame = 0
    res = r.step()
    assert res.decision == D.PENDING
    assert all(t.from_status is None for t in res.check_transitions)


# ------------------------------------------------------------------ override


def test_override_unknown_check_shows_operator_confirmed_pass(rig):
    ev, _, r = rig
    r.settle()
    cid = f"seat.{S}.restraint"
    r.step(seats=OCCLUDED)
    res = ev.apply_operator_action(override_action(cid, "Checked lap bar by hand"), 1.0)
    assert res.accepted, res.message
    out = r.step(seats=OCCLUDED)
    c = check(out, cid)
    assert c.status == CheckStatus.PASS and c.raw_status == CheckStatus.UNKNOWN
    assert c.source == EvidenceSource.OPERATOR_CONFIRMED
    assert c.evidence.note == "OVERRIDE: Checked lap bar by hand"
    assert cid not in [b.check_id for b in out.blocking_reasons]


def test_override_rejected_for_hold_fault_short_reason_and_unknown_target(rig):
    ev, _, r = rig
    r.step(seats=OPEN, health=dict(model_available=False))
    for target, reason, frag in [
        (f"seat.{S}.restraint", "Long enough reason", "only UNKNOWN"),
        ("model.health", "Long enough reason", "system-health"),
        (f"seat.{S}.restraint", "short", "at least 8"),
        (f"seat.{S}.restraint", None, "at least 8"),
        ("seat.NOPE.restraint", "Long enough reason", "unknown check"),
        (None, "Long enough reason", "no check"),
    ]:
        res = ev.apply_operator_action(override_action(target, reason), 0)
        assert not res.accepted and frag in res.message, (target, res.message)


def test_override_cleared_when_raw_becomes_hold(rig):
    ev, _, r = rig
    cid = f"seat.{S}.restraint"
    r.step(seats=OCCLUDED)
    assert ev.apply_operator_action(override_action(cid), 0).accepted
    assert check(r.step(seats=OPEN), cid).status == CheckStatus.HOLD
    assert check(r.step(seats=OCCLUDED), cid).status == CheckStatus.UNKNOWN  # override gone


def test_override_cleared_on_reset_cycle(rig):
    ev, _, r = rig
    cid = f"seat.{S}.restraint"
    r.step(seats=OCCLUDED)
    ev.apply_operator_action(override_action(cid), 0)
    ev.reset_cycle()
    assert check(r.step(seats=OCCLUDED), cid).status == CheckStatus.UNKNOWN


def test_override_cannot_target_verifying_warn(rig):
    ev, _, r = rig
    r.step()
    res = ev.apply_operator_action(override_action(f"seat.{S}.restraint"), 0)
    assert not res.accepted


def test_unknown_camera_rejected(ride_config):
    with pytest.raises(KeyError):
        StationEvaluator(ride_config, "nope", RunMode.SIMULATOR, article_engine=FakeArticleEngine(ride_config))


def test_track_status_enum_used(rig):
    _, eng, r = rig
    eng.add_phone(S, ArticleTrackStatus.PENDING_WARNING)
    res = r.settle()
    assert res.articles and res.articles[0].track_id == "art-1"
    assert next(v for v in res.seats if v.seat_id == S).articles == ["art-1"]


def test_integration_with_real_loose_article_engine(ride_config):
    pytest.importorskip("app.loose_articles.engine")
    from app.domain.models import ArticleClass, ArticleLocation, ArticleObservation, BBox
    ev = StationEvaluator(ride_config, CAM, RunMode.SIMULATOR)
    assert not isinstance(ev.engine, FailSafeArticleEngine)
    r = Runner(ev, ride_config)
    assert r.settle().decision == D.CLEAR
    obs = make_obs(ride_config, r.frame + 1)
    phone = ArticleObservation(observation_id="a1", track_hint="obj1", article_class=ArticleClass.PHONE,
                               raw_label="phone", raw_confidence=0.9, confidence=0.9,
                               bbox=BBox(x1=540, y1=400, x2=560, y2=420), observed_location=ArticleLocation.HAND,
                               containment_conf=0.9, source=obs.source)
    res = ev.evaluate(obs.model_copy(update={"articles": [phone]}), obs.timestamp)
    assert res.decision == D.HOLD
    assert res.blocking_reasons[0].check_id == f"seat.{S}.loose_article"
    assert res.blocking_reasons[0].highlight.kind == "article"
