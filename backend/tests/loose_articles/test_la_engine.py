import pytest
from la_helpers import CAM, Runner, art, box_at, config_with, seat_obs, seat_rect

from app.domain.models import (
    ArticleClass,
    ArticleLocation,
    ArticleTrackStatus,
    CheckScope,
    CheckStatus,
    EvidenceSource,
    OperatorAction,
    OperatorActionType,
    SecuredState,
    Severity,
)
from app.loose_articles import LooseArticleEngineImpl
from app.loose_articles.tracker import TRANSITION_HISTORY_CAP

L = ArticleLocation
S = ArticleTrackStatus
SEAT = "C2-R1-S2"  # polygon x 490-620, y 375-455


def phone_in_hand(conf=0.93, cid="phone1", **kw):
    return art(cid, ArticleClass.PHONE, box_at(600, 445), conf=conf, loc=L.HAND, cconf=0.9, **kw)


def phone_on_lap(conf=0.93, cid="phone1"):
    return art(cid, ArticleClass.PHONE, box_at(555, 415), conf=conf, loc=L.LAP, cconf=0.9)


def phone_in_bin(conf=0.92, cid="phone1"):
    return art(cid, ArticleClass.PHONE, box_at(555, 680), conf=conf, loc=L.STORAGE_BIN, cconf=0.9)


def phone_on_platform(conf=0.9, cid="phone1"):
    return art(cid, ArticleClass.PHONE, box_at(555, 560), conf=conf)


def phone_restricted(conf=0.9, cid="phone1"):
    return art(cid, ArticleClass.PHONE, box_at(1220, 360), conf=conf)


def act(kind, target, reason=None, t=99.0):
    return OperatorAction(action_type=kind, target_id=target, reason=reason, timestamp=t)


@pytest.fixture
def run(ride_config):
    return Runner(ride_config)


# ----------------------------------------------------------------------------- basics


def test_engine_satisfies_protocol_surface(ride_config):
    eng = LooseArticleEngineImpl(ride_config, CAM)
    for name in ("update", "checks", "drain_transitions", "apply_operator_action", "blocking_pending"):
        assert callable(getattr(eng, name))
    with pytest.raises(KeyError):
        LooseArticleEngineImpl(ride_config, "no_such_camera")


def test_empty_frame_all_checks_pass(run, ride_config):
    run.step([])
    assert run.tracks == []
    assert len(run.checks) == len(ride_config.seat_ids()) + 1
    for sid in ride_config.seat_ids():
        c = run.seat(sid)
        assert c.status == CheckStatus.PASS
        assert c.explanation == "No loose articles associated"
        assert c.kind == "loose_article" and c.scope == CheckScope.SEAT and c.subject_id == sid
        assert not c.blocks_dispatch
    p = run.platform
    assert p.status == CheckStatus.PASS and p.scope == CheckScope.STATION and p.kind == "platform_objects"


def test_below_detect_min_conf_is_ignored(run):
    run.step([phone_in_hand(conf=0.2)])
    assert run.tracks == []
    assert run.seat(SEAT).status == CheckStatus.PASS


def test_high_confidence_unsecured_holds_immediately_with_full_check_fields(run, ride_config):
    run.step([phone_in_hand(conf=0.93)])
    tr = run.track()
    assert tr.status == S.HOLD and tr.blocks_dispatch
    assert tr.secured_state == SecuredState.UNSECURED and tr.location == L.HAND
    assert tr.seat_id == SEAT and (tr.car, tr.row) == (2, 1)
    assert tr.rider_track_id == f"rider-{SEAT}"
    assert tr.source_object_id == "phone1"
    assert tr.persistence_frames == 1 and tr.first_seen == tr.last_seen
    c = run.seat(SEAT)
    assert c.status == CheckStatus.HOLD == c.raw_status
    assert c.blocks_dispatch
    assert c.severity == Severity.CRITICAL
    assert c.rule_id == "R-LA-UNSECURED-01"
    assert c.policy_version == ride_config.policy_version
    assert c.source == EvidenceSource.SIMULATED_GROUND_TRUTH
    assert c.confidence == pytest.approx(0.93)
    assert c.explanation.startswith(
        "Unsecured phone associated with C2-R1-S2 (in hand, confidence 0.93) — launch_coaster policy forbids loose phones"
    )
    assert "Secure in storage bin" in c.recommended_action
    assert c.evidence.object_ids == [tr.track_id]
    assert len(c.evidence.bboxes) == 1 and c.evidence.frame_id == 1
    assert run.seat("C2-R1-S1").status == CheckStatus.PASS
    assert run.platform.status == CheckStatus.PASS
    assert run.engine.blocking_pending() == []


def test_low_confidence_single_frame_is_pending_warning_not_hold(run):
    run.step([phone_in_hand(conf=0.5)])
    tr = run.track()
    assert tr.status == S.PENDING_WARNING
    assert not tr.blocks_dispatch
    assert tr.needs_human_confirmation
    c = run.seat(SEAT)
    assert c.status == CheckStatus.WARN and not c.blocks_dispatch
    assert c.rule_id == "R-LA-PENDING-01"
    assert run.engine.blocking_pending() == [tr.track_id]


def test_persistent_medium_confidence_escalates_after_n_frames(run, ride_config):
    n = ride_config.loose_articles.thresholds.escalate_after_frames
    for i in range(1, n):
        run.step([phone_in_hand(conf=0.55)])
        assert run.track().status == S.PENDING_WARNING, f"frame {i}"
    run.step([phone_in_hand(conf=0.55)])
    tr = run.track()
    assert tr.status == S.HOLD
    assert tr.policy_rule == "R-LA-ESCALATE-01"
    assert "escalated" in tr.explanation
    assert run.seat(SEAT).status == CheckStatus.HOLD
    assert run.engine.blocking_pending() == []


def test_pending_warning_cleared_only_after_stable_usable_frames(run, ride_config):
    # H2: a blocking pending warning no longer expires after track_max_missed_frames; it is
    # withdrawn only after clear_stable_frames usable frames in which the seat was visible.
    run.step([phone_in_hand(conf=0.4)])
    tid = run.track().track_id
    t = ride_config.loose_articles.thresholds
    run.step([], n=t.clear_stable_frames - 1)
    assert run.engine.blocking_pending() == [tid]  # still pending, never expired
    assert run.track().stable_clear_frames == t.clear_stable_frames - 1
    run.step([])
    assert run.engine.blocking_pending() == []
    tr = run.track()
    assert tr.status == S.CLEARED and tr.secured_state == SecuredState.NOT_PRESENT


def test_missed_frames_decay_escalation_counter(run, ride_config):
    # H2: a miss ages the escalation window instead of resetting it: seen, seen, miss, seen
    # reaches escalate_after_frames (3) violations within the window and escalates.
    run.step([phone_in_hand(conf=0.5)], n=2)
    run.step([])
    assert run.track().status == S.PENDING_WARNING
    run.step([phone_in_hand(conf=0.5)])
    assert run.track().status == S.HOLD


# ----------------------------------------------------------------------------- clearing


def test_clearing_requires_n_distinct_fresh_frames(run, ride_config):
    n = ride_config.loose_articles.thresholds.clear_stable_frames
    run.step([phone_in_hand()])
    assert run.track().status == S.HOLD
    for k in range(1, n):
        run.step([])
        tr = run.track()
        assert tr.status == S.RECHECK and tr.blocks_dispatch
        assert tr.stable_clear_frames == k
        c = run.seat(SEAT)
        assert c.status == CheckStatus.WARN and c.blocks_dispatch
        assert c.stability.verifying and c.stability.consecutive_pass == k and c.stability.required == n
        assert c.rule_id == "R-LA-RECHECK-01"
    run.step([])
    tr = run.track()
    assert tr.status == S.CLEARED and not tr.blocks_dispatch
    assert tr.secured_state == SecuredState.NOT_PRESENT
    assert run.seat(SEAT).status == CheckStatus.PASS


def test_reevaluating_same_frame_does_not_advance_clear_count(run):
    run.step([phone_in_hand()])
    run.step([])
    assert run.track().stable_clear_frames == 1
    for _ in range(20):
        run.reevaluate()
    assert run.track().stable_clear_frames == 1
    assert run.track().status == S.RECHECK
    assert run.engine.drain_transitions()  # earlier transitions still there, none duplicated
    run.reevaluate()
    assert run.engine.drain_transitions() == []


def test_reevaluating_same_frame_does_not_escalate(run):
    run.step([phone_in_hand(conf=0.5)])
    for _ in range(10):
        run.reevaluate()
    assert run.track().status == S.PENDING_WARNING
    assert run.track().persistence_frames == 1


def test_phone_hand_to_bin_unsecured_to_secured_then_recheck_to_cleared(run, ride_config):
    n = ride_config.loose_articles.thresholds.clear_stable_frames
    run.step([phone_in_hand()])
    run.engine.drain_transitions()
    run.step([phone_in_bin()])
    tr = run.track()
    assert tr.secured_state == SecuredState.SECURED and tr.location == L.STORAGE_BIN
    assert tr.status == S.RECHECK and tr.stable_clear_frames == 1
    # the seat that was held keeps showing the verification, not a premature PASS
    c = run.seat(SEAT)
    assert c.status == CheckStatus.WARN and c.blocks_dispatch and c.stability.verifying
    run.step([phone_in_bin()], n=n - 1)
    tr = run.track()
    assert tr.status == S.CLEARED and tr.secured_state == SecuredState.SECURED
    assert run.seat(SEAT).status == CheckStatus.PASS
    trans = [t for _, t in run.engine.drain_transitions()]
    assert (trans[0].from_state, trans[0].to_state) == (SecuredState.UNSECURED, SecuredState.SECURED)
    assert (trans[0].from_location, trans[0].to_location) == (L.HAND, L.STORAGE_BIN)
    assert (trans[0].from_status, trans[0].to_status) == (S.HOLD, S.RECHECK)
    assert (trans[-1].from_status, trans[-1].to_status) == (S.RECHECK, S.CLEARED)
    # full history kept on the track, starting with the first detection
    hist = tr.history
    assert hist[0].from_status is None and hist[0].to_status == S.HOLD
    assert hist[-1].to_status == S.CLEARED


def test_a_flickering_object_keeps_a_short_history_and_loses_no_step(run):
    """Seen, gone, seen, gone...: the live record stays small, the event log gets every step, the count stays right."""
    logged = []
    for _ in range(40):
        run.step([phone_in_hand()])
        run.step([])
        logged += [t for _, t in run.engine.drain_transitions()]
    tr = run.track()
    assert len(logged) > 60
    assert len(tr.history) == TRANSITION_HISTORY_CAP
    assert tr.history == logged[-TRANSITION_HISTORY_CAP:]  # the newest ones
    assert len(tr.model_dump_json()) < 12_000
    assert run.engine.apply_operator_action(
        act(OperatorActionType.FALSE_DETECTION_CONFIRMED, tr.track_id, "reflection on lap bar, no phone"), 1.0
    ).accepted
    assert f"{len(logged)} transitions" in run.engine.tracks()[0].explanation


def test_location_transitions_hand_lap_bin_recorded(run):
    run.step([phone_in_hand()])
    run.step([phone_on_lap()])
    assert run.track().status == S.HOLD
    run.step([phone_in_bin()])
    locs = [(t.from_location, t.to_location) for t in run.track().history]
    assert locs == [(None, L.HAND), (L.HAND, L.LAP), (L.LAP, L.STORAGE_BIN)]
    tids = {tid for tid, _ in run.engine.drain_transitions()}
    assert tids == {run.track().track_id}


def test_seat_to_platform_to_restricted_zone(run):
    run.step([phone_in_hand()])
    run.step([phone_on_platform()])
    tr = run.track()
    assert tr.status == S.HOLD and tr.location == L.PLATFORM and tr.seat_id is None
    assert run.platform.status == CheckStatus.HOLD and run.platform.blocks_dispatch
    assert run.platform.evidence.object_ids == [tr.track_id]
    assert run.seat(SEAT).status == CheckStatus.PASS
    run.step([phone_restricted()])
    tr = run.track()
    assert tr.location == L.RESTRICTED_ZONE and tr.status == S.HOLD
    assert run.platform.rule_id == "R-LA-RESTRICTED-01"
    assert "Clear restricted zone object before dispatch" in run.platform.recommended_action
    locs = [t.to_location for t in tr.history]
    assert locs == [L.HAND, L.PLATFORM, L.RESTRICTED_ZONE]


def test_recheck_contradicted_by_fresh_evidence_returns_to_hold(run):
    run.step([phone_in_hand()])
    run.step([phone_in_bin()], n=3)
    assert run.track().status == S.RECHECK
    run.step([phone_in_hand()])
    tr = run.track()
    assert tr.status == S.HOLD and tr.stable_clear_frames == 0
    assert "contradicts" in tr.explanation


def test_tracks_never_expire_while_blocking(run, ride_config):
    cfg = config_with(ride_config, thresholds={"clear_stable_frames": 20, "track_max_missed_frames": 2})
    r = Runner(cfg)
    r.step([phone_in_hand()])
    r.step([], n=10)
    assert len(r.tracks) == 1 and r.track().status == S.RECHECK


# ----------------------------------------------------------------------------- operator actions


def test_operator_removed_flow(run, ride_config):
    n = ride_config.loose_articles.thresholds.clear_stable_frames
    run.step([phone_in_hand()])
    tid = run.track().track_id
    res = run.engine.apply_operator_action(act(OperatorActionType.OPERATOR_REMOVED_ITEM, tid), 1.0)
    assert res.accepted
    tr = run.engine.tracks()[0]
    assert tr.status == S.RECHECK and tr.operator_resolution == OperatorActionType.OPERATOR_REMOVED_ITEM
    assert tr.blocks_dispatch
    trans = run.engine.drain_transitions()
    assert trans[-1][1].to_status == S.RECHECK and "OPERATOR_REMOVED_ITEM" in trans[-1][1].reason
    run.step([], n=n - 1)
    assert run.track().status == S.RECHECK
    run.step([])
    tr = run.track()
    assert tr.status == S.CLEARED and tr.secured_state == SecuredState.OPERATOR_REMOVED
    assert "visually confirmed" in tr.explanation


def test_operator_removed_requires_object_no_longer_at_seat(run):
    run.step([phone_in_hand()])
    tid = run.track().track_id
    run.engine.apply_operator_action(act(OperatorActionType.OPERATOR_REMOVED_ITEM, tid), 1.0)
    pouch = art("phone1", ArticleClass.PHONE, box_at(555, 415), loc=L.ZIPPERED_POUCH, cconf=0.9)
    run.step([pouch], n=12)
    tr = run.track()
    assert tr.status == S.RECHECK and tr.stable_clear_frames == 0
    assert "still associated with C2-R1-S2" in tr.explanation


def test_operator_removed_but_still_in_hand_goes_back_to_hold(run):
    run.step([phone_in_hand()])
    tid = run.track().track_id
    run.engine.apply_operator_action(act(OperatorActionType.OPERATOR_REMOVED_ITEM, tid), 1.0)
    run.step([phone_in_hand()])
    assert run.track().status == S.HOLD
    assert run.track().operator_resolution == OperatorActionType.OPERATOR_REMOVED_ITEM  # audit retained


def test_guest_secured_flow_requires_secured_in_approved_location(run, ride_config):
    n = ride_config.loose_articles.thresholds.clear_stable_frames
    run.step([phone_in_hand()])
    tid = run.track().track_id
    assert run.engine.apply_operator_action(act(OperatorActionType.GUEST_SECURED_ITEM, tid), 1.0).accepted
    pouch = art("phone1", ArticleClass.PHONE, box_at(555, 415), loc=L.ZIPPERED_POUCH, cconf=0.9)
    run.step([pouch], n=n - 1)
    assert run.track().status == S.RECHECK
    assert run.seat(SEAT).status == CheckStatus.WARN and run.seat(SEAT).blocks_dispatch
    run.step([pouch])
    tr = run.track()
    assert tr.status == S.CLEARED and tr.secured_state == SecuredState.SECURED
    assert tr.operator_resolution == OperatorActionType.GUEST_SECURED_ITEM
    assert run.seat(SEAT).status == CheckStatus.PASS


def test_guest_secured_but_item_vanished_does_not_clear(run):
    run.step([phone_in_hand()])
    tid = run.track().track_id
    run.engine.apply_operator_action(act(OperatorActionType.GUEST_SECURED_ITEM, tid), 1.0)
    run.step([], n=15)
    tr = run.track()
    assert tr.status == S.RECHECK and tr.stable_clear_frames == 0
    assert tr.needs_human_confirmation
    # operator can switch to "removed", which accepts absence as confirmation
    assert run.engine.apply_operator_action(act(OperatorActionType.OPERATOR_REMOVED_ITEM, tid), 2.0).accepted
    run.step([], n=8)
    assert run.track().status == S.CLEARED


def test_operator_action_on_pending_warning_starts_recheck(run):
    run.step([phone_in_hand(conf=0.5)])
    tid = run.track().track_id
    assert run.engine.apply_operator_action(act(OperatorActionType.OPERATOR_REMOVED_ITEM, tid), 1.0).accepted
    assert run.engine.blocking_pending() == []
    run.step([])
    assert run.seat(SEAT).status == CheckStatus.WARN and run.seat(SEAT).blocks_dispatch


def test_false_detection_requires_reason(run):
    run.step([phone_in_hand()])
    tid = run.track().track_id
    for reason in (None, "", "   ", "glare"):
        res = run.engine.apply_operator_action(
            act(OperatorActionType.FALSE_DETECTION_CONFIRMED, tid, reason), 1.0
        )
        assert not res.accepted
        assert "reason" in res.message
    assert run.engine.tracks()[0].status == S.HOLD


def test_false_detection_clears_preserves_history_and_suppresses(run):
    run.step([phone_in_hand()], n=3)
    tid = run.track().track_id
    hist_before = list(run.track().history)
    conf_before = list(run.track().confidence_history)
    res = run.engine.apply_operator_action(
        act(OperatorActionType.FALSE_DETECTION_CONFIRMED, tid, "reflection on lap bar, no phone"), 1.0
    )
    assert res.accepted
    tr = run.engine.tracks()[0]
    assert tr.status == S.CLEARED and not tr.blocks_dispatch
    assert tr.source == EvidenceSource.OPERATOR_CONFIRMED
    assert tr.operator_resolution == OperatorActionType.FALSE_DETECTION_CONFIRMED
    assert tr.history[: len(hist_before)] == hist_before
    assert len(tr.history) == len(hist_before) + 1
    assert tr.confidence_history == conf_before
    assert "original evidence retained" in tr.explanation
    # further detections of the same object remain suppressed but counted
    run.step([phone_in_hand()], n=4)
    tr = run.track()
    assert tr.status == S.CLEARED
    assert "4 further detections suppressed" in tr.explanation
    assert len(tr.confidence_history) == 7
    c = run.seat(SEAT)
    assert c.status == CheckStatus.PASS
    assert c.source == EvidenceSource.OPERATOR_CONFIRMED
    assert c.rule_id == "R-LA-FALSE-01"
    # second confirmation rejected, secured/removed on a suppressed track rejected
    assert not run.engine.apply_operator_action(
        act(OperatorActionType.FALSE_DETECTION_CONFIRMED, tid, "again a reflection"), 2.0
    ).accepted
    assert not run.engine.apply_operator_action(act(OperatorActionType.GUEST_SECURED_ITEM, tid), 2.0).accepted


def test_suppressed_track_stays_suppressed_after_expiry(run):
    run.step([phone_in_hand()])
    tid = run.track().track_id
    run.engine.apply_operator_action(
        act(OperatorActionType.FALSE_DETECTION_CONFIRMED, tid, "sticker on seat"), 1.0
    )
    run.step([], n=10)
    assert run.tracks == []
    run.step([phone_in_hand()])
    assert run.track().track_id == tid and run.track().status == S.CLEARED
    assert run.seat(SEAT).status == CheckStatus.PASS


def test_operator_action_rejections(run):
    run.step([phone_in_hand()])
    tid = run.track().track_id
    assert not run.engine.apply_operator_action(
        act(OperatorActionType.GUEST_SECURED_ITEM, "LA-9999"), 1.0
    ).accepted
    assert not run.engine.apply_operator_action(
        act(OperatorActionType.GUEST_SECURED_ITEM, None), 1.0
    ).accepted
    assert not run.engine.apply_operator_action(
        act(OperatorActionType.OVERRIDE, tid, "long enough reason"), 1.0
    ).accepted
    assert not run.engine.apply_operator_action(act(OperatorActionType.CONFIRM_CLEAR, tid), 1.0).accepted


def test_cannot_resolve_already_cleared_track(run):
    run.step([phone_in_bin()])
    tr = run.track()
    assert tr.status == S.CLEARED
    res = run.engine.apply_operator_action(act(OperatorActionType.GUEST_SECURED_ITEM, tr.track_id), 1.0)
    assert not res.accepted and "nothing to resolve" in res.message


# ----------------------------------------------------------------------------- multi / ambiguous / policy


def test_multiple_simultaneous_holds_on_three_seats(run):
    def centre(sid):
        x0, y0, x1, y1 = seat_rect(sid)
        return (x0 + x1) / 2, (y0 + y1) / 2

    arts = [
        art("phone", ArticleClass.PHONE, box_at(*centre("C1-R1-S1")), loc=L.HAND, cconf=0.9),
        art("hat", ArticleClass.HAT, box_at(*centre("C2-R2-S2")), loc=L.HEAD, cconf=0.9),
        art("bag", ArticleClass.BAG, box_at(*centre("C3-R1-S2"), 40, 30), loc=L.FEET, cconf=0.9),
    ]
    run.step(arts)
    assert len(run.tracks) == 3 and all(t.status == S.HOLD for t in run.tracks)
    for sid, hint, word in [
        ("C1-R1-S1", "phone", "phone"),
        ("C2-R2-S2", "hat", "hat"),
        ("C3-R1-S2", "bag", "bag"),
    ]:
        c = run.seat(sid)
        assert c.status == CheckStatus.HOLD
        assert c.evidence.object_ids == [run.by_hint(hint).track_id]
        assert word in c.explanation
    holds = [c for c in run.checks.values() if c.status == CheckStatus.HOLD]
    assert len(holds) == 3
    assert len({t.track_id for t in run.tracks}) == 3


def test_ambiguous_association_holds_both_candidate_seats(run):
    run.step([art("p", ArticleClass.PHONE, box_at(555, 370, 30, 30), loc=L.HAND, cconf=0.9)])
    tr = run.track()
    assert tr.seat_id is None and tr.candidate_seats == ["C2-R1-S1", "C2-R1-S2"]
    assert tr.status == S.HOLD
    for sid in ("C2-R1-S1", "C2-R1-S2"):
        c = run.seat(sid)
        assert c.status == CheckStatus.HOLD
        assert c.candidate_seats == ["C2-R1-S1", "C2-R1-S2"]
        assert c.rule_id == "R-LA-AMBIG-ASSOC-01"
    assert run.platform.status == CheckStatus.PASS


def test_ambiguous_blocks_false_makes_ambiguity_non_blocking(ride_config):
    r = Runner(config_with(ride_config, ambiguous_blocks=False))
    r.step([art("p", ArticleClass.PHONE, box_at(555, 370, 30, 30), loc=L.HAND, cconf=0.9)], n=5)
    assert r.track().status == S.PENDING_WARNING and not r.track().blocks_dispatch
    assert r.seat("C2-R1-S1").status == CheckStatus.WARN and not r.seat("C2-R1-S1").blocks_dispatch
    assert r.engine.blocking_pending() == []


def test_occluded_object_is_ambiguous_hold(run):
    run.step([art("cam", ArticleClass.CAMERA, box_at(555, 415), conf=0.85, occluded=True)])
    tr = run.track()
    assert tr.secured_state == SecuredState.AMBIGUOUS and tr.status == S.HOLD
    assert tr.needs_human_confirmation
    c = run.seat(SEAT)
    assert c.status == CheckStatus.HOLD and c.severity == Severity.WARNING
    assert "Recheck: clear occlusion or confirm visually" in c.recommended_action


def test_object_in_empty_seat_holds_that_seat(ride_config):
    sid = "C1-R2-S1"
    occupied = set(ride_config.seat_ids()) - {sid}
    x0, y0, x1, y1 = seat_rect(sid)
    r = Runner(ride_config)
    r.step(
        [art("b", ArticleClass.BAG, box_at((x0 + x1) / 2, (y0 + y1) / 2, 40, 30), conf=0.9)],
        seats=seat_obs(ride_config, occupied=occupied),
    )
    tr = r.track()
    assert tr.seat_id == sid and tr.rider_track_id is None and tr.status == S.HOLD
    assert "empty seat C1-R2-S1" in tr.explanation
    assert r.seat(sid).status == CheckStatus.HOLD


def test_platform_object_holds_station_check(run):
    run.step([phone_on_platform()])
    tr = run.track()
    assert tr.seat_id is None and tr.location == L.PLATFORM and tr.status == S.HOLD
    assert run.platform.status == CheckStatus.HOLD and run.platform.rule_id == "R-LA-PLATFORM-01"
    assert run.platform.recommended_action == "Remove object from platform"
    assert all(run.seat(s).status == CheckStatus.PASS for s in run.config.seat_ids())


def test_platform_objects_block_false(ride_config):
    r = Runner(config_with(ride_config, platform_objects_block=False))
    r.step([phone_on_platform()], n=5)
    assert r.track().status == S.PENDING_WARNING and not r.track().blocks_dispatch
    assert r.platform.status == CheckStatus.WARN and not r.platform.blocks_dispatch


def test_restricted_zone_object_holds_even_if_class_allowed(ride_config):
    classes = {k.value: v.model_dump() for k, v in ride_config.loose_articles.classes.items()}
    classes["HAT"] = {"action": "ALLOW"}
    r = Runner(config_with(ride_config, ride_intensity="family", classes=classes))
    r.step([art("hat", ArticleClass.HAT, box_at(1220, 360), conf=0.9)])
    assert r.track().status == S.HOLD
    assert r.platform.status == CheckStatus.HOLD


def test_secured_object_in_bin_is_cleared_and_not_blocking(run):
    run.step([phone_in_bin()])
    tr = run.track()
    assert tr.status == S.CLEARED and tr.secured_state == SecuredState.SECURED
    assert not any(c.blocks_dispatch for c in run.checks.values())


def test_family_ride_hat_allowed_not_blocking(ride_config):
    classes = {k.value: v.model_dump() for k, v in ride_config.loose_articles.classes.items()}
    classes["HAT"] = {"action": "ALLOW"}
    r = Runner(config_with(ride_config, ride_intensity="family", classes=classes))
    hat = art("hat", ArticleClass.HAT, box_at(555, 415), conf=0.95, loc=L.HEAD, cconf=0.9)
    r.step([hat, art("ph", ArticleClass.PHONE, box_at(860, 330), loc=L.HAND, cconf=0.9)])
    assert r.by_hint("hat").status == S.ALLOWED and not r.by_hint("hat").blocks_dispatch
    assert r.by_hint("hat").policy_rule == "R-LA-ALLOW-01"
    c = r.seat(SEAT)
    assert c.status == CheckStatus.PASS and not c.blocks_dispatch
    assert "family policy allows hats" in c.explanation
    # other classes still enforced on the family ride
    assert r.by_hint("ph").status == S.HOLD
    assert r.seat("C3-R1-S1").status == CheckStatus.HOLD
    assert r.engine.blocking_pending() == []


def test_warn_policy_class_is_non_blocking_and_never_escalates(ride_config):
    classes = {k.value: v.model_dump() for k, v in ride_config.loose_articles.classes.items()}
    classes["SUNGLASSES"] = {"action": "WARN"}
    r = Runner(config_with(ride_config, classes=classes))
    r.step([art("sg", ArticleClass.SUNGLASSES, box_at(555, 415), conf=0.95, loc=L.HEAD, cconf=0.9)], n=10)
    tr = r.track()
    assert tr.status == S.PENDING_WARNING and not tr.blocks_dispatch
    assert tr.policy_rule == "R-LA-WARN-01"
    c = r.seat(SEAT)
    assert c.status == CheckStatus.WARN and not c.blocks_dispatch
    assert r.engine.blocking_pending() == []


def test_class_missing_from_config_holds(ride_config):
    classes = {
        k.value: v.model_dump()
        for k, v in ride_config.loose_articles.classes.items()
        if k != ArticleClass.KEYS
    }
    r = Runner(config_with(ride_config, classes=classes))
    r.step([art("k", ArticleClass.KEYS, box_at(555, 415), conf=0.9, loc=L.LAP, cconf=0.9)])
    tr = r.track()
    assert tr.status == S.HOLD and tr.policy_rule == "R-LA-UNMAPPED-01"
    assert r.seat(SEAT).status == CheckStatus.HOLD
    assert "fail-safe" in r.seat(SEAT).explanation


# ----------------------------------------------------------------------------- coverage / occlusion


def test_seat_not_covered_by_camera_is_unknown(ride_config):
    r = Runner(ride_config, camera_id="platform_cam_1")
    r.step([])
    covered = set(ride_config.camera("platform_cam_1").seat_regions)
    for sid in ride_config.seat_ids():
        c = r.seat(sid)
        if sid in covered:
            assert c.status == CheckStatus.PASS
        else:
            assert c.status == CheckStatus.UNKNOWN and c.blocks_dispatch
            assert c.rule_id == "R-LA-COVERAGE-01"
            assert "not covered" in c.explanation


def test_occluded_seat_is_unknown_only_above_threshold(ride_config):
    r = Runner(ride_config)
    r.step([], seats=seat_obs(ride_config, occluded={SEAT: 0.6, "C1-R1-S1": 0.2}))
    assert r.seat(SEAT).status == CheckStatus.UNKNOWN and r.seat(SEAT).blocks_dispatch
    assert r.seat(SEAT).rule_id == "R-LA-OCCLUSION-01"
    assert r.seat("C1-R1-S1").status == CheckStatus.PASS


def test_hold_takes_priority_over_seat_occlusion(ride_config):
    r = Runner(ride_config)
    r.step([phone_in_hand()], seats=seat_obs(ride_config, occluded={SEAT: 0.6}))
    assert r.seat(SEAT).status == CheckStatus.HOLD


# ----------------------------------------------------------------------------- tracker


def test_iou_tracking_without_hints(run):
    run.step([art("x", ArticleClass.BOTTLE, box_at(555, 415), hint=None)])
    tid = run.track().track_id
    run.step([art("x", ArticleClass.BOTTLE, box_at(560, 418), hint=None)])
    assert len(run.tracks) == 1 and run.track().track_id == tid
    assert run.track().persistence_frames == 2
    # different class at the same place -> a new track
    run.step([art("y", ArticleClass.CAMERA, box_at(560, 418), hint=None)])
    assert {t.article_class for t in run.tracks} == {ArticleClass.BOTTLE, ArticleClass.CAMERA}


def test_confidence_history_capped(run):
    run.step([phone_in_hand()], n=60)
    tr = run.track()
    assert len(tr.confidence_history) == 50
    assert tr.persistence_frames == 60


def test_drain_transitions_empties_queue(run):
    run.step([phone_in_hand()])
    first = run.engine.drain_transitions()
    assert len(first) == 1 and first[0][1].from_status is None
    assert run.engine.drain_transitions() == []
    run.step([phone_in_hand()])
    assert run.engine.drain_transitions() == []  # no change -> no transition


def test_reset_forgets_tracks(run):
    run.step([phone_in_hand()])
    run.engine.reset()
    assert run.engine.tracks() == []
    assert run.engine.drain_transitions() == []


# ----------------------------------------------------------------- D2: container claims in transit


def phone_claimed(loc, cx, cy, cid="phone1"):
    return art(cid, ArticleClass.PHONE, box_at(cx, cy), conf=0.92, loc=loc, cconf=0.9)


@pytest.mark.parametrize("loc", [L.ZIPPERED_POUCH, L.STORAGE_BIN, L.LOCKER])
def test_container_claim_over_platform_is_not_secured(run, loc):
    """D2 (fuzz strict-transit): an item carried across the platform while the detector still
    reports its old container must not be trusted as secured."""
    run.step([phone_claimed(loc, 555, 560)])  # load platform, outside the bin zone and every seat
    tr = run.track()
    assert tr.secured_state == SecuredState.AMBIGUOUS
    assert tr.status == S.HOLD and tr.blocks_dispatch
    assert "Unattributed" in tr.explanation or "geometrically" in tr.explanation


def test_pouch_claim_must_be_on_the_associated_seat(run):
    run.step([phone_claimed(L.ZIPPERED_POUCH, 555, 415)])  # inside the seat polygon / on the rider
    assert run.track().secured_state == SecuredState.SECURED
    assert run.track().status == S.CLEARED


def test_secured_item_that_moves_is_rechecked_at_rest(run, ride_config):
    n = ride_config.loose_articles.thresholds.clear_stable_frames
    run.step([phone_claimed(L.ZIPPERED_POUCH, 555, 415)])
    run.step([phone_claimed(L.ZIPPERED_POUCH, 558, 417)])  # detector jitter: still secured
    assert run.track().status == S.CLEARED
    run.step([phone_claimed(L.ZIPPERED_POUCH, 590, 420)])  # moved > tolerance, still in the seat
    tr = run.track()
    assert tr.secured_state == SecuredState.AMBIGUOUS and tr.status == S.HOLD
    assert tr.policy_rule == "R-LA-MOVED-01" and "in transit" in tr.explanation
    run.step([phone_claimed(L.ZIPPERED_POUCH, 590, 420)], n=n - 1)  # at rest again: verifying
    assert run.track().status == S.RECHECK
    assert run.seat(SEAT).blocks_dispatch
    run.step([phone_claimed(L.ZIPPERED_POUCH, 590, 420)])
    assert run.track().status == S.CLEARED and run.track().secured_state == SecuredState.SECURED
