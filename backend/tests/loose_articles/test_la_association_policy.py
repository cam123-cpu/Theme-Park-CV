import pytest
from la_helpers import CAM, art, box_at, config_with, seat_obs, seat_rect

from app.domain.models import ArticleClass, ArticleLocation, SecuredState, ZoneType
from app.loose_articles import assess, associate, class_action, derive_location
from app.loose_articles.policy import R_AMBIG_ASSOC, R_UNMAPPED, R_UNSECURED

SEATS = [f"C{c}-R{r}-S{s}" for c in (1, 2, 3) for r in (1, 2) for s in (1, 2)]


def _assoc(config, obs, seats=None):
    seats = seat_obs(config) if seats is None else seats
    return associate(obs, config.camera(CAM), {s.seat_id: s for s in seats}, config.loose_articles.thresholds)


def _positions(sid):
    """Overhead-camera positions of an object held in hand / on lap / at feet."""
    x0, y0, x1, y1 = seat_rect(sid)
    s = int(sid[-1])
    cy = (y0 + y1) / 2
    hand = (x0 + 100, y1 - 5) if s == 2 else (x0 + 100, y0 + 5)  # outer (gate/exit) side
    return {"hand": hand, "lap": ((x0 + x1) / 2, cy), "feet": (x1 - 12, cy)}


@pytest.mark.parametrize("sid", SEATS)
@pytest.mark.parametrize("where", ["hand", "lap", "feet"])
def test_association_picks_correct_seat_for_every_seat_and_position(ride_config, sid, where):
    cx, cy = _positions(sid)[where]
    wrists = {sid: (cx, cy)} if where == "hand" else None
    a = _assoc(
        ride_config, art("p", ArticleClass.PHONE, box_at(cx, cy)), seat_obs(ride_config, wrists=wrists)
    )
    assert a.seat_id == sid
    assert not a.ambiguous
    assert a.method == "rider"
    assert a.rider_track_id == f"rider-{sid}"
    c, r = int(sid[1]), int(sid[4])
    assert (a.car, a.row) == (c, r)
    assert a.zone_type == ZoneType.TRAIN
    assert a.best_score is not None and a.best_score.seat_id == sid


def test_s1_s2_boundary_object_is_ambiguous(ride_config):
    # C2-R1: S1 y 285-365, S2 y 375-455; object straddles the gap
    a = _assoc(ride_config, art("p", ArticleClass.PHONE, box_at(555, 370, 30, 30)))
    assert a.ambiguous
    assert a.seat_id is None
    assert a.candidate_seats == ["C2-R1-S1", "C2-R1-S2"]
    assert a.method == "ambiguous"
    assert (a.car, a.row) == (2, 1)
    assert len(a.scores) >= 2


def test_boundary_object_mostly_in_one_seat_is_not_ambiguous(ride_config):
    a = _assoc(ride_config, art("p", ArticleClass.PHONE, box_at(555, 385, 30, 30)))  # y 370-400
    assert a.seat_id == "C2-R1-S2"
    assert not a.ambiguous


def test_wrist_keypoint_breaks_near_tie(ride_config):
    box = box_at(555, 369, 30, 30)  # slightly closer to S1 geometrically
    plain = _assoc(ride_config, art("p", ArticleClass.PHONE, box))
    assert plain.ambiguous
    seats = seat_obs(ride_config, wrists={"C2-R1-S2": (556, 372)})
    with_kp = _assoc(ride_config, art("p", ArticleClass.PHONE, box), seats)
    assert with_kp.seat_id == "C2-R1-S2"


def test_object_in_empty_seat_is_associated_to_that_seat(ride_config):
    occupied = set(SEATS) - {"C1-R2-S1"}
    x0, y0, x1, y1 = seat_rect("C1-R2-S1")
    a = _assoc(
        ride_config,
        art("b", ArticleClass.BAG, box_at((x0 + x1) / 2, (y0 + y1) / 2, 40, 30)),
        seat_obs(ride_config, occupied=occupied),
    )
    assert a.seat_id == "C1-R2-S1"
    assert a.method == "empty_seat"
    assert a.rider_track_id is None


def test_empty_seats_do_not_compete_for_rider_association(ride_config):
    # straddles the S1/S2 gap but only S2 is occupied -> no ambiguity, S2 wins
    occupied = set(SEATS) - {"C2-R1-S1"}
    a = _assoc(
        ride_config, art("p", ArticleClass.PHONE, box_at(555, 370, 30, 30)), seat_obs(ride_config, occupied)
    )
    assert not a.ambiguous
    assert a.seat_id == "C2-R1-S2"


def test_platform_object_is_unassociated_even_near_a_seat(ride_config):
    # 70 px below seat C2-R1-S2 (within the 140 px distance) but no direct evidence
    a = _assoc(ride_config, art("p", ArticleClass.PHONE, box_at(555, 525)))
    assert not a.associated
    assert a.zone_id == "load_platform"
    assert a.zone_type == ZoneType.PLATFORM


def test_restricted_zone_object(ride_config):
    a = _assoc(ride_config, art("p", ArticleClass.HAT, box_at(1220, 360)))
    assert not a.associated
    assert a.zone_type == ZoneType.RESTRICTED
    assert a.zone_id == "dispatch_envelope"


def test_storage_bin_zone(ride_config):
    a = _assoc(ride_config, art("p", ArticleClass.PHONE, box_at(555, 680)))
    assert a.zone_type == ZoneType.STORAGE_BIN
    assert not a.associated


def test_association_ignores_ground_truth_seat(ride_config):
    box = box_at(555, 415)
    a1 = _assoc(ride_config, art("p", ArticleClass.PHONE, box, gt=None))
    a2 = _assoc(ride_config, art("p", ArticleClass.PHONE, box, gt="C3-R2-S1"))
    assert a1.seat_id == a2.seat_id == "C2-R1-S2"
    assert [s.as_dict() for s in a1.scores] == [s.as_dict() for s in a2.scores]


# ----------------------------------------------------------------------------- policy


def _assess(config, obs, seats=None):
    a = _assoc(config, obs, seats)
    return assess(obs, a, config.loose_articles), a


def test_unsecured_in_hand_explanation_and_actions(ride_config):
    o = art("p", ArticleClass.PHONE, box_at(600, 450), conf=0.93, loc=ArticleLocation.HAND, cconf=0.9)
    res, _ = _assess(ride_config, o)
    assert res.secured_state == SecuredState.UNSECURED
    assert res.location == ArticleLocation.HAND
    assert res.violation and res.blocking
    assert res.rule_id == R_UNSECURED
    assert res.explanation == (
        "Unsecured phone associated with C2-R1-S2 (in hand, confidence 0.93) — "
        "launch_coaster policy forbids loose phones"
    )
    assert res.clear_actions == ["Secure in storage bin", "Zip into pouch", "Hand to operator"]
    assert not res.needs_human_confirmation


@pytest.mark.parametrize(
    "loc",
    [
        ArticleLocation.HAND,
        ArticleLocation.LAP,
        ArticleLocation.FEET,
        ArticleLocation.HEAD,
        ArticleLocation.OPEN_BAG,
        ArticleLocation.OPEN_POCKET,
        ArticleLocation.HANGING,
    ],
)
def test_unsecured_locations(ride_config, loc):
    res, _ = _assess(ride_config, art("p", ArticleClass.HAT, box_at(555, 415), loc=loc, cconf=0.9))
    assert res.secured_state == SecuredState.UNSECURED
    assert res.location == loc


def test_low_containment_conf_falls_back_to_seat_unspecified_ambiguous(ride_config):
    o = art("p", ArticleClass.PHONE, box_at(555, 415), loc=ArticleLocation.HAND, cconf=0.4)
    res, _ = _assess(ride_config, o)
    assert res.location == ArticleLocation.SEAT_UNSPECIFIED
    assert res.secured_state == SecuredState.AMBIGUOUS
    assert res.needs_human_confirmation
    assert "Recheck: clear occlusion or confirm visually" in res.clear_actions


def test_pouch_secured_only_with_confidence(ride_config):
    good = art("p", ArticleClass.PHONE, box_at(555, 415), loc=ArticleLocation.ZIPPERED_POUCH, cconf=0.9)
    weak = art("p", ArticleClass.PHONE, box_at(555, 415), loc=ArticleLocation.ZIPPERED_POUCH, cconf=0.5)
    assert _assess(ride_config, good)[0].secured_state == SecuredState.SECURED
    assert not _assess(ride_config, good)[0].violation
    res, _ = _assess(ride_config, weak)
    assert res.secured_state == SecuredState.AMBIGUOUS
    assert res.violation


def test_bin_zone_secured_only_with_confidence(ride_config):
    sure = art("p", ArticleClass.BAG, box_at(555, 680), conf=0.9)
    unsure = art("p", ArticleClass.BAG, box_at(555, 680), conf=0.5)
    r1, _ = _assess(ride_config, sure)
    assert (r1.location, r1.secured_state) == (ArticleLocation.STORAGE_BIN, SecuredState.SECURED)
    r2, _ = _assess(ride_config, unsure)
    assert (r2.location, r2.secured_state) == (ArticleLocation.STORAGE_BIN, SecuredState.AMBIGUOUS)


def test_occluded_object_is_ambiguous(ride_config):
    o = art("p", ArticleClass.CAMERA, box_at(555, 415), occluded=True)
    res, _ = _assess(ride_config, o)
    assert res.secured_state == SecuredState.AMBIGUOUS
    assert "occluded" in res.explanation


def test_platform_restricted_exit_locations(ride_config):
    p, _ = _assess(ride_config, art("p", ArticleClass.BOTTLE, box_at(555, 560)))
    assert (p.location, p.secured_state, p.station_object) == (
        ArticleLocation.PLATFORM,
        SecuredState.UNSECURED,
        True,
    )
    assert p.clear_actions == ["Remove object from platform"]
    r, _ = _assess(ride_config, art("p", ArticleClass.BOTTLE, box_at(1220, 360)))
    assert r.location == ArticleLocation.RESTRICTED_ZONE
    assert r.clear_actions == ["Clear restricted zone object before dispatch"]
    e, _ = _assess(ride_config, art("p", ArticleClass.BOTTLE, box_at(555, 180)))
    assert e.location == ArticleLocation.EXIT_PATH


def test_ambiguous_association_assessment(ride_config):
    res, a = _assess(
        ride_config,
        art("p", ArticleClass.PHONE, box_at(555, 370, 30, 30), loc=ArticleLocation.HAND, cconf=0.9),
    )
    assert a.ambiguous
    assert res.rule_id == R_AMBIG_ASSOC
    assert "C2-R1-S1 and C2-R1-S2" in res.explanation
    assert res.blocking


def test_missing_class_is_fail_safe_hold(ride_config):
    classes = {
        k.value: v.model_dump()
        for k, v in ride_config.loose_articles.classes.items()
        if k != ArticleClass.KEYS
    }
    cfg = config_with(ride_config, classes=classes)
    assert class_action(ArticleClass.KEYS, cfg.loose_articles) == ("HOLD", False)
    res, _ = _assess(cfg, art("k", ArticleClass.KEYS, box_at(555, 415), loc=ArticleLocation.LAP, cconf=0.9))
    assert res.blocking
    assert res.rule_id == R_UNMAPPED
    assert "fail-safe" in res.explanation


def test_derive_location_prefers_confident_observed_location(ride_config):
    o = art("p", ArticleClass.PHONE, box_at(555, 680), loc=ArticleLocation.HAND, cconf=0.9)
    a = _assoc(ride_config, o)
    assert derive_location(o, a, ride_config.loose_articles)[0] == ArticleLocation.HAND
    o2 = art("p", ArticleClass.PHONE, box_at(555, 680), loc=ArticleLocation.HAND, cconf=0.3)
    assert derive_location(o2, a, ride_config.loose_articles)[0] == ArticleLocation.STORAGE_BIN
