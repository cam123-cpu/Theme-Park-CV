"""Loose-article safety fixes: invalid confidences, contradictory container claims, reused frame ids."""

from __future__ import annotations

import pytest

from app.domain.models import (
    ArticleClass,
    ArticleLocation,
    ArticleTrackStatus,
    CheckStatus,
    DispatchDecision,
    SecuredState,
)
from app.loose_articles import policy as P
from tests.adversarial.adv_helpers import Station, check, phone

S = "C2-R1-S2"
NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("field,value", [
    ("conf", NAN), ("conf", INF), ("conf", -0.3), ("conf", 1.7), ("containment", 5.0), ("containment", NAN),
])
def test_invalid_confidence_article_is_tracked_ambiguous_and_holds(ride_config, field, value):
    st = Station(ride_config)
    st.to_ready()
    kw = {field: value}
    if field == "containment":
        kw["location"] = ArticleLocation.STORAGE_BIN  # a "secured" claim that must not be believed
    r = st.step(articles=[phone(ride_config, S, **kw)])
    assert len(r.articles) == 1
    t = r.articles[0]
    assert t.secured_state == SecuredState.AMBIGUOUS
    assert t.status == ArticleTrackStatus.HOLD and t.blocks_dispatch and t.needs_human_confirmation
    assert "invalid detector confidence" in t.explanation and t.policy_rule == P.R_INVALID_CONF
    assert t.confidence == t.confidence  # never NaN on the public track
    assert check(r, f"seat.{S}.loose_article").status == CheckStatus.HOLD
    assert r.decision == DispatchDecision.HOLD


def test_invalid_confidence_article_clears_after_valid_secured_frames(ride_config):
    st = Station(ride_config)
    st.to_ready()
    st.step(articles=[phone(ride_config, S, conf=NAN)])
    for _ in range(ride_config.loose_articles.thresholds.clear_stable_frames + 2):
        r = st.step()
    assert r.articles[0].status == ArticleTrackStatus.CLEARED


@pytest.mark.parametrize("loc", [ArticleLocation.STORAGE_BIN, ArticleLocation.LOCKER])
def test_fixed_container_claim_inside_a_seat_is_contradictory_hold(ride_config, loc):
    st = Station(ride_config)
    st.to_ready()
    r = st.step(articles=[phone(ride_config, S, conf=0.95, location=loc, containment=0.95)])
    t = r.articles[0]
    assert t.secured_state == SecuredState.AMBIGUOUS
    assert t.status == ArticleTrackStatus.HOLD and t.policy_rule == P.R_CONTRADICTORY
    assert "Contradictory location" in t.explanation
    assert check(r, f"seat.{S}.loose_article").status == CheckStatus.HOLD


def test_zippered_pouch_worn_in_seat_is_secured(ride_config):
    st = Station(ride_config)
    st.to_ready()
    r = st.step(articles=[phone(ride_config, S, conf=0.95, location=ArticleLocation.ZIPPERED_POUCH,
                                containment=0.95, cls=ArticleClass.PHONE)])
    t = r.articles[0]
    assert t.secured_state == SecuredState.SECURED and not t.blocks_dispatch
    assert check(r, f"seat.{S}.loose_article").status == CheckStatus.PASS


def test_storage_bin_claim_inside_bin_zone_is_secured(ride_config):
    from app.domain.models import BBox, ZoneType
    zone = next(z for z in ride_config.camera("sim_overhead").zones if z.zone_type == ZoneType.STORAGE_BIN)
    xs, ys = [p[0] for p in zone.polygon], [p[1] for p in zone.polygon]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    st = Station(ride_config)
    st.to_ready()
    r = st.step(articles=[phone(ride_config, S, conf=0.95, location=ArticleLocation.STORAGE_BIN, containment=0.95,
                                bbox=BBox(x1=cx - 8, y1=cy - 8, x2=cx + 8, y2=cy + 8))])
    assert r.articles[0].secured_state == SecuredState.SECURED
    assert r.decision == DispatchDecision.CLEAR


def test_engine_processes_reused_frame_id_with_changed_articles(ride_config):
    st = Station(ride_config)
    st.to_ready()
    o = st.obs()
    st.feed(o)
    r = st.feed(o.model_copy(update={"articles": [phone(ride_config, S, conf=0.95)]}))
    assert [t.status for t in r.articles] == [ArticleTrackStatus.HOLD]


def test_identical_reevaluation_does_not_escalate(ride_config):
    st = Station(ride_config)
    st.to_ready()
    o = st.obs(articles=[phone(ride_config, S, conf=0.4)])
    esc = ride_config.loose_articles.thresholds.escalate_after_frames
    for k in range(esc + 3):
        r = st.feed(o, now=o.timestamp + 0.01 * k)
    t = r.articles[0]
    assert t.status == ArticleTrackStatus.PENDING_WARNING and t.persistence_frames == 1
