"""Pen-test finding 3: the per-cycle FALSE_DETECTION_CONFIRMED cap must count every
accepted false-detection confirmation, not only confident HOLDs. Before the fix a
low-confidence escalated HOLD, a blocking PENDING_WARNING or a RECHECK track could be
suppressed without limit."""

from __future__ import annotations

from la_helpers import Runner, art, box_at, seat_rect

from app.domain.models import (
    ArticleClass,
    ArticleLocation,
    ArticleTrackStatus,
    OperatorAction,
    OperatorActionType,
)
from app.loose_articles.engine import MAX_FALSE_DETECTIONS_PER_CYCLE

FD = OperatorActionType.FALSE_DETECTION_CONFIRMED
S = ArticleTrackStatus
SEATS = ["C1-R1-S1", "C1-R2-S1", "C2-R1-S2", "C3-R1-S1", "C3-R2-S2"]  # > cap


def _phones(conf: float) -> list:
    out = []
    for i, sid in enumerate(SEATS):
        x0, y0, x1, y1 = seat_rect(sid)
        out.append(art(f"p{i}", ArticleClass.PHONE, box_at((x0 + x1) / 2, (y0 + y1) / 2), conf=conf,
                       loc=ArticleLocation.HAND, cconf=0.9))
    return out


def _act(kind, target, reason="reflection, verified by eye"):
    return OperatorAction(action_type=kind, target_id=target, reason=reason, timestamp=99.0)


def _fd_all(run: Runner, tids: list[str]) -> list[bool]:
    return [run.engine.apply_operator_action(_act(FD, t), 1.0).accepted for t in tids]


def _capped() -> list[bool]:
    return [True] * MAX_FALSE_DETECTIONS_PER_CYCLE + [False] * (len(SEATS) - MAX_FALSE_DETECTIONS_PER_CYCLE)


def test_cap_counts_low_confidence_escalated_holds(ride_config):
    run = Runner(ride_config)
    run.step(_phones(0.5), n=ride_config.loose_articles.thresholds.escalate_after_frames + 2)
    tids = [t.track_id for t in run.tracks if t.status == S.HOLD and t.blocks_dispatch]
    assert len(tids) == len(SEATS)
    assert all(t.confidence < ride_config.loose_articles.thresholds.immediate_hold_conf for t in run.tracks)
    assert _fd_all(run, tids) == _capped()


def test_cap_counts_blocking_pending_warnings(ride_config):
    run = Runner(ride_config)
    run.step(_phones(0.5))
    tids = [t.track_id for t in run.tracks if t.status == S.PENDING_WARNING]
    assert len(tids) == len(SEATS)
    assert set(run.engine.blocking_pending()) == set(tids)
    assert _fd_all(run, tids) == _capped()


def test_cap_counts_recheck_tracks(ride_config):
    run = Runner(ride_config)
    run.step(_phones(0.93))
    tids = [t.track_id for t in run.tracks]
    assert len(tids) == len(SEATS)
    for t in tids:
        assert run.engine.apply_operator_action(_act(OperatorActionType.OPERATOR_REMOVED_ITEM, t), 1.0).accepted
    assert all(t.status == S.RECHECK for t in run.engine.tracks())
    assert _fd_all(run, tids) == _capped()


def test_cap_is_shared_across_confident_and_low_confidence_tracks(ride_config):
    run = Runner(ride_config)
    phones = _phones(0.93)
    phones[-1] = phones[-1].model_copy(update={"confidence": 0.5, "raw_confidence": 0.5})
    phones[-2] = phones[-2].model_copy(update={"confidence": 0.5, "raw_confidence": 0.5})
    run.step(phones)
    by_hint = {t.source_object_id: t.track_id for t in run.tracks}
    order = [by_hint[p.track_hint] for p in phones]
    assert _fd_all(run, order) == _capped()


def test_refused_false_detection_leaves_track_blocking(ride_config):
    run = Runner(ride_config)
    run.step(_phones(0.5))
    tids = [t.track_id for t in run.tracks]
    _fd_all(run, tids)
    refused = [t for t in run.engine.tracks() if t.status != S.CLEARED]
    assert len(refused) == len(SEATS) - MAX_FALSE_DETECTIONS_PER_CYCLE
    assert set(run.engine.blocking_pending()) == {t.track_id for t in refused}


def test_cap_resets_on_new_cycle(ride_config):
    run = Runner(ride_config)
    run.step(_phones(0.5))
    tids = [t.track_id for t in run.tracks]
    assert _fd_all(run, tids) == _capped()
    run.engine.new_cycle()
    run.step(_phones(0.5))
    remaining = [t.track_id for t in run.tracks if t.status != S.CLEARED]
    assert remaining
    assert run.engine.apply_operator_action(_act(FD, remaining[0]), 2.0).accepted
