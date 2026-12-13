"""Ranking of blocking reasons and short plain-English titles / seat summaries.

Priority (lower is more important):
  0 FAULT (system health or any FAULT)
  1 restricted zone HOLD          2 gate HOLD           3 train alignment HOLD
  4 seat restraint HOLD           5 seat belt HOLD      6 seat posture HOLD
  7 loose articles HOLD (seat + platform)               8 any other HOLD
  9 UNKNOWN / unverifiable       10 operator visual check
 11 camera quality               12 verifying / blocking WARN
Ties: subject order (seats in layout order, gates in config order), then
seat-check kind order, then check id.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from app.domain import policies as pol
from app.domain.checks import SEAT_KIND_ORDER
from app.domain.models import (
    BlockingReason,
    CheckScope,
    CheckStatus,
    FrameObservation,
    HighlightTarget,
    LooseArticleTrack,
    Occupancy,
    RestraintState,
    SeatObservation,
    StationCheck,
)

_HOLD_PRIORITY = {
    "restricted_zone": 1,
    "gate": 2,
    "train_alignment": 3,
    "restraint": 4,
    "belt": 5,
    "posture": 6,
    "loose_article": 7,
    "platform_objects": 7,
}


def priority(check: StationCheck) -> int:
    s, k = check.status, check.kind
    if s == CheckStatus.FAULT:
        return 0
    if s == CheckStatus.HOLD:
        return _HOLD_PRIORITY.get(k, 8)
    if k == "operator" and s == CheckStatus.UNKNOWN:
        return 10
    if k == "camera_quality" and s == CheckStatus.UNKNOWN:
        return 11
    if s == CheckStatus.UNKNOWN:
        return 9
    return 12


def is_blocking(check: StationCheck) -> bool:
    return check.status in pol.FAILING_STATUSES or (check.status == CheckStatus.WARN and check.blocks_dispatch)


def _subject_index(check: StationCheck, seat_order: dict[str, int], gate_order: dict[str, int]) -> int:
    sid = check.subject_id
    if check.scope == CheckScope.SEAT and sid in seat_order:
        return seat_order[sid]
    if check.kind == "gate" and sid in gate_order:
        return gate_order[sid]
    return -1


def _article_label(track: LooseArticleTrack) -> str:
    return track.raw_label if track.raw_label else track.article_class.value.replace("_", " ").lower()


def _blocking_tracks(tracks: Iterable[LooseArticleTrack], seat: str | None) -> list[LooseArticleTrack]:
    out = []
    for t in tracks:
        if not t.blocks_dispatch:
            continue
        if seat is None and t.seat_id is None and not t.candidate_seats:
            out.append(t)
        elif seat is not None and (t.seat_id == seat or seat in t.candidate_seats):
            out.append(t)
    return out


def title_for(check: StationCheck, seat_obs: SeatObservation | None = None,
              tracks: Sequence[LooseArticleTrack] = ()) -> str:
    """Short plain-English title, e.g. "Lap bar open — C2-R1-S2"."""
    s, k, sub = check.status, check.kind, check.subject_id or ""
    if s == CheckStatus.WARN and check.stability.verifying:
        st = check.stability
        label = {"occupancy": "occupancy", "restraint": "lap bar", "belt": "seat belt", "posture": "posture",
                 "gate": "gate", "operator": "operator check", "train_alignment": "train alignment",
                 "camera_freshness": "camera feed", "camera_quality": "camera view", "model_health": "model",
                 "restricted_zone": "restricted zone"}.get(k, k)
        return f"Verifying {label} — {sub} ({st.consecutive_pass}/{st.required})".replace(" —  (", " (")
    if s == CheckStatus.FAULT:
        if k == "model_health":
            return "Detection model unavailable"
        return f"Camera fault — {sub}"
    if k == "camera_quality":
        return f"Poor camera view — {sub}"
    if s == CheckStatus.HOLD:
        if k == "restricted_zone":
            return f"Person in restricted zone — {sub}"
        if k == "gate":
            word = "open"
            if "OBSTRUCTED" in check.explanation:
                word = "obstructed"
            elif "CLOSING" in check.explanation:
                word = "still closing"
            return f"Gate {word} — {sub}"
        if k == "train_alignment":
            return "Train not detected" if "not detected" in check.explanation else "Train not aligned"
        if k == "restraint":
            partial = seat_obs is not None and seat_obs.restraint == RestraintState.PARTIAL
            return f"Lap bar {'partially closed' if partial else 'open'} — {sub}"
        if k == "belt":
            return f"Seat belt unbuckled — {sub}"
        if k == "posture":
            p = seat_obs.posture.value.replace("_", " ").lower() if seat_obs else "unsafe posture"
            return f"Rider {p} — {sub}"
        if k in ("loose_article", "platform_objects"):
            seat = sub if k == "loose_article" else None
            found = _blocking_tracks(tracks, seat)
            what = f"Unsecured {_article_label(found[0])}" if found else "Loose article"
            if k == "platform_objects":
                return f"{what.replace('Unsecured', 'Object:')} on platform" if found else "Object on platform"
            if found and len(found[0].candidate_seats) > 1:
                return f"{what} — {' / '.join(found[0].candidate_seats)}"
            return f"{what} — {sub}"
        return f"{check.name} — HOLD"
    if s == CheckStatus.UNKNOWN:
        if "not covered by camera" in check.explanation:
            return f"Seat not covered by camera — {sub}"
        if k == "operator":
            return "Operator visual check not observed"
        label = {"occupancy": "Occupancy", "restraint": "Lap bar", "belt": "Seat belt", "posture": "Posture",
                 "loose_article": "Loose articles", "gate": "Gate", "train_alignment": "Train position",
                 "restricted_zone": "Restricted zone", "platform_objects": "Platform objects"}.get(k, check.name)
        return f"{label} not verified" + (f" — {sub}" if sub else "")
    return f"{check.name} — {s.value}"


def highlight_for(check: StationCheck, tracks: Sequence[LooseArticleTrack] = ()) -> HighlightTarget:
    k, sub = check.kind, check.subject_id
    bbox = check.evidence.bboxes[0] if check.evidence and check.evidence.bboxes else None
    if k in ("camera_freshness", "camera_quality", "model_health"):
        return HighlightTarget(kind="camera", ids=[sub] if sub else [])
    if k == "gate":
        return HighlightTarget(kind="gate", ids=[sub] if sub else [])
    if k == "restricted_zone":
        zones = []
        if check.evidence and check.evidence.note and check.evidence.note.startswith("zones: "):
            zones = check.evidence.note.removeprefix("zones: ").split(", ")
        return HighlightTarget(kind="zone", ids=zones or ([sub] if sub else []), bbox=bbox)
    if k == "operator":
        return HighlightTarget(kind="operator", ids=[sub] if sub else [])
    if k == "train_alignment":
        return HighlightTarget(kind="train", ids=[])
    if k in ("loose_article", "platform_objects"):
        found = _blocking_tracks(tracks, sub if k == "loose_article" else None)
        ids = [t.track_id for t in found] or (list(check.evidence.object_ids) if check.evidence else [])
        if ids:
            tb = found[0].bbox if found else bbox
            return HighlightTarget(kind="article", ids=ids, bbox=tb)
        return HighlightTarget(kind="seat" if sub else "zone", ids=[sub] if sub else [])
    if check.scope == CheckScope.SEAT:
        return HighlightTarget(kind="seat", ids=[sub] if sub else [], bbox=bbox)
    return HighlightTarget(kind="zone", ids=[sub] if sub else [])


def rank_blocking(
    checks: Sequence[StationCheck],
    seat_order: Sequence[str],
    gate_order: Sequence[str] = (),
    obs: FrameObservation | None = None,
    tracks: Sequence[LooseArticleTrack] = (),
) -> list[BlockingReason]:
    seat_idx = {s: i for i, s in enumerate(seat_order)}
    gate_idx = {g: i for i, g in enumerate(gate_order)}
    kind_idx = {k: i for i, k in enumerate(SEAT_KIND_ORDER)}
    seat_obs = {so.seat_id: so for so in obs.seats} if obs else {}
    blocking = [c for c in checks if is_blocking(c)]
    blocking.sort(key=lambda c: (priority(c), _subject_index(c, seat_idx, gate_idx),
                                 kind_idx.get(c.kind, 99), c.check_id))
    out: list[BlockingReason] = []
    for i, c in enumerate(blocking, start=1):
        so = seat_obs.get(c.subject_id) if c.scope == CheckScope.SEAT and c.subject_id else None
        out.append(BlockingReason(
            rank=i, check_id=c.check_id, scope=c.scope, subject_id=c.subject_id, status=c.status,
            severity=c.severity, title=title_for(c, so, tracks), explanation=c.explanation,
            recommended_action=c.recommended_action, source=c.source, confidence=c.confidence,
            highlight=highlight_for(c, tracks),
        ))
    return out


def seat_summary(seat_checks: Sequence[StationCheck], seat_obs: SeatObservation | None,
                 tracks: Sequence[LooseArticleTrack] = ()) -> str:
    """One short line for the seat grid ("Verified", "Lap bar OPEN", "Verifying 3/5" ...)."""
    if not seat_checks:
        return "No checks"
    worst = pol.worst_status(c.status for c in seat_checks)
    empty = seat_obs is not None and seat_obs.occupancy == Occupancy.EMPTY and any(
        c.kind == "occupancy" and c.status == CheckStatus.PASS for c in seat_checks)
    if worst in (CheckStatus.PASS, CheckStatus.NOT_APPLICABLE):
        return "Empty — verified" if empty else "Verified"
    kind_idx = {k: i for i, k in enumerate(SEAT_KIND_ORDER)}
    cands = sorted((c for c in seat_checks if c.status == worst),
                   key=lambda c: (priority(c), kind_idx.get(c.kind, 99)))
    top = cands[0]
    if worst == CheckStatus.WARN:
        verifying = [c for c in seat_checks if c.status == CheckStatus.WARN and c.stability.verifying]
        if verifying:
            k = min(c.stability.consecutive_pass for c in verifying)
            return f"Verifying {k}/{verifying[0].stability.required}"
        if top.kind == "restraint":
            return "Empty — restraint open (warning)"
        if top.kind == "posture" and seat_obs is not None:
            return f"{seat_obs.posture.value.replace('_', ' ').capitalize()} (warning)"
        return f"{top.name} (warning)"
    if worst == CheckStatus.HOLD:
        if top.kind == "restraint" and seat_obs is not None:
            return f"Lap bar {seat_obs.restraint.value}"
        if top.kind == "belt":
            return "Belt UNBUCKLED"
        if top.kind == "posture" and seat_obs is not None:
            return f"Rider {seat_obs.posture.value.replace('_', ' ')}"
        if top.kind == "loose_article":
            found = _blocking_tracks(tracks, top.subject_id)
            return f"Unsecured {_article_label(found[0])}" if found else "Loose article"
        return f"{top.name}: HOLD"
    if worst == CheckStatus.UNKNOWN:
        if "not covered by camera" in top.explanation:
            return "Not covered by camera"
        label = {"occupancy": "occupancy", "restraint": "lap bar", "belt": "belt", "posture": "posture",
                 "loose_article": "loose articles"}.get(top.kind, top.kind)
        return f"Unverified — {label}"
    return f"{worst.value}"
