"""Article track store: identity across frames, persistence counters and history.

Matching (per fresh frame, deterministic):
  1. ``track_hint`` equals an active track's ``source_object_id``.
  2. ``track_hint`` equals a *suppressed* (operator false-detection) track that has
     already expired -> that track is reactivated so it stays suppressed.
  3. Greedy IoU >= ``track_iou_match`` with an unmatched, *not suppressed* active track of
     the same class. A suppressed (operator false-detection) track is only ever continued
     or revived by its own identical ``track_hint`` (H1): an IoU match could silently
     capture a different, real object at the same spot.
  4. Otherwise a new track.

Tracks leave the active set after ``track_max_missed_frames`` consecutive missed
frames, except while HOLD/RECHECK or a blocking PENDING_WARNING (a blocking track
must be resolved by the clear rule on usable frames, never by expiry). Expired tracks are kept (capped) for the audit log.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from app.domain.models import (
    ArticleObservation,
    ArticleTrackStatus,
    ArticleTransition,
    ConfidencePoint,
    LooseArticleTrack,
    OperatorActionType,
)

from .geometry import iou

CONFIDENCE_HISTORY_CAP = 50
# Every live message and every saved picture's record carries this list. With 200 steps, the history of two flickering
# bags was about 80% of each record. The event log keeps every step as its own ARTICLE_TRANSITION event: nothing is lost.
TRANSITION_HISTORY_CAP = 20
RESOLVED_CAP = 200

_NON_EXPIRING = (ArticleTrackStatus.HOLD, ArticleTrackStatus.RECHECK)


@dataclass
class TrackState:
    """Mutable engine-side state wrapped around the public LooseArticleTrack."""

    track: LooseArticleTrack
    missed: int = 0
    violation_frames: int = 0  # violation frames within the escalation window (H2)
    violation_window: list[bool] = field(default_factory=list)  # last usable frames: violation seen?
    pending_blocking: bool = False  # PENDING_WARNING from a blocking violation (refuses dispatch)
    seen_this_frame: bool = False
    pending_resolution: OperatorActionType | None = None  # requirement for clearing
    suppressed: bool = False  # FALSE_DETECTION_CONFIRMED
    suppressed_detections: int = 0
    false_reason: str | None = None
    hold_seats: list[str] = field(default_factory=list)  # seats implicated at last HOLD frame
    hold_station: bool = False  # last HOLD was a station (unassociated) object
    peak_conf: float = 0.0
    transitions: int = 0  # all of them, also those no longer in track.history
    escalated: bool = False
    current_seats: list[str] = field(default_factory=list)
    hold_reason: str = ""  # last explanation while HOLD (kept during RECHECK)
    blocking_capable: bool = False  # last assessment would block (class HOLD, policy flags)
    false_at: float = 0.0  # when FALSE_DETECTION_CONFIRMED was applied
    secured_anchor: tuple[float, float] | None = None  # bbox centre when first seen SECURED (D2)

    @property
    def track_id(self) -> str:
        return self.track.track_id

    def push_confidence(self, t: float, conf: float) -> None:
        hist = self.track.confidence_history
        hist.append(ConfidencePoint(t=t, confidence=round(conf, 4)))
        if len(hist) > CONFIDENCE_HISTORY_CAP:
            del hist[: len(hist) - CONFIDENCE_HISTORY_CAP]
        self.peak_conf = max(self.peak_conf, conf)

    def push_transition(self, tr: ArticleTransition) -> None:
        self.transitions += 1
        hist = self.track.history
        hist.append(tr)
        if len(hist) > TRANSITION_HISTORY_CAP:
            del hist[: len(hist) - TRANSITION_HISTORY_CAP]


class TrackStore:
    def __init__(self, iou_match: float, max_missed: int) -> None:
        self.iou_match = iou_match
        self.max_missed = max_missed
        self.active: dict[str, TrackState] = {}
        self.resolved: deque[TrackState] = deque(maxlen=RESOLVED_CAP)
        self._next = 1

    def new_id(self) -> str:
        tid = f"LA-{self._next:04d}"
        self._next += 1
        return tid

    def add(self, state: TrackState) -> None:
        self.active[state.track_id] = state

    def get(self, track_id: str) -> TrackState | None:
        return self.active.get(track_id)

    def find_any(self, track_id: str) -> TrackState | None:
        if track_id in self.active:
            return self.active[track_id]
        for st in self.resolved:
            if st.track_id == track_id:
                return st
        return None

    def match(self, observations: list[ArticleObservation]) -> list[TrackState | None]:
        """Return, for each observation, the matched TrackState or None (new track)."""
        result: list[TrackState | None] = [None] * len(observations)
        used: set[str] = set()
        by_hint = {st.track.source_object_id: st for st in self.active.values() if st.track.source_object_id}

        # 1/2. hint matches
        for i, obs in enumerate(observations):
            if not obs.track_hint:
                continue
            st = by_hint.get(obs.track_hint)
            if st is not None and st.track_id not in used:
                result[i] = st
                used.add(st.track_id)
                continue
            revived = self._revive_suppressed(obs.track_hint)
            if revived is not None:
                result[i] = revived
                used.add(revived.track_id)

        # 3. greedy IoU on the rest
        pairs: list[tuple[float, int, str]] = []
        for i, obs in enumerate(observations):
            if result[i] is not None:
                continue
            for st in self.active.values():
                if st.track_id in used or st.track.bbox is None or st.suppressed:
                    continue
                if st.track.article_class != obs.article_class:
                    continue
                # never steal a track whose own hint is still being reported this frame
                if st.track.source_object_id and any(
                    o.track_hint == st.track.source_object_id for o in observations
                ):
                    continue
                v = iou(obs.bbox, st.track.bbox)
                if v >= self.iou_match and v > 0:
                    pairs.append((v, i, st.track_id))
        pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
        for _v, i, tid in pairs:
            if result[i] is not None or tid in used:
                continue
            result[i] = self.active[tid]
            used.add(tid)
        return result

    def _revive_suppressed(self, hint: str) -> TrackState | None:
        for st in list(self.resolved):
            if st.suppressed and st.track.source_object_id == hint:
                self.resolved.remove(st)
                st.missed = 0
                self.active[st.track_id] = st
                return st
        return None

    def expire(self) -> list[TrackState]:
        """Move tracks missed for too long (and not blocking) to the resolved list."""
        gone: list[TrackState] = []
        for tid in list(self.active):
            st = self.active[tid]
            if st.missed > self.max_missed and st.track.status not in _NON_EXPIRING and not (
                st.pending_blocking and st.track.status == ArticleTrackStatus.PENDING_WARNING
            ):
                gone.append(st)
                del self.active[tid]
                self.resolved.append(st)
        return gone

    def end_cycle(self) -> None:
        """New load cycle: retire every active track and lift all false-detection
        suppressions. A suppression is an operator judgement about one object in one
        cycle; object/tracker ids are reused across cycles, so carrying it over could
        silently clear a real article (false clear). Track ids keep increasing so audit
        references stay unique."""
        for st in self.active.values():
            self.resolved.append(st)
        self.active.clear()
        for st in self.resolved:
            st.suppressed = False

    def clear(self) -> None:
        self.active.clear()
        self.resolved.clear()
        self._next = 1
