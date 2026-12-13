"""LooseArticleEngineImpl: association + tracking + secured-state policy + temporal rules.

Algorithm (per *fresh* frame; ARCHITECTURE §5)
-----------------------------------------------
``update(obs, now)``
  0. If the frame key (``policies.observation_key``: frame_id + timestamp + article
     digest) equals the last processed key, nothing advances: the RunManager
     re-evaluates a stale frame with a new ``now`` and that must never count as fresh
     evidence (for escalation or for clearing). A reused frame_id with different
     content *is* processed.
  1. Drop observations with a valid ``confidence < detect_min_conf``. An observation
     with a malformed confidence (NaN, inf, outside 0..1, also raw / containment
     confidence) is never dropped: it is tracked as AMBIGUOUS and HOLDs
     (needs_human_confirmation), "invalid detector confidence".
  2. Match observations to tracks (``tracker.TrackStore.match``: track_hint, then
     same-class IoU >= ``track_iou_match``); unmatched observations open new tracks.
  3. For each observed track: associate (zone + seat/rider, ``association.py``),
     assess location / secured state / class policy (``policy.py``), then apply
     the temporal state machine:

        blocking violation (UNSECURED, or AMBIGUOUS when ambiguous_blocks, class HOLD):
            HOLD            stays HOLD
            RECHECK         -> HOLD  (fresh evidence contradicts the resolution)
            otherwise       -> HOLD if conf >= immediate_hold_conf
                               -> HOLD if violation persisted escalate_after_frames
                               -> PENDING_WARNING (non-blocking, refuses DISPATCH)
        non-blocking violation (class WARN, or demoted by policy flags):
                            PENDING_WARNING, never escalates, not in blocking_pending()
        (a SECURED item whose bbox moved > secured_move_tolerance since it was first seen
        secured is re-assessed AMBIGUOUS: in transit, D2)
        no violation (SECURED, ALLOWED, operator station ...):
            HOLD / RECHECK  -> RECHECK, +1 stable frame if the operator requirement
                               (if any) is met, else the counter resets; after
                               clear_stable_frames -> CLEARED (SECURED / OPERATOR_REMOVED)
            otherwise       -> CLEARED (or ALLOWED by policy)

  4. For each active track not observed this frame:
        HOLD / RECHECK      -> RECHECK, "gone" counts as a stable frame (except when
                               the guest claimed SECURED: that needs to be seen) and
                               after clear_stable_frames -> CLEARED (NOT_PRESENT /
                               OPERATOR_REMOVED)
        PENDING_WARNING     -> CLEARED NOT_PRESENT once missed > track_max_missed_frames
  5. Non-blocking tracks missed > track_max_missed_frames leave the active set
     (kept in ``resolved_tracks()`` for audit). HOLD/RECHECK never expire.

Every change of (secured_state, location, status) is recorded as an
``ArticleTransition`` in the track history and queued for ``drain_transitions()``.

Operator actions (``target_id`` = track id)
  GUEST_SECURED_ITEM / OPERATOR_REMOVED_ITEM -> RECHECK, ``operator_resolution``
    recorded; clearing then needs clear_stable_frames fresh confirming frames:
    GUEST_SECURED requires the item SECURED in an approved location,
    OPERATOR_REMOVED requires it gone or no longer associated with the held seat(s).
  FALSE_DETECTION_CONFIRMED -> requires a reason (>= 8 chars). Track CLEARED with
    source OPERATOR_CONFIRMED; history and evidence retained; later detections of
    the same track stay suppressed but are counted in the explanation.

``checks(obs, now)`` emits one ``seat.<S>.loose_article`` per configured seat and
``station.platform_objects``. Ambiguous associations HOLD every candidate seat.
A RECHECK track is reported against the seat(s)/station scope it was held on.
"""

from __future__ import annotations

import logging

from app.domain import policies as dpol
from app.domain.checks import frame_unusable_reason
from app.domain.models import (
    ArticleLocation,
    ArticleObservation,
    ArticleTrackStatus,
    ArticleTransition,
    CheckScope,
    CheckStatus,
    EvidenceRef,
    EvidenceSource,
    FrameObservation,
    LooseArticleTrack,
    OperatorAction,
    OperatorActionResult,
    OperatorActionType,
    RideConfig,
    SeatObservation,
    SecuredState,
    Severity,
    StabilityInfo,
    StationCheck,
)
from app.domain.policies import CheckContext

from . import policy as P
from .association import Association, associate
from .geometry import distance
from .policy import Assessment, assess, assess_invalid_confidence
from .taxonomy import display_name
from .tracker import TrackState, TrackStore

log = logging.getLogger(__name__)

FALSE_DETECTION_MIN_REASON = 8
# H1: FALSE_DETECTION_CONFIRMED is the operator's call, but at most this many per load cycle
# (hard-coded, not config). Every accepted confirmation counts, whatever the track's status or
# confidence (pen-test: low-confidence escalated HOLD, blocking PENDING_WARNING and RECHECK
# tracks were previously suppressible without limit).
MAX_FALSE_DETECTIONS_PER_CYCLE = 3

_LOOSE_ACTIONS = (
    OperatorActionType.GUEST_SECURED_ITEM,
    OperatorActionType.OPERATOR_REMOVED_ITEM,
    OperatorActionType.FALSE_DETECTION_CONFIRMED,
)
_ACTION_PHRASE = {
    OperatorActionType.GUEST_SECURED_ITEM: "guest secured the item",
    OperatorActionType.OPERATOR_REMOVED_ITEM: "operator removed the item",
    OperatorActionType.FALSE_DETECTION_CONFIRMED: "false detection",
}

# D2: a secured item whose bbox centre moves more than this (px, or this fraction of its
# larger side, whichever is larger) since it was first seen secured is "in transit".
SECURED_MOVE_TOLERANCE_PX = 12.0
SECURED_MOVE_TOLERANCE_FRAC = 0.25


def secured_move_tolerance(o: ArticleObservation) -> float:
    b = o.bbox
    return max(SECURED_MOVE_TOLERANCE_PX, SECURED_MOVE_TOLERANCE_FRAC * max(b.x2 - b.x1, b.y2 - b.y1))


Triple = tuple[SecuredState | None, ArticleLocation | None, ArticleTrackStatus | None]


def _valid_obs(o: ArticleObservation) -> bool:
    """Every confidence on the observation is a finite number in [0, 1]."""
    return dpol.valid_conf(o.confidence) and dpol.valid_conf(o.raw_confidence) and dpol.valid_conf(o.containment_conf)


class LooseArticleEngineImpl:
    """Implements ``app.domain.interfaces.LooseArticleEngine`` for one camera."""

    def __init__(self, config: RideConfig, camera_id: str) -> None:
        self.config = config
        self.camera_id = camera_id
        self.camera = config.camera(camera_id)  # KeyError for unknown camera: fail loudly
        self.policy = config.loose_articles
        self.t = self.policy.thresholds
        self.store = TrackStore(self.t.track_iou_match, self.t.track_max_missed_frames)
        self._last_frame_key: tuple | None = None
        self._frame_id = 0
        self._now = 0.0
        self._transitions: list[tuple[str, ArticleTransition]] = []
        self._last_capture: float | None = None  # capture time of the last usable frame (M4)
        self._unusable: str | None = None  # why the current frame is not evidence (C1)
        self._seats: list[SeatObservation] = []
        self._false_detections = 0  # accepted this cycle (H1 cap, every status)
        # escalation window (H2): violations within the last W usable frames
        self._window = max(self.t.escalate_after_frames, 1) + self.t.track_max_missed_frames

    # ------------------------------------------------------------------ public API

    def reset(self) -> None:
        """Forget all tracks (new run / new cycle). Pending transitions are dropped."""
        self.store.clear()
        self._last_frame_key = None
        self._last_capture = None
        self._false_detections = 0
        self._transitions.clear()

    def new_cycle(self) -> None:
        """Start of a new load cycle (called via StationEvaluator.reset_cycle)."""
        self.store.end_cycle()
        self._last_frame_key = None
        self._false_detections = 0

    def tracks(self) -> list[LooseArticleTrack]:
        """Copies of the active tracks (blocking, pending, recently cleared/allowed)."""
        return [st.track.model_copy(deep=True) for st in self.store.active.values()]

    def resolved_tracks(self) -> list[LooseArticleTrack]:
        """Copies of expired tracks retained for audit (most recent last)."""
        return [st.track.model_copy(deep=True) for st in self.store.resolved]

    def update(self, obs: FrameObservation, now: float) -> list[LooseArticleTrack]:
        key = dpol.observation_key(obs)
        if key == self._last_frame_key:
            return self.tracks()  # re-evaluation of the same frame: no fresh evidence
        self._last_frame_key = key
        self._frame_id = obs.frame_id
        self._now = now
        # C1 / M4: is this frame temporal evidence? (fresh, own camera, quality, model, and a
        # strictly later capture time than the last usable frame)
        unusable = frame_unusable_reason(CheckContext(obs, self.config, self.camera, now))
        capture = dpol.capture_time(obs)
        if unusable is None and (
            capture is None or (self._last_capture is not None and capture <= self._last_capture)
        ):
            unusable = "capture time is not later than the previous frame (repeated or out-of-order capture)"
        if unusable is None:
            self._last_capture = capture
        self._unusable = unusable
        self._seats = list(obs.seats)
        seat_obs = {s.seat_id: s for s in obs.seats}
        for st in self.store.active.values():
            st.seen_this_frame = False

        observations = [
            a for a in obs.articles if not _valid_obs(a) or a.confidence >= self.t.detect_min_conf
        ]
        matches = self.store.match(observations)
        for o, st in zip(observations, matches, strict=True):
            assoc = associate(o, self.camera, seat_obs, self.t)
            a = assess(o, assoc, self.policy) if _valid_obs(o) else assess_invalid_confidence(o, assoc, self.policy)
            new = st is None
            if st is None:
                st = self._create(o, now)
            a = self._guard_secured_motion(st, o, assoc, a)
            self._observe(st, o, assoc, a, obs.frame_id, now, new=new)

        for st in list(self.store.active.values()):
            if not st.seen_this_frame:
                self._missed(st, obs.frame_id, now)
        self.store.expire()
        return self.tracks()

    def checks(self, obs: FrameObservation, now: float) -> list[StationCheck]:
        seat_obs = {s.seat_id: s for s in obs.seats}
        by_seat: dict[str, list[TrackState]] = {}
        station: list[TrackState] = []
        for st in self.store.active.values():
            seats, is_station = self._scope(st)
            for sid in seats:
                by_seat.setdefault(sid, []).append(st)
            if is_station:
                station.append(st)
        out = [
            self._seat_check(sid, by_seat.get(sid, []), seat_obs.get(sid), obs, now)
            for sid in self.config.seat_ids()
        ]
        out.append(self._platform_check(station, obs, now))
        return out

    def drain_transitions(self) -> list[tuple[str, ArticleTransition]]:
        out, self._transitions = self._transitions, []
        return out

    def blocking_pending(self) -> list[str]:
        return [
            st.track_id
            for st in self.store.active.values()
            if st.track.status == ArticleTrackStatus.PENDING_WARNING
            and not st.suppressed
            and (st.blocking_capable or st.pending_blocking)
        ]

    def apply_operator_action(self, action: OperatorAction, now: float) -> OperatorActionResult:
        def reject(msg: str) -> OperatorActionResult:
            return OperatorActionResult(accepted=False, message=msg, action=action)

        if action.action_type not in _LOOSE_ACTIONS:
            return reject(f"{action.action_type.value} is not a loose-article action")
        if not action.target_id:
            return reject("target_id (article track id) is required")
        st = self.store.get(action.target_id)
        if st is None:
            return reject(f"unknown or inactive article track {action.target_id!r}")
        tr = st.track
        name = display_name(tr.article_class)

        if action.action_type == OperatorActionType.FALSE_DETECTION_CONFIRMED:
            reason = (action.reason or "").strip()
            if len(reason) < FALSE_DETECTION_MIN_REASON:
                return reject(
                    f"FALSE_DETECTION_CONFIRMED requires a typed reason of at least "
                    f"{FALSE_DETECTION_MIN_REASON} characters"
                )
            if st.suppressed:
                return reject(f"track {tr.track_id} is already confirmed as a false detection")
            if self._false_detections >= MAX_FALSE_DETECTIONS_PER_CYCLE:
                log.warning(
                    "FALSE_DETECTION_CONFIRMED refused on %s (%s, confidence %.2f): cap of %d per cycle reached",
                    tr.track_id, tr.status.value, tr.confidence, MAX_FALSE_DETECTIONS_PER_CYCLE,
                )
                return reject(
                    f"False-detection refused: limit of {MAX_FALSE_DETECTIONS_PER_CYCLE} false-detection "
                    f"confirmations per load cycle reached — resolve {tr.track_id} "
                    "with guest secured / operator removed"
                )
            self._false_detections += 1
            log.warning(
                "FALSE_DETECTION_CONFIRMED on %s %s (confidence %.2f, blocks_dispatch=%s) by %s (%d/%d this cycle): %s",
                tr.status.value, tr.track_id, tr.confidence, tr.blocks_dispatch, action.operator_id,
                self._false_detections, MAX_FALSE_DETECTIONS_PER_CYCLE, reason,
            )
            prev = self._triple(st)
            st.suppressed = True
            st.false_reason = reason
            st.pending_resolution = None
            st.violation_frames = 0
            st.violation_window.clear()
            st.pending_blocking = False
            tr.status = ArticleTrackStatus.CLEARED
            tr.secured_state = SecuredState.NOT_PRESENT
            tr.blocks_dispatch = False
            tr.source = EvidenceSource.OPERATOR_CONFIRMED
            tr.operator_resolution = OperatorActionType.FALSE_DETECTION_CONFIRMED
            tr.policy_rule = P.R_FALSE_DETECTION
            tr.needs_human_confirmation = False
            tr.clear_actions = []
            tr.stable_clear_frames = 0
            st.false_at = now
            tr.explanation = self._suppressed_explanation(st)
            self._record(st, prev, now, f"operator {action.operator_id} confirmed false detection: {reason}")
            return OperatorActionResult(
                accepted=True,
                message=f"{name.capitalize()} {tr.track_id} marked as false detection; evidence retained",
                action=action,
            )

        # GUEST_SECURED_ITEM / OPERATOR_REMOVED_ITEM
        if st.suppressed:
            return reject(f"track {tr.track_id} was confirmed as a false detection")
        if tr.status not in (
            ArticleTrackStatus.HOLD,
            ArticleTrackStatus.PENDING_WARNING,
            ArticleTrackStatus.RECHECK,
        ):
            return reject(f"track {tr.track_id} is {tr.status.value}; nothing to resolve")
        prev = self._triple(st)
        if tr.status == ArticleTrackStatus.PENDING_WARNING:
            st.hold_seats = list(st.current_seats)
            st.hold_station = not st.current_seats
            st.hold_reason = tr.explanation
        st.pending_blocking = False
        st.pending_resolution = action.action_type
        tr.operator_resolution = action.action_type
        tr.status = ArticleTrackStatus.RECHECK
        tr.stable_clear_frames = 0
        tr.blocks_dispatch = True
        tr.policy_rule = P.R_RECHECK
        tr.clear_actions = self._recheck_actions(st)
        tr.explanation = (
            f"Operator reported {_ACTION_PHRASE[action.action_type]} — awaiting "
            f"{self.t.clear_stable_frames} fresh confirming frames (0/{self.t.clear_stable_frames}); "
            f"was: {st.hold_reason}"
        )
        self._record(
            st, prev, now, f"operator {action.operator_id}: {action.action_type.value} — verification started"
        )
        return OperatorActionResult(
            accepted=True,
            message=(
                f"{name.capitalize()} {tr.track_id}: {_ACTION_PHRASE[action.action_type]} recorded; "
                f"verifying with {self.t.clear_stable_frames} fresh frames"
            ),
            action=action,
        )

    # ------------------------------------------------------------------ tracking

    def _guard_secured_motion(
        self, st: TrackState, o: ArticleObservation, assoc: Association, a: Assessment
    ) -> Assessment:
        """D2: a SECURED claim is only trusted for an item at rest.

        The bbox centre at which the track was first assessed SECURED is its anchor. If a
        later SECURED assessment is more than ``secured_move_tolerance`` away, the item is in
        transit (being carried out of / into a container while the detector still reports
        the container): it is re-assessed AMBIGUOUS (blocking for HOLD classes) and
        re-anchored, so it must be seen at rest again, through RECHECK, before it clears.
        """
        if a.secured_state != SecuredState.SECURED or not _valid_obs(o):
            st.secured_anchor = None
            return a
        centre = (o.bbox.cx, o.bbox.cy)
        anchor = st.secured_anchor
        if anchor is None:
            st.secured_anchor = centre
            return a
        moved = distance(centre, anchor)
        if moved <= secured_move_tolerance(o):
            return a
        st.secured_anchor = centre
        return assess(o, assoc, self.policy, moved_px=moved)

    def _create(self, o: ArticleObservation, now: float) -> TrackState:
        conf = o.confidence if _valid_obs(o) else 0.0
        tr = LooseArticleTrack(
            track_id=self.store.new_id(),
            article_class=o.article_class,
            raw_label=o.raw_label,
            secured_state=SecuredState.AMBIGUOUS,
            location=ArticleLocation.UNKNOWN,
            status=ArticleTrackStatus.PENDING_WARNING,
            confidence=conf,
            first_seen=now,
            last_seen=now,
            persistence_frames=0,
            blocks_dispatch=False,
            policy_rule=P.R_PENDING,
            explanation="",
            source=o.source,
            source_object_id=o.track_hint,
        )
        st = TrackState(track=tr)
        self.store.add(st)
        return st

    def _observe(
        self,
        st: TrackState,
        o: ArticleObservation,
        assoc: Association,
        a: Assessment,
        frame_id: int,
        now: float,
        new: bool,
    ) -> None:
        tr = st.track
        prev: Triple = (None, None, None) if new else self._triple(st)
        st.seen_this_frame = True
        st.missed = 0
        tr.persistence_frames += 1
        tr.last_seen = now
        valid = _valid_obs(o)
        conf = o.confidence if valid else 0.0  # never store NaN/inf (ordering, JSON)
        tr.bbox = o.bbox
        tr.confidence = conf
        tr.raw_label = o.raw_label
        if o.track_hint and not st.suppressed:  # H1: a suppressed track's identity never changes
            tr.source_object_id = o.track_hint
        tr.evidence_frame_id = frame_id
        st.push_confidence(now, conf)

        if st.suppressed:
            st.suppressed_detections += 1
            tr.explanation = self._suppressed_explanation(st)
            return

        st.blocking_capable = a.blocking
        st.current_seats = assoc.seats
        tr.seat_id = assoc.seat_id
        tr.candidate_seats = list(assoc.candidate_seats)
        tr.car, tr.row = assoc.car, assoc.row
        tr.zone_id, tr.zone_type = assoc.zone_id, assoc.zone_type
        tr.rider_track_id = assoc.rider_track_id
        tr.location = a.location
        tr.secured_state = a.secured_state
        tr.source = o.source
        status = None if new else tr.status
        reason = ""

        blocking_violation = a.violation and a.blocking
        usable = self._unusable is None
        if not blocking_violation:
            self._push_window(st, a.violation)
            needs_verify = status in (ArticleTrackStatus.HOLD, ArticleTrackStatus.RECHECK) or (
                status == ArticleTrackStatus.PENDING_WARNING and st.pending_blocking
            )
            if needs_verify:
                ok, why = self._resolution_ok(st, a, assoc, present=True)
                if not usable:
                    ok, why = False, f"frame not usable as evidence ({self._unusable})"
                tr.stable_clear_frames = tr.stable_clear_frames + 1 if ok else 0
                if tr.stable_clear_frames >= self.t.clear_stable_frames:
                    self._finish_clear(st, a, present=True)
                    reason = f"cleared after {self.t.clear_stable_frames} stable frames: {why}"
                elif status == ArticleTrackStatus.PENDING_WARNING:
                    self._set_pending_verifying(st, why)
                    reason = ""
                else:
                    self._set_recheck(st, why)
                    reason = f"verifying clear: {why}"
            else:
                tr.stable_clear_frames = 0
                st.pending_resolution = None
                self._set_settled(st, a)
                reason = a.explanation
        else:
            tr.stable_clear_frames = 0
            self._push_window(st, True)
            # malformed confidence = unverifiable evidence: HOLD now, never "pending low confidence"
            immediate = (not valid) or o.confidence >= self.t.immediate_hold_conf
            if status == ArticleTrackStatus.HOLD:
                self._set_hold(st, a, escalated=st.escalated)
                reason = a.explanation
            elif status == ArticleTrackStatus.RECHECK:
                st.pending_resolution = None
                self._set_hold(st, a, escalated=False, contradicted=True)
                reason = "fresh evidence contradicts resolution: " + a.explanation
            elif immediate:
                self._set_hold(st, a, escalated=False)
                reason = "immediate HOLD: " + a.explanation
            elif st.violation_frames >= self.t.escalate_after_frames:
                self._set_hold(st, a, escalated=True)
                reason = f"escalated after {st.violation_frames} frames: " + a.explanation
            else:
                self._set_pending(st, a)
                reason = "low confidence, pending: " + a.explanation
            if tr.status == ArticleTrackStatus.HOLD:
                st.hold_seats = assoc.seats
                st.hold_station = not assoc.associated
                st.hold_reason = a.explanation
        self._record(st, prev, now, reason, frame_id=frame_id)

    def _missed(self, st: TrackState, frame_id: int, now: float) -> None:
        tr = st.track
        blocking_pending = tr.status == ArticleTrackStatus.PENDING_WARNING and st.pending_blocking
        if self._unusable is not None:
            # C1: a frame the evaluator rejects (stale / failed / dark / occluded / wrong camera /
            # model down / repeated capture) says nothing about whether the item is gone. Expiry
            # and escalation counters freeze; clear progress resets.
            if st.suppressed:
                return
            if tr.status in (ArticleTrackStatus.HOLD, ArticleTrackStatus.RECHECK) or blocking_pending:
                prev = self._triple(st)
                tr.stable_clear_frames = 0
                why = f"frame not usable as evidence ({self._unusable})"
                if blocking_pending:
                    self._set_pending_verifying(st, why)
                else:
                    self._set_recheck(st, why)
                self._record(st, prev, now, f"verifying clear: {why}", frame_id=frame_id)
            return
        st.missed += 1
        self._push_window(st, False)
        if st.suppressed:
            return
        prev = self._triple(st)
        reason = ""
        if tr.status in (ArticleTrackStatus.HOLD, ArticleTrackStatus.RECHECK) or blocking_pending:
            ok, why = self._resolution_ok(st, None, None, present=False)
            if ok:
                # Absence only counts where the implicated seat(s) were actually seen (C1).
                seats = st.current_seats if blocking_pending else st.hold_seats
                problems = [
                    p for sid in seats
                    if (p := dpol.seat_clear_evidence_reason(sid, self._seats, self.config, self.camera))
                ]
                if problems:
                    ok, why = False, "item not detected but " + "; ".join(problems)
            tr.stable_clear_frames = tr.stable_clear_frames + 1 if ok else 0
            if tr.stable_clear_frames >= self.t.clear_stable_frames:
                self._finish_clear(st, None, present=False)
                reason = f"cleared after {self.t.clear_stable_frames} stable frames: {why}"
            elif blocking_pending:
                self._set_pending_verifying(st, why)
                reason = ""
            else:
                self._set_recheck(st, why)
                reason = f"verifying clear: {why}"
        elif tr.status == ArticleTrackStatus.PENDING_WARNING and st.missed > self.t.track_max_missed_frames:
            tr.status = ArticleTrackStatus.CLEARED
            tr.secured_state = SecuredState.NOT_PRESENT
            tr.blocks_dispatch = False
            tr.policy_rule = P.R_CLEARED
            tr.needs_human_confirmation = False
            tr.clear_actions = []
            tr.explanation = f"Not seen for {st.missed} frames — pending warning withdrawn"
            reason = tr.explanation
        if reason:
            self._record(st, prev, now, reason, frame_id=frame_id)

    # ------------------------------------------------------------------ state setters

    def _push_window(self, st: TrackState, violation: bool) -> None:
        """H2 leaky escalation window: violations among the last W *usable* frames.

        A miss no longer resets the count (a 1-frame dropout pattern used to keep a
        medium-confidence item PENDING forever); it only ages old hits out of the window.
        Unusable frames neither add nor age.
        """
        if self._unusable is not None:
            return
        st.violation_window.append(violation)
        if len(st.violation_window) > self._window:
            del st.violation_window[: len(st.violation_window) - self._window]
        st.violation_frames = sum(st.violation_window)

    def _set_pending_verifying(self, st: TrackState, why: str) -> None:
        """Blocking PENDING_WARNING not currently observed in violation: it stays pending (and
        refuses CONFIRM / DISPATCH) until clear_stable_frames usable confirming frames (H2)."""
        tr = st.track
        tr.status = ArticleTrackStatus.PENDING_WARNING
        tr.blocks_dispatch = False
        tr.policy_rule = P.R_PENDING
        tr.needs_human_confirmation = True
        tr.explanation = (
            f"Pending warning — verifying clear: {tr.stable_clear_frames}/{self.t.clear_stable_frames} "
            f"usable frames — {why}; was: {st.hold_reason}"
        )

    def _set_hold(self, st: TrackState, a: Assessment, escalated: bool, contradicted: bool = False) -> None:
        tr = st.track
        st.escalated = escalated
        st.pending_blocking = False
        tr.status = ArticleTrackStatus.HOLD
        tr.blocks_dispatch = True
        tr.policy_rule = P.R_ESCALATED if escalated else a.rule_id
        text = a.explanation
        if escalated:
            text += f" — escalated to HOLD after persisting {self.t.escalate_after_frames} frames"
        if contradicted:
            text += " — fresh evidence contradicts the reported resolution"
        tr.explanation = text
        tr.clear_actions = list(a.clear_actions)
        tr.needs_human_confirmation = a.needs_human_confirmation

    def _set_pending(self, st: TrackState, a: Assessment) -> None:
        tr = st.track
        st.escalated = False
        st.pending_blocking = True
        tr.status = ArticleTrackStatus.PENDING_WARNING
        tr.blocks_dispatch = False
        tr.policy_rule = P.R_PENDING
        st.hold_reason = a.explanation
        tr.explanation = (
            f"{a.explanation} — low confidence (< {self.t.immediate_hold_conf:.2f}); pending "
            f"{st.violation_frames}/{self.t.escalate_after_frames} frames before HOLD"
        )
        tr.clear_actions = list(a.clear_actions)
        tr.needs_human_confirmation = True

    def _set_settled(self, st: TrackState, a: Assessment) -> None:
        """No blocking violation and nothing to verify: CLEARED / ALLOWED / non-blocking warning."""
        tr = st.track
        st.escalated = False
        st.pending_blocking = False
        tr.blocks_dispatch = False
        tr.policy_rule = a.rule_id
        tr.explanation = a.explanation
        tr.needs_human_confirmation = a.needs_human_confirmation
        tr.clear_actions = list(a.clear_actions)
        if a.violation:  # WARN policy / demoted: non-blocking, never escalates
            tr.status = ArticleTrackStatus.PENDING_WARNING
        elif a.rule_id in (P.R_ALLOW, P.R_OPERATOR_STATION):
            tr.status = ArticleTrackStatus.ALLOWED
        else:
            tr.status = ArticleTrackStatus.CLEARED

    def _set_recheck(self, st: TrackState, why: str) -> None:
        tr = st.track
        tr.status = ArticleTrackStatus.RECHECK
        tr.blocks_dispatch = True
        tr.policy_rule = P.R_RECHECK
        tr.clear_actions = self._recheck_actions(st)
        op = ""
        if st.pending_resolution is not None:
            op = f"; operator reported {_ACTION_PHRASE[st.pending_resolution]}"
        tr.needs_human_confirmation = st.pending_resolution == OperatorActionType.GUEST_SECURED_ITEM and (
            not st.seen_this_frame
        )
        tr.explanation = (
            f"Verifying clear: {tr.stable_clear_frames}/{self.t.clear_stable_frames} stable frames — "
            f"{why}{op}; was: {st.hold_reason}"
        )

    def _finish_clear(self, st: TrackState, a: Assessment | None, present: bool) -> None:
        tr = st.track
        req = st.pending_resolution
        if a is not None and a.secured_state == SecuredState.SECURED:
            tr.secured_state = SecuredState.SECURED
        elif req == OperatorActionType.OPERATOR_REMOVED_ITEM:
            tr.secured_state = SecuredState.OPERATOR_REMOVED
        elif not present:
            tr.secured_state = SecuredState.NOT_PRESENT
        st.pending_resolution = None
        st.escalated = False
        st.pending_blocking = False
        st.violation_window.clear()
        st.violation_frames = 0
        # restart the expiry window so the CLEARED state stays visible for a few frames
        st.missed = 0
        tr.blocks_dispatch = False
        tr.needs_human_confirmation = False
        tr.clear_actions = []
        if a is not None and a.violation:  # e.g. non-blocking WARN policy now applies
            tr.status = ArticleTrackStatus.PENDING_WARNING
            tr.policy_rule = a.rule_id
            tr.explanation = a.explanation
            return
        if a is not None and a.rule_id in (P.R_ALLOW, P.R_OPERATOR_STATION):
            tr.status = ArticleTrackStatus.ALLOWED
        else:
            tr.status = ArticleTrackStatus.CLEARED
        tr.policy_rule = P.R_SECURED if tr.secured_state == SecuredState.SECURED else P.R_CLEARED
        state_txt = {
            SecuredState.SECURED: "secured in an approved location",
            SecuredState.OPERATOR_REMOVED: "removed by operator",
            SecuredState.NOT_PRESENT: "no longer present",
        }.get(tr.secured_state, "no longer associated with the held seat")
        resolution = ""
        if tr.operator_resolution in (
            OperatorActionType.GUEST_SECURED_ITEM,
            OperatorActionType.OPERATOR_REMOVED_ITEM,
        ):
            resolution = f" (operator reported {_ACTION_PHRASE[tr.operator_resolution]}, visually confirmed)"
        tr.explanation = (
            f"Cleared: {display_name(tr.article_class)} {state_txt} for "
            f"{self.t.clear_stable_frames} consecutive fresh frames{resolution}; was: {st.hold_reason}"
        )

    # ------------------------------------------------------------------ helpers

    def _resolution_ok(
        self, st: TrackState, a: Assessment | None, assoc: Association | None, present: bool
    ) -> tuple[bool, str]:
        req = st.pending_resolution
        if not present:
            if req == OperatorActionType.GUEST_SECURED_ITEM:
                return (
                    False,
                    "item not visible; awaiting visual confirmation it is secured in an approved location",
                )
            return True, "item no longer detected"
        assert a is not None and assoc is not None
        if req == OperatorActionType.GUEST_SECURED_ITEM:
            if (
                a.secured_state == SecuredState.SECURED
                and a.location in self.policy.approved_secured_locations
            ):
                return True, f"secured {P.LOCATION_PHRASE[a.location]}"
            return False, f"not yet confirmed secured ({P.LOCATION_PHRASE[a.location]})"
        if req == OperatorActionType.OPERATOR_REMOVED_ITEM:
            overlap = sorted(set(assoc.seats) & set(st.hold_seats))
            if overlap:
                return False, f"still associated with {', '.join(overlap)}"
            return True, "no longer associated with the held seat"
        if a.secured_state == SecuredState.SECURED:
            return True, f"secured {P.LOCATION_PHRASE[a.location]}"
        if not assoc.associated:
            return True, f"no longer associated with a rider ({P.LOCATION_PHRASE[a.location]})"
        return True, a.explanation

    def _recheck_actions(self, st: TrackState) -> list[str]:
        if st.pending_resolution == OperatorActionType.GUEST_SECURED_ITEM:
            return ["Keep item visible in approved storage until verification completes"]
        if st.pending_resolution == OperatorActionType.OPERATOR_REMOVED_ITEM:
            return ["Keep item away from the seat until verification completes"]
        return ["Wait for stable verification frames"]

    def _suppressed_explanation(self, st: TrackState) -> str:
        tr = st.track
        return (
            f"Operator confirmed false detection ('{st.false_reason}') at t={st.false_at:.1f}; "
            f"original evidence retained (first seen t={tr.first_seen:.1f}, "
            f"{tr.persistence_frames - st.suppressed_detections} frames before confirmation, "
            f"peak confidence {st.peak_conf:.2f}, {len(tr.history)} transitions); "
            f"{st.suppressed_detections} further detections suppressed"
        )

    def _scope(self, st: TrackState) -> tuple[list[str], bool]:
        if st.track.status == ArticleTrackStatus.RECHECK:
            return list(st.hold_seats), st.hold_station
        return list(st.current_seats), not st.current_seats

    @staticmethod
    def _triple(st: TrackState) -> Triple:
        return (st.track.secured_state, st.track.location, st.track.status)

    def _record(
        self, st: TrackState, prev: Triple, now: float, reason: str, frame_id: int | None = None
    ) -> None:
        tr = st.track
        cur = (tr.secured_state, tr.location, tr.status)
        if cur == prev:
            return
        transition = ArticleTransition(
            t=now,
            frame_id=self._frame_id if frame_id is None else frame_id,
            from_state=prev[0],
            to_state=tr.secured_state,
            from_location=prev[1],
            to_location=tr.location,
            from_status=prev[2],
            to_status=tr.status,
            reason=reason or tr.explanation,
        )
        st.push_transition(transition)
        self._transitions.append((tr.track_id, transition))

    # ------------------------------------------------------------------ checks

    def _base_check(self, **kw) -> StationCheck:
        status: CheckStatus = kw["status"]
        kw.setdefault("raw_status", status)
        kw.setdefault("policy_version", self.config.policy_version)
        return StationCheck(**kw)

    def _evidence(self, sts: list[TrackState], frame_id: int, note: str | None) -> EvidenceRef:
        return EvidenceRef(
            frame_id=max((st.track.evidence_frame_id or frame_id for st in sts), default=frame_id),
            bboxes=[st.track.bbox for st in sts if st.track.bbox is not None],
            object_ids=[st.track_id for st in sts],
            note=note,
        )

    def _summarise(
        self,
        sts: list[TrackState],
        *,
        check_id: str,
        name: str,
        scope: CheckScope,
        kind: str,
        subject_id: str | None,
        obs: FrameObservation,
        now: float,
        occluded_note: str | None,
        pass_text: str,
        pass_rule: str,
    ) -> StationCheck:
        common = dict(
            check_id=check_id,
            name=name,
            scope=scope,
            kind=kind,
            subject_id=subject_id,
            timestamp=now,
            frame_id=obs.frame_id,
        )
        live = [st for st in sts if not st.suppressed]
        holds = [st for st in live if st.track.status == ArticleTrackStatus.HOLD]
        rechecks = [st for st in live if st.track.status == ArticleTrackStatus.RECHECK]
        pendings = [st for st in live if st.track.status == ArticleTrackStatus.PENDING_WARNING]

        def cands(group: list[TrackState]) -> list[str]:
            out: set[str] = set()
            for st in group:
                if len(st.track.candidate_seats) > 1:
                    out.update(st.track.candidate_seats)
                if st.track.status == ArticleTrackStatus.RECHECK and len(st.hold_seats) > 1:
                    out.update(st.hold_seats)
            return sorted(out)

        if holds:
            critical = any(st.track.secured_state == SecuredState.UNSECURED for st in holds)
            primary = max(holds, key=lambda s: (s.track.confidence, s.track_id))
            return self._base_check(
                **common,
                status=CheckStatus.HOLD,
                severity=Severity.CRITICAL if critical else Severity.WARNING,
                confidence=round(primary.track.confidence, 4),
                source=primary.track.source,
                explanation="; ".join(st.track.explanation for st in holds),
                recommended_action=" / ".join(primary.track.clear_actions)
                or "Inspect and secure the article",
                blocks_dispatch=True,
                rule_id=primary.track.policy_rule,
                evidence=self._evidence(holds, obs.frame_id, f"{len(holds)} loose article(s) holding"),
                candidate_seats=cands(holds),
            )
        if occluded_note is not None:
            return self._base_check(
                **common,
                status=CheckStatus.UNKNOWN,
                severity=Severity.WARNING,
                confidence=None,
                source=obs.source,
                explanation=occluded_note,
                recommended_action="Clear the obstruction or verify the seat visually",
                blocks_dispatch=True,
                rule_id=P.R_COVERAGE if "not covered" in occluded_note else P.R_OCCLUSION,
                evidence=EvidenceRef(frame_id=obs.frame_id, note=occluded_note),
            )
        if rechecks:
            primary = min(rechecks, key=lambda s: (s.track.stable_clear_frames, s.track_id))
            return self._base_check(
                **common,
                status=CheckStatus.WARN,
                severity=Severity.WARNING,
                confidence=round(primary.track.confidence, 4),
                source=primary.track.source,
                explanation="; ".join(st.track.explanation for st in rechecks),
                recommended_action=" / ".join(primary.track.clear_actions),
                blocks_dispatch=True,
                rule_id=P.R_RECHECK,
                stability=StabilityInfo(
                    consecutive_pass=primary.track.stable_clear_frames,
                    required=self.t.clear_stable_frames,
                    verifying=True,
                ),
                evidence=self._evidence(rechecks, obs.frame_id, "verifying article resolution"),
                candidate_seats=cands(rechecks),
            )
        if pendings:
            primary = max(pendings, key=lambda s: (s.track.confidence, s.track_id))
            return self._base_check(
                **common,
                status=CheckStatus.WARN,
                severity=Severity.WARNING,
                confidence=round(primary.track.confidence, 4),
                source=primary.track.source,
                explanation="; ".join(st.track.explanation for st in pendings),
                recommended_action=" / ".join(primary.track.clear_actions) or "Visually confirm the article",
                blocks_dispatch=False,
                rule_id=primary.track.policy_rule,
                evidence=self._evidence(pendings, obs.frame_id, "pending loose-article warning"),
                candidate_seats=cands(pendings),
            )
        # PASS (possibly with allowed / secured / suppressed articles noted)
        notes = [st for st in sts if st.seen_this_frame]
        suppressed = [st for st in notes if st.suppressed]
        text = pass_text
        if notes:
            text += " — " + "; ".join(st.track.explanation for st in notes)
        source = EvidenceSource.OPERATOR_CONFIRMED if suppressed else obs.source
        return self._base_check(
            **common,
            status=CheckStatus.PASS,
            severity=Severity.INFO,
            confidence=None,
            source=source,
            explanation=text,
            recommended_action="None",
            blocks_dispatch=False,
            rule_id=P.R_FALSE_DETECTION if suppressed else pass_rule,
            evidence=self._evidence(notes, obs.frame_id, None)
            if notes
            else EvidenceRef(frame_id=obs.frame_id),
        )

    def _seat_check(
        self,
        sid: str,
        sts: list[TrackState],
        seat: SeatObservation | None,
        obs: FrameObservation,
        now: float,
    ) -> StationCheck:
        note = None
        if sid not in self.camera.seat_regions:
            note = f"Seat {sid} not covered by camera {self.camera_id} — loose articles cannot be verified"
        elif seat is not None and not dpol.valid_conf(seat.occlusion_fraction):
            note = (
                f"Seat {sid} occlusion unknown (invalid occlusion fraction {seat.occlusion_fraction!r}) — "
                "loose articles cannot be verified"
            )
        elif (
            seat is not None
            and seat.occluded
            and dpol.occlusion_at_limit(seat.occlusion_fraction, self.config.confidence.max_occlusion_fraction)
        ):
            # >= the limit: same boundary as seat_occlusion_reason and the simulator (DECISIONS #32).
            note = (
                f"Seat {sid} view occluded ({seat.occlusion_fraction:.0%} >= "
                f"{self.config.confidence.max_occlusion_fraction:.0%}) — loose articles cannot be verified"
            )
        return self._summarise(
            sts,
            check_id=f"seat.{sid}.loose_article",
            name=f"Loose articles — {sid}",
            scope=CheckScope.SEAT,
            kind="loose_article",
            subject_id=sid,
            obs=obs,
            now=now,
            occluded_note=note,
            pass_text="No loose articles associated",
            pass_rule=P.R_PASS,
        )

    def _platform_check(self, sts: list[TrackState], obs: FrameObservation, now: float) -> StationCheck:
        return self._summarise(
            sts,
            check_id="station.platform_objects",
            name="Platform / restricted-zone objects",
            scope=CheckScope.STATION,
            kind="platform_objects",
            subject_id=None,
            obs=obs,
            now=now,
            occluded_note=None,
            pass_text="No unattended objects on platform, exit path or restricted zone",
            pass_rule=P.R_PLATFORM_PASS,
        )
