"""StationEvaluator: observation -> EvaluationResult (implements interfaces.Evaluator)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from app.domain import policies as pol
from app.domain.checks import (
    SEAT_KIND_ORDER,
    CheckContext,
    compute_station_checks,
    failsafe_article_checks,
    frame_unusable_reason,
    operator_gesture_seen,
    seat_check_id,
)
from app.domain.interfaces import LooseArticleEngine
from app.domain.models import (
    ArticleTransition,
    BeltState,
    CheckScope,
    CheckStatus,
    CheckTransition,
    EvaluationResult,
    EvidenceRef,
    EvidenceSource,
    FrameObservation,
    GateState,
    LooseArticleTrack,
    Occupancy,
    OperatorAction,
    OperatorActionResult,
    OperatorActionType,
    Posture,
    RestraintState,
    RideConfig,
    RunMode,
    SeatView,
    StabilityInfo,
    StationCheck,
    parse_seat_id,
)
from app.domain.ranking import rank_blocking, seat_summary
from app.domain.stability import CheckStabilizer

ARTICLE_ACTIONS = frozenset({
    OperatorActionType.GUEST_SECURED_ITEM,
    OperatorActionType.OPERATOR_REMOVED_ITEM,
    OperatorActionType.FALSE_DETECTION_CONFIRMED,
})
OVERRIDE_MIN_REASON = 8
_NO_OVERRIDE_KINDS = frozenset({"camera_freshness", "camera_quality", "model_health"})
# The operator's visual check is the operator's own physical walk-and-signal: it can only be
# satisfied by performing it, never by typing an override.
_OPERATOR_KINDS = frozenset({"operator"})
# Health checks are the usability gate itself; their own PASS needs no usable-frame streak.
_HEALTH_KINDS = frozenset({"camera_freshness", "camera_quality", "model_health"})
# An override is withdrawn when the confidence behind it drops below this floor or below
# half of the confidence it was granted on (M1: the evidence degraded towards "not observed").
OVERRIDE_CONF_FLOOR = 0.2


def check_transitions(prev_state: dict[str, tuple[CheckStatus, bool]], checks: list[StationCheck],
                      obs: FrameObservation, now: float,
                      ) -> tuple[list[CheckTransition], dict[str, tuple[CheckStatus, bool]]]:
    """CheckTransitions vs the previous evaluation, keyed on (status, blocks_dispatch).

    A WARN whose ``blocks_dispatch`` flips (advisory WARN <-> verifying WARN) changes the station
    decision CLEAR <-> PENDING, so it is a transition too (WARN -> WARN, explanation says which).
    Every decision change therefore carries at least one transition (audit completeness).
    """
    out: list[CheckTransition] = []
    current: dict[str, tuple[CheckStatus, bool]] = {}
    for c in checks:
        key = (c.status, c.blocks_dispatch)
        current[c.check_id] = key
        prev = prev_state.get(c.check_id)
        if prev != key:
            out.append(CheckTransition(check_id=c.check_id, from_status=prev[0] if prev else None,
                                       to_status=c.status, t=now, frame_id=obs.frame_id,
                                       explanation=c.explanation, source=c.source, confidence=c.confidence))
    return out, current


class FailSafeArticleEngine:
    """Stand-in used when app.loose_articles is unavailable: never reports PASS."""

    available = False

    def __init__(self, config: RideConfig, camera_id: str, reason: str = "loose-article engine unavailable"):
        self.config = config
        self.camera_id = camera_id
        self.reason = reason

    def update(self, obs: FrameObservation, now: float) -> list[LooseArticleTrack]:
        return []

    def checks(self, obs: FrameObservation, now: float) -> list[StationCheck]:
        ctx = CheckContext(obs, self.config, self.config.camera(self.camera_id), now)
        return failsafe_article_checks(ctx, self.reason)

    def drain_transitions(self) -> list[tuple[str, ArticleTransition]]:
        return []

    def apply_operator_action(self, action: OperatorAction, now: float) -> OperatorActionResult:
        return OperatorActionResult(accepted=False, action=action,
                                    message=f"{action.action_type.value} rejected: {self.reason}")

    def blocking_pending(self) -> list[str]:
        return []


def _default_engine_factory(config: RideConfig, camera_id: str) -> LooseArticleEngine:
    try:
        from app.loose_articles.engine import LooseArticleEngineImpl
    except Exception as e:  # noqa: BLE001 - any import problem must fail safe
        return FailSafeArticleEngine(config, camera_id, f"loose-article engine unavailable ({type(e).__name__})")
    return LooseArticleEngineImpl(config, camera_id)


@dataclass
class _Override:
    reason: str
    operator_id: str
    t: float
    fingerprint: tuple = ()  # raw evidence the override was granted on (see _fingerprint)
    confidence: float | None = None  # check confidence at grant time


def _fingerprint(c: StationCheck, obs: FrameObservation | None, cfg: RideConfig | None = None) -> tuple:
    """The observed evidence behind a check, for "has the evidence changed since the override?".

    Seat checks use the seat's reported state for that kind (plus the occupancy and the
    contradiction flag for the occupancy check); gate checks the reported gate state(s);
    train alignment the present/aligned claim. Every check also includes its subject and the
    object ids in its evidence (persons in a zone, article tracks ...), so a new detection
    changes the fingerprint.
    """
    base: tuple = (c.subject_id, tuple(sorted((c.evidence.object_ids if c.evidence else []) or [])))
    if obs is None:
        return base
    parts = c.check_id.split(".")
    if c.scope == CheckScope.SEAT and len(parts) == 3:
        seat_id, kind = parts[1], parts[2]
        seats = [so for so in obs.seats if so.seat_id == seat_id]
        if not seats:
            return (*base, "seat-missing")
        so = seats[0]
        values = {
            "occupancy": (so.occupancy.value, bool(pol.rider_evidence(so)) if so.occupancy == Occupancy.EMPTY
                          else None),
            "restraint": (so.restraint.value, so.occupancy.value),
            "belt": (so.belt.value, so.occupancy.value),
            "posture": (so.posture.value, so.occupancy.value),
        }
        # M1: a view that became occluded beyond the limit is different evidence.
        occluded = pol.seat_occlusion_reason(so, cfg) is not None if cfg is not None else None
        return (*base, len(seats), values.get(kind, ()), occluded)
    if c.kind == "gate" and c.subject_id:
        return (*base, tuple(sorted(g.state.value for g in obs.gates if g.gate_id == c.subject_id)))
    if c.kind == "train_alignment":
        return (*base, obs.train.present, obs.train.aligned)
    return base


class StationEvaluator:
    def __init__(
        self,
        config: RideConfig,
        camera_id: str,
        mode: RunMode,
        article_engine: LooseArticleEngine | None = None,
        engine_factory: Callable[[RideConfig, str], LooseArticleEngine] | None = None,
    ) -> None:
        self.config = config
        self.camera_id = camera_id
        self.mode = mode
        self.camera = config.camera(camera_id)  # KeyError for an unknown camera: fail loudly
        self._injected_engine = article_engine
        self._engine_factory = engine_factory or _default_engine_factory
        self._engine: LooseArticleEngine | None = article_engine
        self.stabilizer = CheckStabilizer(config.stability.pass_stable_frames)
        self._seat_ids = config.seat_ids()
        self._reset_temporal()

    # ------------------------------------------------------------------ state

    def _reset_temporal(self) -> None:
        self.stabilizer.reset()
        self._prev_status: dict[str, tuple[CheckStatus, bool]] = {}
        self._overrides: dict[str, _Override] = {}
        self._overrides_granted = 0  # accepted this cycle (capped by MAX_OVERRIDES_PER_CYCLE)
        self._latch: tuple[int, str | None, float | None] | None = None  # (frame_id, track, conf)
        self._last_frame_key: tuple | None = None
        self._last_obs: FrameObservation | None = None
        self._last_tracks: list[LooseArticleTrack] = []
        self._last_result: EvaluationResult | None = None
        self._last_capture: float | None = None  # capture time of the last fresh usable frame
        self._stab_key: tuple | None = None  # frame key the stabilizer last advanced on
        self.last_unusable_reason: str | None = None

    def reset(self) -> None:
        """Clear all temporal state (stability, latch, overrides, engine)."""
        self._reset_temporal()
        if self._injected_engine is not None:
            reset = getattr(self._injected_engine, "reset", None)
            if callable(reset):
                reset()
        else:
            self._engine = None  # rebuilt lazily

    def reset_cycle(self) -> None:
        """Start of a new load cycle: clear the operator latch, overrides and article suppressions."""
        self._latch = None
        self._overrides.clear()
        self._overrides_granted = 0
        # Operator false-detection suppressions must not survive into the next cycle.
        new_cycle = getattr(self._engine, "new_cycle", None)
        if callable(new_cycle):
            new_cycle()

    @property
    def engine(self) -> LooseArticleEngine:
        if self._engine is None:
            try:
                self._engine = self._engine_factory(self.config, self.camera_id)
            except Exception as e:  # noqa: BLE001
                self._engine = FailSafeArticleEngine(
                    self.config, self.camera_id, f"loose-article engine failed to start ({type(e).__name__})")
        return self._engine

    @property
    def last_result(self) -> EvaluationResult | None:
        return self._last_result

    @property
    def overrides(self) -> dict[str, str]:
        return {k: v.reason for k, v in self._overrides.items()}

    # --------------------------------------------------------------- evaluate

    def evaluate(self, obs: FrameObservation, now: float) -> EvaluationResult:
        t0 = time.perf_counter()
        cfg = self.config
        ctx = CheckContext(obs, cfg, self.camera, now)
        # Same frame_id but different content (reused id) is a new frame; re-evaluating the
        # identical observation is not (stability / escalation counters must not advance).
        frame_key = pol.observation_key(obs)
        new_frame = frame_key != self._last_frame_key
        # C1: only usable frames (fresh, own camera, image quality OK, model up) are temporal
        # evidence. M4: and only a strictly later capture time is a *new* capture (one capture
        # re-sent with new frame ids / timestamps, or capture times going backwards, is not).
        unusable = frame_unusable_reason(ctx)
        usable = unusable is None
        self.last_unusable_reason = unusable
        capture = pol.capture_time(obs)
        fresh = (new_frame and usable and capture is not None
                 and (self._last_capture is None or capture > self._last_capture))
        if fresh:
            self._last_capture = capture
            self._stab_key = frame_key

        # Operator visual-check latch: only counts once loading is complete in this cycle, and
        # only from a fresh usable frame (M2: never from a frame the evaluator rejects).
        if not obs.loading_complete:
            self._latch = None
        elif self._latch is None and fresh:
            seen = operator_gesture_seen(obs, cfg)
            if seen is not None:
                self._latch = (obs.frame_id, seen.track_id, seen.gesture_conf)
        latch = self._latch
        raw = compute_station_checks(ctx, latch is not None, *(latch if latch else (None, None, None)))
        checks = [self.stabilizer.apply(c, self._stab_key, usable or c.kind in _HEALTH_KINDS,
                                        pol.stability_claim(c, obs)) for c in raw]

        article_checks, tracks, art_transitions, pending_tracks = self._article_checks(ctx, new_frame)
        checks.extend(article_checks)
        checks = [self._normalise(self._apply_override(c, obs)) for c in checks]
        checks = self._order(checks)

        transitions = self._transitions(checks, obs, now)
        seats = self._seat_views(checks, obs, tracks)
        reasons = rank_blocking(checks, self._seat_ids, cfg.station_policy.gate_ids, obs, tracks)
        pending = [c.check_id for c in checks if c.status == CheckStatus.WARN and not c.blocks_dispatch]
        pending += [f"article:{tid}" for tid in pending_tracks]

        self._last_frame_key = frame_key
        self._last_obs = obs
        result = EvaluationResult(
            frame_id=obs.frame_id, timestamp=now, decision=pol.decide(checks), checks=checks, seats=seats,
            articles=tracks, blocking_reasons=reasons, check_transitions=transitions,
            article_transitions=art_transitions, pending_warnings=pending, policy_version=cfg.policy_version,
            processing_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self._last_result = result
        return result

    def _article_checks(
        self, ctx: CheckContext, new_frame: bool
    ) -> tuple[list[StationCheck], list[LooseArticleTrack], list[tuple[str, ArticleTransition]], list[str]]:
        obs = ctx.obs
        engine = self.engine
        try:
            if new_frame:
                # update() at most once per frame_id so persistence is not double counted.
                self._last_tracks = list(engine.update(obs, ctx.now))
            checks = list(engine.checks(obs, ctx.now))
            transitions = list(engine.drain_transitions())
            pending = list(engine.blocking_pending())
        except Exception as e:  # noqa: BLE001 - engine failure must fail safe
            self._last_tracks = []
            return failsafe_article_checks(ctx, f"loose-article engine error ({type(e).__name__})"), [], [], []
        by_id = {c.check_id: c for c in checks}
        out: list[StationCheck] = []
        expected = [seat_check_id(s, "loose_article") for s in self._seat_ids] + ["station.platform_objects"]
        for cid in expected:
            c = by_id.pop(cid, None)
            seat = cid.split(".")[1] if cid.startswith("seat.") else None
            if c is None:
                out.extend(failsafe_article_checks(
                    ctx, "loose-article engine returned no result", [seat] if seat else [],
                    include_platform=seat is None))
                continue
            if seat is not None and seat not in self.camera.seat_regions:
                out.extend(failsafe_article_checks(
                    ctx, f"seat not covered by camera {self.camera_id}", [seat], include_platform=False))
                continue
            out.append(c)
        out.extend(by_id.values())  # extra engine checks are kept (never dropped silently)
        return out, list(self._last_tracks), transitions, pending

    @staticmethod
    def _normalise(c: StationCheck) -> StationCheck:
        """HOLD/UNKNOWN/FAULT always block, whatever the producer said."""
        if c.status in pol.FAILING_STATUSES and not c.blocks_dispatch:
            return c.model_copy(update={"blocks_dispatch": True})
        if c.status in (CheckStatus.PASS, CheckStatus.NOT_APPLICABLE) and c.blocks_dispatch:
            return c.model_copy(update={"blocks_dispatch": False})
        return c

    def _apply_override(self, c: StationCheck, obs: FrameObservation | None = None) -> StationCheck:
        ov = self._overrides.get(c.check_id)
        if ov is None:
            return c
        # An override covers exactly the UNKNOWN evidence it was granted on. Any change of the
        # raw status (to HOLD/FAULT, but also PASS/WARN/N/A) or of the observed value behind the
        # check (e.g. lap bar LOCKED@0.5 -> OPEN@0.55, still UNKNOWN) withdraws it.
        why = None
        if c.raw_status != CheckStatus.UNKNOWN or c.status != CheckStatus.UNKNOWN:
            why = f"vision now reports {c.raw_status.value}"
        elif _fingerprint(c, obs, self.config) != ov.fingerprint:
            why = "the observed evidence changed since the override was granted"
        else:
            # M1: the evidence degraded (not observed any more, placeholder model, malformed or
            # collapsed confidence, view occluded beyond the limit): the override no longer
            # covers "degraded-but-real evidence of a safe state".
            refusal = self._override_evidence_refusal(c, obs)
            if refusal is not None:
                why = f"the check now {refusal}"
            elif self._confidence_collapsed(c.confidence, ov.confidence):
                why = f"the confidence behind it dropped to {pol.fmt_conf(c.confidence)}"
        if why is not None:
            del self._overrides[c.check_id]
            return c.model_copy(update={
                "explanation": f"Operator override by {ov.operator_id} withdrawn: {why}. {c.explanation}",
            })
        return c.model_copy(update={
            "status": CheckStatus.PASS,
            "severity": pol.severity_for(CheckStatus.PASS),
            "source": EvidenceSource.OPERATOR_CONFIRMED,
            "blocks_dispatch": False,
            "explanation": f"Operator override by {ov.operator_id}: {ov.reason} "
                           f"(vision: {c.raw_status.value} — {c.explanation})",
            "recommended_action": "Override active until next cycle; re-verify if conditions change",
            "stability": StabilityInfo(consecutive_pass=c.stability.consecutive_pass,
                                       required=c.stability.required, verifying=False),
            "evidence": (c.evidence or EvidenceRef(frame_id=c.frame_id)).model_copy(
                update={"note": f"OVERRIDE: {ov.reason}"}),
        })

    def _order(self, checks: list[StationCheck]) -> list[StationCheck]:
        seat_idx = {s: i for i, s in enumerate(self._seat_ids)}
        kind_idx = {k: i for i, k in enumerate(SEAT_KIND_ORDER)}
        scope_order = {CheckScope.CAMERA: 0, CheckScope.STATION: 1, CheckScope.OPERATOR: 2,
                       CheckScope.CAR: 3, CheckScope.SEAT: 4}
        indexed = list(enumerate(checks))
        indexed.sort(key=lambda ic: (scope_order[ic[1].scope],
                                     seat_idx.get(ic[1].subject_id or "", -1) if ic[1].scope == CheckScope.SEAT else 0,
                                     kind_idx.get(ic[1].kind, 99) if ic[1].scope == CheckScope.SEAT else 0,
                                     ic[0]))
        return [c for _, c in indexed]

    def _transitions(self, checks: list[StationCheck], obs: FrameObservation, now: float) -> list[CheckTransition]:
        out, self._prev_status = check_transitions(self._prev_status, checks, obs, now)
        return out

    def _seat_views(self, checks: list[StationCheck], obs: FrameObservation,
                    tracks: list[LooseArticleTrack]) -> list[SeatView]:
        by_seat: dict[str, list[StationCheck]] = {}
        for c in checks:
            if c.scope == CheckScope.SEAT and c.subject_id:
                by_seat.setdefault(c.subject_id, []).append(c)
        seat_obs = {so.seat_id: so for so in obs.seats}
        views: list[SeatView] = []
        for s in self._seat_ids:
            car, row, seat = parse_seat_id(s)
            sc = by_seat.get(s, [])
            covered = s in self.camera.seat_regions
            so = seat_obs.get(s) if covered else None
            confs = [c.confidence for c in sc if c.confidence is not None]
            arts = [t.track_id for t in tracks if t.seat_id == s or s in t.candidate_seats]
            views.append(SeatView(
                seat_id=s, car=car, row=row, seat=seat,
                occupancy=so.occupancy if so else Occupancy.UNKNOWN,
                posture=so.posture if so else Posture.UNKNOWN,
                restraint=so.restraint if so else RestraintState.UNKNOWN,
                belt=so.belt if so else BeltState.NOT_VISIBLE,
                articles=arts, status=pol.worst_status(c.status for c in sc) if sc else CheckStatus.UNKNOWN,
                confidence=min(confs) if confs else None, check_ids=[c.check_id for c in sc],
                summary=seat_summary(sc, so, tracks) if sc else "No checks",
                source=so.source if so else obs.source,
            ))
        return views

    # ------------------------------------------------------- operator actions

    def apply_operator_action(self, action: OperatorAction, now: float) -> OperatorActionResult:
        t = action.action_type
        if t in ARTICLE_ACTIONS:
            if t == OperatorActionType.FALSE_DETECTION_CONFIRMED and not (action.reason or "").strip():
                return self._reject(action, "False-detection confirmation refused: a reason is required")
            try:
                return self.engine.apply_operator_action(action, now)
            except Exception as e:  # noqa: BLE001
                return self._reject(action, f"{t.value} rejected: loose-article engine error ({type(e).__name__})")
        if t == OperatorActionType.OVERRIDE:
            return self._override(action, now)
        return self._reject(action, f"{t.value} is not handled by the evaluator (route it to the state machine)")

    def _override(self, action: OperatorAction, now: float) -> OperatorActionResult:
        reason = (action.reason or "").strip()
        target = action.target_id
        if not target:
            return self._reject(action, "Override refused: no check selected")
        if len(reason) < OVERRIDE_MIN_REASON:
            return self._reject(action, f"Override refused: a typed reason of at least {OVERRIDE_MIN_REASON} "
                                        "characters is required")
        last = self._last_result
        check = next((c for c in last.checks if c.check_id == target), None) if last else None
        if check is None:
            return self._reject(action, f"Override refused: unknown check {target}")
        if check.kind in _NO_OVERRIDE_KINDS:
            return self._reject(action, f"Override refused: system-health check {target} cannot be overridden")
        if check.kind in _OPERATOR_KINDS:
            return self._reject(action, f"Override refused: {target} is the operator's own visual check — "
                                        "walk the train and give the visual-check signal to satisfy it")
        if check.status != CheckStatus.UNKNOWN or check.raw_status != CheckStatus.UNKNOWN:
            return self._reject(action, f"Override refused: {target} is {check.status.value}; only UNKNOWN checks "
                                        "can be overridden (HOLD and FAULT never)")
        why = self._override_evidence_refusal(check, self._last_obs)
        if why is not None:
            return self._reject(action, f"Override refused: {target} {why}")
        if self._confidence_collapsed(check.confidence, None):
            return self._reject(action, f"Override refused: {target} confidence {pol.fmt_conf(check.confidence)} is "
                                        f"below {OVERRIDE_CONF_FLOOR:.2f} — that is no observation, not degraded "
                                        "evidence")
        if self._overrides_granted >= pol.MAX_OVERRIDES_PER_CYCLE:
            return self._reject(action, f"Override refused: limit of {pol.MAX_OVERRIDES_PER_CYCLE} overrides per "
                                        "load cycle reached — resolve the remaining checks so the camera can "
                                        "verify them")
        self._overrides_granted += 1
        self._overrides[target] = _Override(reason=reason, operator_id=action.operator_id, t=now,
                                            fingerprint=_fingerprint(check, self._last_obs, self.config),
                                            confidence=check.confidence)
        return OperatorActionResult(accepted=True, action=action,
                                    message=f"Override accepted for {target}: shown as operator-confirmed "
                                            "until next cycle")

    def revoke_override(self, check_id: str) -> bool:
        """Undo an override granted by the last OVERRIDE (multi-camera all-or-nothing rollback).

        Removes it and gives back its slot in the per-cycle cap. Returns False if none.
        """
        if self._overrides.pop(check_id, None) is None:
            return False
        self._overrides_granted = max(0, self._overrides_granted - 1)
        return True

    @staticmethod
    def _confidence_collapsed(conf: float | None, granted: float | None) -> bool:
        """Confidence malformed, below OVERRIDE_CONF_FLOOR, or below half the grant-time value.

        Checks without a confidence (None) are judged by the other rules only.
        """
        if conf is None:
            return False
        if not pol.valid_conf(conf) or conf < OVERRIDE_CONF_FLOOR:
            return True
        return granted is not None and pol.valid_conf(granted) and conf < 0.5 * granted

    def _override_evidence_refusal(self, c: StationCheck, obs: FrameObservation | None) -> str | None:
        """Why the evidence behind an UNKNOWN check does not permit an override, or None.

        An override may only cover an UNKNOWN caused by degraded-but-real evidence of a SAFE
        state (occlusion, low light, low confidence of e.g. a LOCKED lap bar). It is refused when
        the observed value is itself a hazard (open/partial lap bar, unbuckled belt, gate not
        closed, train misaligned, blocking posture, person in a restricted zone, any loose
        article) whatever its confidence, and when the value was not observed at all (no
        observation, not covered, confidence 0.0, placeholder model).
        """
        if c.kind in ("loose_article", "platform_objects"):
            return ("is a loose-article check; resolve it with the article actions (guest secured / operator "
                    "removed / false detection)")
        if c.kind == "restricted_zone":
            return "is the restricted-zone check; clear the zone so the camera can verify it"
        not_observed = "was not observed by this camera — an override can only cover degraded real evidence"
        if obs is None or c.rule_id == pol.RULES["coverage"] or (c.evidence and c.evidence.note == pol.NOT_OBSERVED_NOTE):
            return not_observed
        cfg = self.config
        if c.scope == CheckScope.SEAT and c.kind in ("occupancy", "restraint", "belt", "posture"):
            seats = [so for so in obs.seats if so.seat_id == c.subject_id]
            if len(seats) != 1:
                return not_observed
            so = seats[0]
            if not pol.seat_value_observed(so, c.kind):
                return not_observed
            if c.kind == "occupancy":
                if so.occupancy == Occupancy.UNKNOWN:
                    return "has no occupancy reading to confirm"
                if so.occupancy == Occupancy.EMPTY and pol.rider_evidence(so):
                    return "has contradictory evidence (seat reported empty but rider evidence present)"
            elif c.kind == "restraint" and (so.restraint in pol.OPEN_RESTRAINT_STATES
                                            or so.restraint == RestraintState.UNKNOWN
                                            or not pol.restraint_passes(so.restraint, cfg)):
                # M3: hard-coded hazard states first; a config that lists OPEN/PARTIAL/UNKNOWN as
                # "pass" states (refused by the loader anyway) can never make them overridable.
                return f"reads lap bar {so.restraint.value}: only a low-confidence secured reading can be overridden"
            elif c.kind == "belt" and so.belt != BeltState.BUCKLED:
                return f"reads seat belt {so.belt.value}: only a low-confidence BUCKLED reading can be overridden"
            elif c.kind == "posture" and pol.posture_class(so.posture, cfg) not in (
                    pol.PostureClass.PASS, pol.PostureClass.WARN):
                return f"reads posture {so.posture.value}: only a low-confidence safe posture can be overridden"
            return None
        if c.kind == "gate":
            found = [g for g in obs.gates if g.gate_id == c.subject_id]
            if not found or any(not pol.conf_meets(g.confidence, 1e-9) for g in found):
                return not_observed
            if any(g.state != GateState.CLOSED for g in found):
                return "reads a gate state other than CLOSED: only a low-confidence CLOSED reading can be overridden"
            return None
        if c.kind == "train_alignment":
            if not pol.conf_meets(obs.train.confidence, 1e-9):
                return not_observed
            if not (obs.train.present and obs.train.aligned):
                return "reads train misaligned / not present: only a low-confidence aligned reading can be overridden"
            return None
        return "cannot be overridden"

    @staticmethod
    def _reject(action: OperatorAction, message: str) -> OperatorActionResult:
        return OperatorActionResult(accepted=False, message=message, action=action)


__all__ = ["StationEvaluator", "FailSafeArticleEngine"]
