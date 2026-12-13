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
        self._prev_status: dict[str, CheckStatus] = {}
        self._overrides: dict[str, _Override] = {}
        self._latch: tuple[int, str | None, float | None] | None = None  # (frame_id, track, conf)
        self._last_frame_id: int | None = None
        self._last_tracks: list[LooseArticleTrack] = []
        self._last_result: EvaluationResult | None = None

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
        new_frame = obs.frame_id != self._last_frame_id

        # Operator visual-check latch: only counts once loading is complete in this cycle.
        if not obs.loading_complete:
            self._latch = None
        elif self._latch is None:
            seen = operator_gesture_seen(obs, cfg)
            if seen is not None:
                self._latch = (obs.frame_id, seen.track_id, seen.gesture_conf)
        latch = self._latch
        raw = compute_station_checks(ctx, latch is not None, *(latch if latch else (None, None, None)))
        checks = [self.stabilizer.apply(c, obs.frame_id) for c in raw]

        article_checks, tracks, art_transitions, pending_tracks = self._article_checks(ctx, new_frame)
        checks.extend(article_checks)
        checks = [self._normalise(self._apply_override(c)) for c in checks]
        checks = self._order(checks)

        transitions = self._transitions(checks, obs, now)
        seats = self._seat_views(checks, obs, tracks)
        reasons = rank_blocking(checks, self._seat_ids, cfg.station_policy.gate_ids, obs, tracks)
        pending = [c.check_id for c in checks if c.status == CheckStatus.WARN and not c.blocks_dispatch]
        pending += [f"article:{tid}" for tid in pending_tracks]

        self._last_frame_id = obs.frame_id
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

    def _apply_override(self, c: StationCheck) -> StationCheck:
        ov = self._overrides.get(c.check_id)
        if ov is None:
            return c
        if c.raw_status in (CheckStatus.HOLD, CheckStatus.FAULT) or c.status in (CheckStatus.HOLD, CheckStatus.FAULT):
            del self._overrides[c.check_id]  # raw evidence of a real problem cancels the override
            return c
        if c.status != CheckStatus.UNKNOWN and c.raw_status != CheckStatus.PASS:
            return c  # advisory WARN / N/A / engine RECHECK: show the real result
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
        out: list[CheckTransition] = []
        current: dict[str, CheckStatus] = {}
        for c in checks:
            current[c.check_id] = c.status
            prev = self._prev_status.get(c.check_id)
            if prev != c.status:
                out.append(CheckTransition(check_id=c.check_id, from_status=prev, to_status=c.status, t=now,
                                           frame_id=obs.frame_id, explanation=c.explanation, source=c.source,
                                           confidence=c.confidence))
        self._prev_status = current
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
        if check.status != CheckStatus.UNKNOWN or check.raw_status != CheckStatus.UNKNOWN:
            return self._reject(action, f"Override refused: {target} is {check.status.value}; only UNKNOWN checks "
                                        "can be overridden (HOLD and FAULT never)")
        self._overrides[target] = _Override(reason=reason, operator_id=action.operator_id, t=now)
        return OperatorActionResult(accepted=True, action=action,
                                    message=f"Override accepted for {target}: shown as operator-confirmed "
                                            "until next cycle")

    @staticmethod
    def _reject(action: OperatorAction, message: str) -> OperatorActionResult:
        return OperatorActionResult(accepted=False, message=message, action=action)


__all__ = ["StationEvaluator", "FailSafeArticleEngine"]
