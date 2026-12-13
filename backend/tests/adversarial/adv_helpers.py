"""Shared helpers for adversarial tests: real evaluator + real loose-article engine + state machine."""

from __future__ import annotations

from typing import Any

from app.domain.evaluator import StationEvaluator
from app.domain.models import (
    ArticleClass,
    ArticleLocation,
    ArticleObservation,
    BBox,
    CheckStatus,
    DispatchDecision,
    EvaluationResult,
    EvidenceSource,
    FrameObservation,
    OperatorAction,
    OperatorActionType,
    RideConfig,
    RunMode,
    StationState,
)
from app.domain.state_machine import StationStateMachine
from tests.domain.factories import CAM, DT, make_obs, seat_bbox

SIM = EvidenceSource.SIMULATED_GROUND_TRUTH
OK_STATUSES = (CheckStatus.PASS, CheckStatus.NOT_APPLICABLE)


def phone(cfg: RideConfig, seat: str, *, conf: float = 0.9, location: ArticleLocation = ArticleLocation.HAND,
          containment: float = 0.9, hint: str = "obj-phone", bbox: BBox | None = None,
          cls: ArticleClass = ArticleClass.PHONE) -> ArticleObservation:
    sb = seat_bbox(cfg, seat)
    b = bbox or BBox(x1=sb.cx - 8, y1=sb.cy - 8, x2=sb.cx + 8, y2=sb.cy + 8)
    return ArticleObservation(observation_id=f"o-{hint}", track_hint=hint, article_class=cls,
                              raw_label=cls.value.lower(), raw_confidence=conf, confidence=conf, bbox=b,
                              observed_location=location, containment_conf=containment, source=SIM)


def with_articles(obs: FrameObservation, articles: list[ArticleObservation]) -> FrameObservation:
    return obs.model_copy(update={"articles": articles})


class Station:
    """Real StationEvaluator (+ real LooseArticleEngineImpl) driving a real StationStateMachine."""

    def __init__(self, cfg: RideConfig) -> None:
        self.cfg = cfg
        self.ev = StationEvaluator(cfg, CAM, RunMode.SIMULATOR)
        self.sm = StationStateMachine(cfg)
        self.frame = 0
        self.result: EvaluationResult | None = None
        self.last_obs: FrameObservation | None = None
        self.now = 0.0

    # -- frames
    def obs(self, articles: list[ArticleObservation] | None = None, **kw: Any) -> FrameObservation:
        self.frame += 1
        o = make_obs(self.cfg, self.frame, **kw)
        return with_articles(o, articles) if articles else o

    def feed(self, obs: FrameObservation, now: float | None = None) -> EvaluationResult:
        self.now = obs.timestamp if now is None else now
        self.last_obs = obs
        self.result = self.ev.evaluate(obs, self.now)
        self.sm.on_evaluation(self.result, obs.loading_complete, self.now)
        self.sm.tick(self.now)
        return self.result

    def step(self, articles: list[ArticleObservation] | None = None, **kw: Any) -> EvaluationResult:
        return self.feed(self.obs(articles, **kw))

    def reevaluate(self, now: float) -> EvaluationResult:
        """RunManager pattern for a source that returned None: same observation, later ``now``."""
        assert self.last_obs is not None
        return self.feed(self.last_obs, now)

    def run(self, n: int, **kw: Any) -> EvaluationResult:
        for _ in range(n):
            self.step(**kw)
        assert self.result is not None
        return self.result

    # -- operator
    def action(self, t: OperatorActionType, **kw: Any):
        a = OperatorAction(action_type=t, timestamp=self.now, **kw)
        if t in (OperatorActionType.CONFIRM_CLEAR, OperatorActionType.DISPATCH,
                 OperatorActionType.BEGIN_CHECKS, OperatorActionType.ACKNOWLEDGE):
            res, _ = self.sm.on_operator_action(a, self.result, self.now)
            return res
        return self.ev.apply_operator_action(a, self.now)

    def confirm(self):
        return self.action(OperatorActionType.CONFIRM_CLEAR)

    def dispatch(self):
        return self.action(OperatorActionType.DISPATCH)

    def to_ready(self, max_frames: int = 30) -> EvaluationResult:
        for _ in range(max_frames):
            self.step()
            if self.result.decision == DispatchDecision.CLEAR and self.sm.state == StationState.CHECKING:
                assert self.confirm().accepted
                assert self.sm.state == StationState.READY
                return self.result
        raise AssertionError(f"never reached CLEAR: {self.result.decision} {self.sm.state}")


def assert_ready_invariant(result: EvaluationResult, sm: StationStateMachine) -> None:
    """Whenever READY: decision CLEAR, operator confirmed, no blocking check failing."""
    if sm.state != StationState.READY:
        return
    assert result.decision == DispatchDecision.CLEAR, result.decision
    assert sm.operator_confirmed
    bad = [c.check_id for c in result.checks if c.blocks_dispatch and c.status not in OK_STATUSES]
    assert not bad, bad
    bad2 = [c.check_id for c in result.checks if c.status in (CheckStatus.HOLD, CheckStatus.UNKNOWN, CheckStatus.FAULT)]
    assert not bad2, bad2


def check(result: EvaluationResult, check_id: str):
    return next(c for c in result.checks if c.check_id == check_id)


__all__ = ["CAM", "DT", "SIM", "Station", "phone", "with_articles", "assert_ready_invariant", "check"]
