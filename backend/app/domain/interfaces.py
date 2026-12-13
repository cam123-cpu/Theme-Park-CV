"""Module interfaces (FROZEN v1). Implementations live in their owners' packages.

Data flow per tick (owned by runtime/run_manager.py):

    frame = source.next_frame(now)                       # FrameSource
    result = evaluator.evaluate(frame.observation, now)  # domain.evaluator.StationEvaluator
    transitions = state_machine.on_evaluation(result, frame.observation.loading_complete, now)
    transitions += state_machine.tick(now)
    source.on_station_state(state_machine.state, now)    # sim animates departure/unload
    audit.record(...); stream.broadcast(StationSnapshot)

Operator actions:
    article-related actions + OVERRIDE -> evaluator.apply_operator_action(action, now)
    CONFIRM_CLEAR / DISPATCH / BEGIN_CHECKS / ACKNOWLEDGE
                            -> state_machine.on_operator_action(action, last_result, now)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .models import (
    ArticleTransition,
    EvaluationResult,
    FrameObservation,
    GroundTruth,
    LooseArticleTrack,
    OperatorAction,
    OperatorActionResult,
    RideConfig,
    RunMode,
    SceneRender,
    StateTransition,
    StationCheck,
    StationState,
)


@dataclass
class SourceFrame:
    observation: FrameObservation
    scene: SceneRender | None = None  # simulator only
    ground_truth: GroundTruth | None = None  # simulator only, eval use
    annotated_jpeg: bytes | None = None  # vision only
    events: list[dict[str, Any]] = field(default_factory=list)  # e.g. fault injected notes
    # Multi-camera simulator: observations of the other simulated cameras for the same tick
    # (camera_id -> observation). ``observation`` stays the primary camera's.
    extra_observations: dict[str, FrameObservation] = field(default_factory=dict)


@runtime_checkable
class FrameSource(Protocol):
    mode: RunMode
    source_version: str

    def next_frame(self, now: float) -> SourceFrame | None:
        """Return the next frame for clock time ``now`` (None = no frame available).

        Returning None repeatedly is how a dead source looks; the evaluator's
        freshness check turns that into FAULT.
        """

    def on_station_state(self, state: StationState, now: float) -> None:
        """Station state feedback (simulator animates dispatch/return/unload)."""

    def apply_control(self, command: dict[str, Any], now: float) -> dict[str, Any]:
        """Source-specific control (fault injection, scenario load, article moves).

        Returns {"ok": bool, "message": str, ...}. Vision sources may reject.
        """

    def close(self) -> None: ...


class LooseArticleEngine(Protocol):
    """Owned by app/loose_articles. Shared by simulator and vision modes."""

    def update(self, obs: FrameObservation, now: float) -> list[LooseArticleTrack]:
        """Associate, track and classify articles for this frame."""

    def checks(self, obs: FrameObservation, now: float) -> list[StationCheck]:
        """One `seat.<id>.loose_article` check per seat + `station.platform_objects`.

        Must be called after update() for the same frame.
        """

    def drain_transitions(self) -> list[tuple[str, ArticleTransition]]:
        """(track_id, transition) pairs since last drain, for the audit log."""

    def apply_operator_action(self, action: OperatorAction, now: float) -> OperatorActionResult: ...

    def blocking_pending(self) -> list[str]:
        """Track ids with PENDING_WARNING (dispatch refused while non-empty)."""


class Evaluator(Protocol):
    def evaluate(self, obs: FrameObservation, now: float) -> EvaluationResult: ...

    def apply_operator_action(self, action: OperatorAction, now: float) -> OperatorActionResult: ...

    def reset(self) -> None: ...


class StateMachine(Protocol):
    state: StationState
    operator_confirmed: bool

    def on_evaluation(
        self, result: EvaluationResult, loading_complete: bool, now: float
    ) -> list[StateTransition]: ...

    def on_operator_action(
        self, action: OperatorAction, result: EvaluationResult | None, now: float
    ) -> tuple[OperatorActionResult, list[StateTransition]]: ...

    def tick(self, now: float) -> list[StateTransition]: ...


ConfigT = RideConfig
