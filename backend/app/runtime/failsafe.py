"""Fail-safe evaluation result used when the evaluator itself raises.

An evaluator crash must never leave the last (possibly CLEAR) decision on screen.
The runtime substitutes a FAULT result with a single synthetic blocking check
``system.evaluator`` (SYSTEM_HEALTH), which drives the state machine to FAULT and
revokes any operator confirmation through the normal path.
"""

from __future__ import annotations

from app.domain.models import (
    BlockingReason,
    CheckScope,
    CheckStatus,
    CheckTransition,
    DispatchDecision,
    EvaluationResult,
    EvidenceSource,
    FrameObservation,
    HighlightTarget,
    Severity,
    StationCheck,
)

CHECK_ID = "system.evaluator"
RUNTIME_CHECK_ID = "system.runtime"


def evaluator_fault_result(
    obs: FrameObservation, now: float, error: str, policy_version: str, first: bool
) -> EvaluationResult:
    return runtime_fault_result(
        camera_id=obs.camera_id,
        frame_id=obs.frame_id,
        now=now,
        policy_version=policy_version,
        first=first,
        check_id=CHECK_ID,
        name="Evaluator health",
        title="Evaluator error — verification unavailable",
        explanation=f"Station evaluator error — verification unavailable: {error}",
        rule_id="runtime.evaluator_exception",
    )


def runtime_fault_result(
    *,
    camera_id: str,
    frame_id: int | None,
    now: float,
    policy_version: str,
    first: bool,
    check_id: str = RUNTIME_CHECK_ID,
    name: str = "Runtime health",
    title: str = "Runtime error — verification unavailable",
    explanation: str = "Runtime error — verification unavailable",
    rule_id: str = "runtime.fault",
    action: str = "Treat the station as unverified. Restart the run; report the error to engineering.",
) -> EvaluationResult:
    """A FAULT result with one synthetic blocking SYSTEM_HEALTH check (fail-safe)."""
    frame_id = frame_id if frame_id is not None else 0
    check = StationCheck(
        check_id=check_id,
        name=name,
        scope=CheckScope.CAMERA,
        kind="model_health",
        subject_id=camera_id,
        status=CheckStatus.FAULT,
        raw_status=CheckStatus.FAULT,
        severity=Severity.CRITICAL,
        confidence=None,
        source=EvidenceSource.SYSTEM_HEALTH,
        timestamp=now,
        frame_id=frame_id,
        explanation=explanation,
        recommended_action=action,
        blocks_dispatch=True,
        rule_id=rule_id,
        policy_version=policy_version,
    )
    reason = BlockingReason(
        rank=1,
        check_id=check_id,
        scope=CheckScope.CAMERA,
        subject_id=camera_id,
        status=CheckStatus.FAULT,
        severity=Severity.CRITICAL,
        title=title,
        explanation=explanation,
        recommended_action=action,
        source=EvidenceSource.SYSTEM_HEALTH,
        highlight=HighlightTarget(kind="camera", ids=[camera_id]),
    )
    transitions = []
    if first:
        transitions.append(
            CheckTransition(
                check_id=check_id,
                from_status=None,
                to_status=CheckStatus.FAULT,
                t=now,
                frame_id=frame_id,
                explanation=explanation,
                source=EvidenceSource.SYSTEM_HEALTH,
            )
        )
    return EvaluationResult(
        frame_id=frame_id,
        timestamp=now,
        decision=DispatchDecision.FAULT,
        checks=[check],
        seats=[],
        articles=[],
        blocking_reasons=[reason],
        check_transitions=transitions,
        policy_version=policy_version,
    )
