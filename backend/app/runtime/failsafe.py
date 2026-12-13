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


def evaluator_fault_result(
    obs: FrameObservation, now: float, error: str, policy_version: str, first: bool
) -> EvaluationResult:
    explanation = f"Station evaluator error — verification unavailable: {error}"
    action = "Treat the station as unverified. Restart the run; report the error to engineering."
    check = StationCheck(
        check_id=CHECK_ID,
        name="Evaluator health",
        scope=CheckScope.CAMERA,
        kind="model_health",
        subject_id=obs.camera_id,
        status=CheckStatus.FAULT,
        raw_status=CheckStatus.FAULT,
        severity=Severity.CRITICAL,
        confidence=None,
        source=EvidenceSource.SYSTEM_HEALTH,
        timestamp=now,
        frame_id=obs.frame_id,
        explanation=explanation,
        recommended_action=action,
        blocks_dispatch=True,
        rule_id="runtime.evaluator_exception",
        policy_version=policy_version,
    )
    reason = BlockingReason(
        rank=1,
        check_id=CHECK_ID,
        scope=CheckScope.CAMERA,
        subject_id=obs.camera_id,
        status=CheckStatus.FAULT,
        severity=Severity.CRITICAL,
        title="Evaluator error — verification unavailable",
        explanation=explanation,
        recommended_action=action,
        source=EvidenceSource.SYSTEM_HEALTH,
        highlight=HighlightTarget(kind="camera", ids=[obs.camera_id]),
    )
    transitions = []
    if first:
        transitions.append(
            CheckTransition(
                check_id=CHECK_ID,
                from_status=None,
                to_status=CheckStatus.FAULT,
                t=now,
                frame_id=obs.frame_id,
                explanation=explanation,
                source=EvidenceSource.SYSTEM_HEALTH,
            )
        )
    return EvaluationResult(
        frame_id=obs.frame_id,
        timestamp=now,
        decision=DispatchDecision.FAULT,
        checks=[check],
        seats=[],
        articles=[],
        blocking_reasons=[reason],
        check_transitions=transitions,
        policy_version=policy_version,
    )
