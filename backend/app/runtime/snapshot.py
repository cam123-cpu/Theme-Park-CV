"""StationSnapshot assembly and fallback action availability."""

from __future__ import annotations

from typing import Any

from app.domain.interfaces import SourceFrame, StateMachine
from app.domain.models import (
    SCHEMA_VERSION,
    AvailableActions,
    CameraStatus,
    DispatchDecision,
    EvaluationResult,
    RideConfig,
    RunMode,
    StationSnapshot,
    StationState,
    SystemHealthView,
)

VIDEO_STREAM_URL = "/api/video/stream.mjpg"

_STATE_REASONS: dict[StationState, str] = {
    StationState.IDLE: "No active run",
    StationState.LOADING: "Loading in progress — checks start when loading is complete",
    StationState.CHECKING: "Verifying station checks",
    StationState.READY: "All checks pass and operator confirmed — ready to dispatch",
    StationState.DISPATCHING: "Dispatching (simulated)",
    StationState.CYCLE_RUNNING: "Train is out on the ride cycle",
    StationState.UNLOADING: "Train returned — unloading",
    StationState.HOLD: "Station on HOLD — see blocking reasons",
    StationState.FAULT: "System fault — verification unavailable",
}


def default_state_reason(state: StationState, result: EvaluationResult | None, confirmed: bool) -> str:
    if result is not None:
        if state == StationState.CHECKING:
            if result.decision == DispatchDecision.CLEAR and not confirmed:
                return "All checks pass — awaiting operator confirmation"
            if result.decision == DispatchDecision.PENDING:
                return "Checks still verifying"
        if state in (StationState.HOLD, StationState.FAULT) and result.blocking_reasons:
            return f"{_STATE_REASONS[state].split(' —')[0]}: {result.blocking_reasons[0].title}"
    return _STATE_REASONS.get(state, state.value)


def _top_reason(result: EvaluationResult | None) -> str | None:
    if result is None or not result.blocking_reasons:
        return None
    return result.blocking_reasons[0].title


def compute_actions(state: StationState, result: EvaluationResult | None) -> AvailableActions:
    """Fallback when the state machine has no ``available_actions``. Plain-English reasons."""
    decision = result.decision if result else None
    pending = list(result.pending_warnings) if result else []
    can_confirm = state == StationState.CHECKING and decision == DispatchDecision.CLEAR
    can_dispatch = state == StationState.READY and decision == DispatchDecision.CLEAR and not pending

    confirm_reason: str | None = None
    if not can_confirm:
        if result is None:
            confirm_reason = "No evaluation available yet"
        elif state == StationState.READY:
            confirm_reason = "Already confirmed — station is READY"
        elif state == StationState.CHECKING and decision == DispatchDecision.PENDING:
            confirm_reason = "Checks are still verifying — wait for all checks to pass"
        elif state == StationState.CHECKING:
            confirm_reason = f"Not all checks pass: {_top_reason(result) or decision}"
        elif state == StationState.HOLD:
            confirm_reason = f"Station on HOLD: {_top_reason(result) or 'blocking check'}"
        elif state == StationState.FAULT:
            confirm_reason = f"System fault: {_top_reason(result) or 'verification unavailable'}"
        elif state == StationState.LOADING:
            confirm_reason = "Loading is not complete yet"
        elif state in (StationState.DISPATCHING, StationState.CYCLE_RUNNING, StationState.UNLOADING):
            confirm_reason = "Train is in its ride cycle"
        else:
            confirm_reason = "No active run"

    dispatch_reason: str | None = None
    if not can_dispatch:
        if result is None:
            dispatch_reason = "No evaluation available — station is unverified"
        elif state == StationState.READY and decision != DispatchDecision.CLEAR:
            dispatch_reason = f"Checks no longer all pass: {_top_reason(result) or decision}"
        elif state == StationState.READY and pending:
            dispatch_reason = f"Pending warning(s) must be resolved first: {', '.join(pending)}"
        elif state == StationState.CHECKING and decision == DispatchDecision.CLEAR:
            dispatch_reason = "Operator confirmation required before dispatch"
        elif state in (StationState.DISPATCHING, StationState.CYCLE_RUNNING, StationState.UNLOADING):
            dispatch_reason = "Train is in its ride cycle"
        elif state == StationState.LOADING:
            dispatch_reason = "Loading is not complete yet"
        elif state == StationState.HOLD:
            dispatch_reason = f"Station on HOLD: {_top_reason(result) or 'blocking check'}"
        elif state == StationState.FAULT:
            dispatch_reason = f"System fault: {_top_reason(result) or 'verification unavailable'}"
        elif state == StationState.CHECKING:
            dispatch_reason = "Station is not READY — all checks must pass and the operator must confirm"
        else:
            dispatch_reason = "No active run"
    return AvailableActions(
        can_confirm=can_confirm,
        can_dispatch=can_dispatch,
        confirm_disabled_reason=confirm_reason,
        dispatch_disabled_reason=dispatch_reason,
    )


def actions_for(sm: StateMachine, result: EvaluationResult | None, now: float | None = None) -> AvailableActions:
    fn = getattr(sm, "available_actions", None)
    if callable(fn) and result is not None:
        try:
            try:
                out = fn(result, now)
            except TypeError:
                out = fn(result)
            if isinstance(out, AvailableActions):
                return out
            if isinstance(out, dict):
                return AvailableActions.model_validate(out)
        except Exception:
            pass
    return compute_actions(sm.state, result)


def build_snapshot(
    *,
    run_id: str,
    mode: RunMode,
    scenario_id: str | None,
    config: RideConfig,
    config_hash: str,
    sm: StateMachine,
    frame: SourceFrame | None,
    result: EvaluationResult | None,
    now: float,
    state_reason: str | None,
    active_faults: list[str],
    stream_clients: int,
    paused: bool,
    speed: float,
    last_event_seq: int,
    source_version: str,
) -> StationSnapshot:
    obs = frame.observation if frame else None
    if obs is not None:
        h = obs.health
        health = SystemHealthView(
            camera_status=h.status,
            frame_age_ms=max(0.0, (now - h.frame_timestamp) * 1000.0),
            fps=h.fps,
            inference_latency_ms=h.inference_latency_ms,
            processing_ms=result.processing_ms if result else 0.0,
            model_name=h.model_name,
            model_version=h.model_version,
            model_available=h.model_available,
            stream_clients=stream_clients,
        )
    else:
        health = SystemHealthView(
            camera_status=CameraStatus.STALE,
            frame_age_ms=0.0,
            fps=0.0,
            inference_latency_ms=0.0,
            processing_ms=0.0,
            model_name="none",
            model_version="none",
            model_available=False,
            stream_clients=stream_clients,
        )
    decision = result.decision if result else DispatchDecision.FAULT
    reason = state_reason or default_state_reason(sm.state, result, sm.operator_confirmed)
    if result is None and sm.state not in (StationState.IDLE,):
        reason = state_reason or "Waiting for the first frame from the source"
    return StationSnapshot(
        schema_version=SCHEMA_VERSION,
        run_id=run_id,
        mode=mode,
        scenario_id=scenario_id,
        frame_id=obs.frame_id if obs else 0,
        timestamp=now,
        station_state=sm.state,
        decision=decision,
        operator_confirmed=bool(sm.operator_confirmed),
        state_reason=reason,
        seats=list(result.seats) if result else [],
        checks=list(result.checks) if result else [],
        blocking_reasons=list(result.blocking_reasons) if result else [],
        articles=list(result.articles) if result else [],
        pending_warnings=list(result.pending_warnings) if result else [],
        scene=frame.scene if frame else None,
        video_stream_url=VIDEO_STREAM_URL if mode == RunMode.VIDEO else None,
        health=health,
        actions=actions_for(sm, result, now),
        active_faults=list(active_faults),
        source_version=source_version,
        config_version=config.config_version,
        config_hash=config_hash,
        policy_version=result.policy_version if result else config.policy_version,
        paused=paused,
        speed=speed,
        last_event_seq=last_event_seq,
        camera_ids=([obs.camera_id, *getattr(frame, "extra_observations", {}).keys()] if obs is not None else []),
    )


def summarize_snapshot(snapshot: StationSnapshot) -> dict[str, Any]:
    return {
        "state": snapshot.station_state.value,
        "decision": snapshot.decision.value,
        "frame_id": snapshot.frame_id,
        "blocking": [b.check_id for b in snapshot.blocking_reasons],
    }
