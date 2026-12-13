"""Operator-action validation and routing (ARCHITECTURE §6, §7) and fault injection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from app.domain.models import (
    AuditEventType,
    EvidenceSource,
    OperatorAction,
    OperatorActionResult,
    OperatorActionType,
    RunMode,
    StateTransition,
)

from .errors import RuntimeApiError

if TYPE_CHECKING:
    from .run import Run

SM_ACTIONS = {
    OperatorActionType.CONFIRM_CLEAR,
    OperatorActionType.DISPATCH,
    OperatorActionType.BEGIN_CHECKS,
    OperatorActionType.ACKNOWLEDGE,
}
EVALUATOR_ACTIONS = {
    OperatorActionType.GUEST_SECURED_ITEM,
    OperatorActionType.OPERATOR_REMOVED_ITEM,
    OperatorActionType.FALSE_DETECTION_CONFIRMED,
    OperatorActionType.OVERRIDE,
}
REASON_REQUIRED = {OperatorActionType.OVERRIDE, OperatorActionType.FALSE_DETECTION_CONFIRMED}
TARGET_REQUIRED = EVALUATOR_ACTIONS
OVERRIDE_MIN_REASON = 8
RESOLUTIONS = {
    OperatorActionType.GUEST_SECURED_ITEM: "secured",
    OperatorActionType.OPERATOR_REMOVED_ITEM: "removed",
}


def validate_action(action: OperatorAction) -> None:
    """Raise a 422 RuntimeApiError for structurally invalid actions."""
    reason = (action.reason or "").strip()
    if action.action_type in REASON_REQUIRED and not reason:
        raise RuntimeApiError(
            422,
            "REASON_REQUIRED",
            f"{action.action_type.value} requires a typed reason.",
            {"field": "reason"},
        )
    if action.action_type == OperatorActionType.OVERRIDE and len(reason) < OVERRIDE_MIN_REASON:
        raise RuntimeApiError(
            422,
            "REASON_TOO_SHORT",
            f"OVERRIDE requires a reason of at least {OVERRIDE_MIN_REASON} characters.",
            {"field": "reason", "min_length": OVERRIDE_MIN_REASON},
        )
    if action.action_type in TARGET_REQUIRED and not action.target_id:
        raise RuntimeApiError(
            422,
            "TARGET_REQUIRED",
            f"{action.action_type.value} requires target_id (article track id or check id).",
            {"field": "target_id"},
        )


def action_from_event(ev: dict[str, Any], now: float) -> OperatorAction | None:
    """Parse a scripted SourceFrame event of kind ``operator_action``."""
    payload = ev.get("action") if isinstance(ev.get("action"), dict) else ev.get("params") or ev
    if not isinstance(payload, dict):
        return None
    action_type = payload.get("action_type") or payload.get("type_") or ev.get("action_type")
    if action_type is None and isinstance(ev.get("action"), str):
        action_type = ev["action"]
    fields = {k: payload.get(k) for k in ("operator_id", "target_id", "reason") if payload.get(k) is not None}
    if "target_id" not in fields and payload.get("target_object_id") is not None:
        fields["target_id"] = payload["target_object_id"]  # simulator object id, translated later
    try:
        return OperatorAction(action_type=action_type, timestamp=now, **fields)
    except ValidationError:
        return None


def _translate_target(run: Run, action: OperatorAction) -> OperatorAction:
    """Scripted actions may name a simulator object id; map it to the article track id."""
    if action.action_type not in RESOLUTIONS and action.action_type != OperatorActionType.FALSE_DETECTION_CONFIRMED:
        return action
    if run.last_result is None or not action.target_id:
        return action
    ids = {a.track_id for a in run.last_result.articles}
    if action.target_id in ids:
        return action
    for a in run.last_result.articles:
        if a.source_object_id == action.target_id:
            return action.model_copy(update={"target_id": a.track_id})
    return action


def _audit_rejected(run: Run, action: OperatorAction, message: str, now: float, origin: str) -> None:
    run.record(
        AuditEventType.OPERATOR_ACTION_REJECTED,
        f"{action.action_type.value} rejected: {message}",
        now,
        source=EvidenceSource.OPERATOR_CONFIRMED,
        data={"action": action.model_dump(mode="json"), "origin": origin, "message": message},
    )


def perform_operator_action(
    run: Run, action: OperatorAction, now: float, origin: str = "operator"
) -> OperatorActionResult:
    action = action.model_copy(update={"timestamp": now})
    try:
        validate_action(action)
    except RuntimeApiError as e:
        _audit_rejected(run, action, e.message, now, origin)
        run.refresh_snapshot(now)
        raise
    action = _translate_target(run, action)
    transitions: list[StateTransition] = []
    confirmed_before = bool(run.sm.operator_confirmed)
    if action.action_type in SM_ACTIONS:
        result, transitions = run.sm.on_operator_action(action, run.last_result, now)
        transitions = list(transitions)
    else:
        result = run.evaluator.apply_operator_action(action, now)

    if not result.accepted:
        _audit_rejected(run, action, result.message, now, origin)
        run.refresh_snapshot(now)
        return result

    run._after_transitions(transitions, now)
    snapshot_id = run.store_evidence(now)
    data: dict[str, Any] = {
        "action": action.model_dump(mode="json"),
        "origin": origin,
        "message": result.message,
        "confirmed_before": confirmed_before,
        "confirmed_after": bool(run.sm.operator_confirmed),
    }
    if action.action_type == OperatorActionType.OVERRIDE:
        data["override"] = True
    summary = f"{action.action_type.value}"
    if action.target_id:
        summary += f" on {action.target_id}"
    summary += f" by {action.operator_id}"
    if action.reason:
        summary += f' — reason: "{action.reason}"'
    if origin != "operator":
        summary += f" [{origin}]"
    run.record(
        AuditEventType.OPERATOR_ACTION,
        summary,
        now,
        source=EvidenceSource.OPERATOR_CONFIRMED,
        data=data,
        snapshot_id=snapshot_id,
    )
    run._audit_state_transitions(transitions, now, EvidenceSource.OPERATOR_CONFIRMED, snapshot_id)
    if transitions:
        run.source.on_station_state(run.sm.state, now)

    if action.action_type == OperatorActionType.BEGIN_CHECKS and run.mode == RunMode.VIDEO:
        # VideoSource keeps loading_complete False until told checks may begin.
        reply = run.source.apply_control({"type": "begin_checks"}, now)
        if not reply.get("ok", True):
            run.record(
                AuditEventType.SYSTEM_HEALTH,
                f"Video source did not accept begin_checks: {reply.get('message', '')}",
                now,
                data={"reply": reply},
            )

    resolution = RESOLUTIONS.get(action.action_type)
    if resolution and run.mode == RunMode.SIMULATOR:
        _simulator_follow_up(run, action, resolution, now)
    run.refresh_snapshot(now)
    return result


def _simulator_follow_up(run: Run, action: OperatorAction, resolution: str, now: float) -> None:
    track = None
    if run.last_result is not None:
        track = next((a for a in run.last_result.articles if a.track_id == action.target_id), None)
    object_id = track.source_object_id if track and track.source_object_id else None
    if object_id is None:
        return
    reply = run.source.apply_control(
        {"type": "resolve_article", "object_id": object_id, "resolution": resolution}, now
    )
    if not reply.get("ok", False):
        run.record(
            AuditEventType.SYSTEM_HEALTH,
            f"Simulator could not apply article resolution for {object_id}: {reply.get('message', '')}",
            now,
            data={"object_id": object_id, "resolution": resolution, "reply": reply},
        )


# --------------------------------------------------------------------- faults
def inject_fault(
    run: Run,
    now: float,
    preset_id: str | None,
    command: dict[str, Any] | None,
    presets: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    if preset_id is None and command is None:
        raise RuntimeApiError(422, "FAULT_SPEC_REQUIRED", "Provide preset_id or command.")
    label = None
    if preset_id is not None:
        if presets is not None:
            preset = next((p for p in presets if p.get("id") == preset_id), None)
            if preset is None:
                raise RuntimeApiError(
                    404,
                    "FAULT_PRESET_NOT_FOUND",
                    f"Unknown fault preset {preset_id!r}",
                    {"available": [p.get("id") for p in presets]},
                )
            label = str(preset.get("label") or preset_id)
        cmd: dict[str, Any] = {"type": "inject", "preset_id": preset_id}
    else:
        cmd = dict(command or {})
    reply = run.source.apply_control(cmd, now)
    if not reply.get("ok", False):
        raise RuntimeApiError(
            409,
            "FAULT_REJECTED",
            str(reply.get("message") or "The source rejected the fault command."),
            {"command": cmd, "reply": reply},
        )
    name = label or preset_id or str(cmd.get("type", "custom"))
    run.injected_faults.append(preset_id or name)
    run.record(
        AuditEventType.FAULT_INJECTED,
        f"Fault injected: {name}" + (f" — {reply['message']}" if reply.get("message") else ""),
        now,
        data={"preset_id": preset_id, "command": cmd, "reply": reply, "label": name},
    )
    run.refresh_snapshot(now)
    return reply


def clear_faults(run: Run, now: float) -> dict[str, Any]:
    reply = run.source.apply_control({"type": "clear_faults"}, now)
    if not reply.get("ok", False):
        raise RuntimeApiError(
            409, "FAULT_CLEAR_REJECTED", str(reply.get("message") or "Source rejected clear_faults"), reply
        )
    cleared = list(run.injected_faults)
    run.injected_faults.clear()
    run.record(
        AuditEventType.FAULT_CLEARED,
        "Injected faults cleared" + (f": {', '.join(cleared)}" if cleared else ""),
        now,
        data={"cleared": cleared, "reply": reply},
    )
    run.refresh_snapshot(now)
    return reply
