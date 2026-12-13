"""Operator-action validation and routing (ARCHITECTURE §6, §7) and fault injection."""

from __future__ import annotations

import logging
import time
import unicodedata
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

log = logging.getLogger(__name__)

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
# Actions that would let the station proceed; refused while a runtime fault is active.
PROCEED_ACTIONS = {OperatorActionType.CONFIRM_CLEAR, OperatorActionType.DISPATCH}

# H4: CONFIRM_CLEAR / DISPATCH are refused when the evaluation they would act on is older
# than this in *wall-clock* time (a paused or stalled run never "goes stale" on the run clock).
MAX_RESULT_WALL_AGE_S = 1.0
PAUSED_REFUSAL = "Paused — resume to dispatch"

# Free-text limits for operator input (H1).
TEXT_LIMITS = {"operator_id": 64, "target_id": 200, "reason": 500}
# Other free-text fields checked with text_problem (not operator-action fields).
OTHER_TEXT_LIMITS = {"filename": 255}

# Fault endpoint vocabulary (M4): simulator world changes only. Operator actions, scenario
# loads, article resolution and fault clearing have their own audited endpoints.
FAULT_COMMAND_ACTIONS = frozenset(
    {
        "set_restraint",
        "set_belt",
        "set_posture",
        "set_occupied",
        "add_article",
        "move_article",
        "remove_article",
        "drop_article",
        "set_gate",
        "person_enter_zone",
        "person_leave",
        "operator_skip_check",
        "set_lighting",
        "occlude_seat",
        "clear_occlusion",
        "occlude_camera",
        "camera_freeze",
        "camera_fail",
        "camera_restore",
        # multi-camera simulator (per-camera effects; ARCHITECTURE §11)
        "glare",
        "view_disagreement",
        "operator_stand",
        "operator_return",
    }
)
FAULT_COMMAND_TYPES = ("inject", "command")


def text_problem(field: str, value: str | None) -> str | None:
    """Why a free-text field is unacceptable (length, control/format characters, lone surrogates).

    Unicode format characters (category Cf: bidi overrides/isolates U+202A-202E and
    U+2066-2069, zero-width U+200B-200F, U+061C, U+FEFF, ...) are refused because they can
    make an audit record display differently from what was stored ("Trojan Source").
    """
    if value is None:
        return None
    limit = TEXT_LIMITS.get(field, OTHER_TEXT_LIMITS.get(field))
    if limit is not None and len(value) > limit:
        return f"{field} must be at most {limit} characters"
    for ch in value:
        cat = unicodedata.category(ch)
        if cat == "Cs":
            return f"{field} contains an invalid (surrogate) character"
        if cat == "Cc" and not (field == "reason" and ch in "\n\t"):
            return f"{field} contains a control character"
        if cat == "Cf":
            return f"{field} contains an invisible formatting character (U+{ord(ch):04X})"
    return None


_INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Cn", "Co", "Mn", "Me", "Zs", "Zl", "Zp"})


def visible_length(value: str | None) -> int:
    """Characters that actually show: no whitespace, control/format/unassigned or combining marks."""
    if not value:
        return 0
    return sum(1 for ch in value if not ch.isspace() and unicodedata.category(ch) not in _INVISIBLE_CATEGORIES)


def short_repr(value: Any, limit: int = 100) -> str:
    """A bounded echo of a client value for error messages/details (never the payload back)."""
    try:
        text = repr(value)
    except Exception:  # e.g. ValueError for an int beyond sys.get_int_max_str_digits()
        text = f"<{type(value).__name__}>"
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _short_keys(keys: set[Any]) -> list[str]:
    return [short_repr(k, 60) for k in sorted(keys, key=str)[:20]]


def validate_fault_command(command: dict[str, Any]) -> dict[str, Any]:
    """Allow only ``inject`` (preset) and ``command`` (fault vocabulary) control commands."""
    ctype = command.get("type")
    if ctype not in FAULT_COMMAND_TYPES:
        raise RuntimeApiError(
            422,
            "FAULT_COMMAND_NOT_ALLOWED",
            f"Fault command type {short_repr(ctype)} is not allowed here; use the dedicated endpoint "
            "(operator actions, run control, DELETE /api/runs/current/faults).",
            {"allowed_types": list(FAULT_COMMAND_TYPES)},
        )
    if ctype == "inject":
        extra = set(command) - {"type", "preset_id"}
        if extra or not isinstance(command.get("preset_id"), str):
            raise RuntimeApiError(
                422, "FAULT_COMMAND_INVALID", "inject takes only a string preset_id",
                {"unexpected": _short_keys(extra)},
            )
        return {"type": "inject", "preset_id": command["preset_id"]}
    extra = set(command) - {"type", "action", "params"}
    action = command.get("action")
    params = command.get("params") or {}
    if extra or not isinstance(params, dict):
        raise RuntimeApiError(
            422, "FAULT_COMMAND_INVALID", "command takes action and params (object) only",
            {"unexpected": _short_keys(extra)},
        )
    if action not in FAULT_COMMAND_ACTIONS:
        raise RuntimeApiError(
            422,
            "FAULT_COMMAND_NOT_ALLOWED",
            f"Fault action {short_repr(action)} is not in the fault vocabulary.",
            {"allowed_actions": sorted(FAULT_COMMAND_ACTIONS)},
        )
    return {"type": "command", "action": action, "params": dict(params)}


def validate_action(action: OperatorAction) -> None:
    """Raise a 422 RuntimeApiError for structurally invalid actions."""
    for field in TEXT_LIMITS:
        problem = text_problem(field, getattr(action, field))
        if problem:
            raise RuntimeApiError(422, "INVALID_TEXT", problem, {"field": field})
    reason = (action.reason or "").strip()
    if action.action_type in REASON_REQUIRED and visible_length(reason) == 0:
        raise RuntimeApiError(
            422,
            "REASON_REQUIRED",
            f"{action.action_type.value} requires a typed reason.",
            {"field": "reason"},
        )
    if action.action_type == OperatorActionType.OVERRIDE and visible_length(reason) < OVERRIDE_MIN_REASON:
        raise RuntimeApiError(
            422,
            "REASON_TOO_SHORT",
            f"OVERRIDE requires a reason of at least {OVERRIDE_MIN_REASON} visible (non-whitespace) characters.",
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


def proceed_refusal(run: Run) -> str | None:
    """Why CONFIRM_CLEAR / DISPATCH must be refused regardless of the state machine (H4), or None.

    * the run clock is paused (the evaluation is frozen while the world may change);
    * the last evaluation was invalidated by a fault injection / source control / fault clear
      and no fresh frame has been evaluated since;
    * the last evaluation is older than MAX_RESULT_WALL_AGE_S in wall-clock time.
    """
    if getattr(run.clock, "paused", False):
        return PAUSED_REFUSAL
    invalid = getattr(run, "result_invalid", None)
    if invalid:
        return f"Evaluation out of date ({invalid}) — wait for a fresh frame"
    wall = getattr(run, "last_result_wall", None)
    if run.last_result is None or wall is None:
        return "No evaluation available yet"
    age = time.monotonic() - wall
    if age > MAX_RESULT_WALL_AGE_S:
        return f"Last evaluation is {age:.1f} s old (wall clock) — wait for a fresh evaluation"
    return None


def operator_attribution(action: OperatorAction, origin: str) -> str:
    """How the actor is named in audit summaries (pen test B).

    The API has no authentication, so an operator id sent by a client is only a claim:
    it is recorded as client-asserted, never as authoritative attribution.
    """
    if origin == "operator":
        return f"operator id {action.operator_id!r}, client-asserted, unauthenticated"
    return f"operator id {action.operator_id!r}, {origin}"


def _attribution_data(origin: str) -> dict[str, Any]:
    return {"operator_id_asserted": origin == "operator", "operator_authenticated": False}


def _audit_rejected(run: Run, action: OperatorAction, message: str, now: float, origin: str) -> None:
    run.record(
        AuditEventType.OPERATOR_ACTION_REJECTED,
        f"{action.action_type.value} ({operator_attribution(action, origin)}) rejected: {message}",
        now,
        source=EvidenceSource.OPERATOR_CONFIRMED,
        data={
            "action": action.model_dump(mode="json"),
            "origin": origin,
            "message": message,
            **_attribution_data(origin),
        },
    )


def perform_operator_action(
    run: Run, action: OperatorAction, now: float, origin: str = "operator"
) -> OperatorActionResult:
    action = action.model_copy(update={"timestamp": now})
    try:
        validate_action(action)
    except RuntimeApiError as e:
        _safe_audit_rejected(run, action, e.message, now, origin)
        run.refresh_snapshot(now)
        raise
    action = _translate_target(run, action)
    if action.action_type in PROCEED_ACTIONS and run.runtime_faults:
        message = "Runtime fault active — " + "; ".join(run.runtime_faults.values())
        result = OperatorActionResult(accepted=False, message=message, action=action)
        _safe_audit_rejected(run, action, message, now, origin)
        run.refresh_snapshot(now)
        return result
    if action.action_type in PROCEED_ACTIONS:
        why = proceed_refusal(run)
        if why is not None:
            verb = "Confirm" if action.action_type == OperatorActionType.CONFIRM_CLEAR else "Dispatch"
            message = why if why == PAUSED_REFUSAL else f"{verb} refused: {why}"
            result = OperatorActionResult(accepted=False, message=message, action=action)
            _safe_audit_rejected(run, action, message, now, origin)
            run.refresh_snapshot(now)
            return result
    transitions: list[StateTransition] = []
    confirmed_before = bool(run.sm.operator_confirmed)
    if action.action_type in SM_ACTIONS:
        result, transitions = run.sm.on_operator_action(action, run.last_result, now)
        transitions = list(transitions)
    else:
        result = run.evaluator.apply_operator_action(action, now)

    if not result.accepted:
        _safe_audit_rejected(run, action, result.message, now, origin)
        run.refresh_snapshot(now)
        return result

    # State has been mutated. If anything below fails, the change must not stand silently:
    # force the station to FAULT (revoking confirmation) and audit that best-effort.
    try:
        _record_accepted(run, action, result, transitions, confirmed_before, now, origin)
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        log.exception("operator action %s could not be audited", action.action_type.value)
        run.force_fault(
            now,
            "action",
            f"Operator action {action.action_type.value} could not be audited ({msg})",
            extra={"action_type": action.action_type.value, "origin": origin, "error": msg},
        )
        raise RuntimeApiError(
            500,
            "AUDIT_FAILURE",
            "The action could not be recorded in the audit log; the station was forced to FAULT.",
            {"action_type": action.action_type.value},
        ) from e
    run.refresh_snapshot(now)
    return result


def _safe_audit_rejected(run: Run, action: OperatorAction, message: str, now: float, origin: str) -> None:
    try:
        _audit_rejected(run, action, message, now, origin)
    except Exception:  # a rejection changed nothing; never let auditing it crash the request
        log.exception("could not audit rejected operator action")


def _record_accepted(
    run: Run,
    action: OperatorAction,
    result: OperatorActionResult,
    transitions: list[StateTransition],
    confirmed_before: bool,
    now: float,
    origin: str,
) -> None:
    snapshot_id = run._safe_store_evidence(now)
    data: dict[str, Any] = {
        "action": action.model_dump(mode="json"),
        "origin": origin,
        "message": result.message,
        "confirmed_before": confirmed_before,
        "confirmed_after": bool(run.sm.operator_confirmed),
        **_attribution_data(origin),
    }
    if action.action_type == OperatorActionType.OVERRIDE:
        data["override"] = True
    summary = f"{action.action_type.value}"
    if action.target_id:
        summary += f" on {action.target_id}"
    summary += f" ({operator_attribution(action, origin)})"
    if action.reason:
        summary += f' — reason: "{action.reason}"'
    run.record(
        AuditEventType.OPERATOR_ACTION,
        summary,
        now,
        source=EvidenceSource.OPERATOR_CONFIRMED,
        data=data,
        snapshot_id=snapshot_id,
    )
    run._audit_state_transitions(transitions, now, EvidenceSource.OPERATOR_CONFIRMED, snapshot_id)
    run._after_transitions(transitions, now)
    if transitions:
        run.source.on_station_state(run.sm.state, now)

    if action.action_type == OperatorActionType.BEGIN_CHECKS and run.mode == RunMode.VIDEO:
        # VideoSource keeps loading_complete False until told checks may begin.
        reply = run.source.apply_control({"type": "begin_checks"}, now)
        _invalidate(run, "loading state changed (begin checks)")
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
    _invalidate(run, f"article {object_id} resolution applied to the simulator")
    if not reply.get("ok", False):
        run.record(
            AuditEventType.SYSTEM_HEALTH,
            f"Simulator could not apply article resolution for {object_id}: {reply.get('message', '')}",
            now,
            data={"object_id": object_id, "resolution": resolution, "reply": reply},
        )


def _invalidate(run: Run, reason: str) -> None:
    fn = getattr(run, "invalidate_result", None)
    if callable(fn):
        fn(reason)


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
                    f"Unknown fault preset {short_repr(preset_id)}",
                    {"available": [p.get("id") for p in presets]},
                )
            label = str(preset.get("label") or preset_id)
        cmd: dict[str, Any] = {"type": "inject", "preset_id": preset_id}
    else:
        cmd = validate_fault_command(dict(command or {}))
    reply = run.source.apply_control(cmd, now)
    # H4: the world may have changed; whatever the reply, the last evaluation no longer
    # describes it. CONFIRM_CLEAR / DISPATCH wait for a fresh frame.
    _invalidate(run, f"fault injected ({preset_id or cmd.get('action') or cmd.get('type')})")
    if not reply.get("ok", False):
        raise RuntimeApiError(
            409,
            "FAULT_REJECTED",
            str(reply.get("message") or "The source rejected the fault command."),
            {"command": cmd, "reply": reply},
        )
    name = label or preset_id or str(cmd.get("type", "custom"))
    preset_meta = next((p for p in (presets or []) if p.get("id") == preset_id), None) if preset_id else None
    if preset_meta is not None and preset_meta.get("category") == "recovery":
        # Recovery presets (operator re-check, move item to bin ...) restore or resolve something;
        # they are demo controls, not faults, and must not be audited as FAULT_INJECTED.
        run.record(
            AuditEventType.CYCLE_EVENT,
            f"Recovery action (demo control): {name}" + (f" — {reply['message']}" if reply.get("message") else ""),
            now,
            data={"kind": "recovery", "preset_id": preset_id, "command": cmd, "reply": reply, "label": name},
        )
        run.refresh_snapshot(now)
        return reply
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
    _invalidate(run, "injected faults cleared")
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
