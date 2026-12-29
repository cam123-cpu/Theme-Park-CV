"""Structured per-frame vision overlay (VIDEO mode) for client-side rendering.

The pipeline builds a ``VisionOverlay`` (contract in ``app.domain.models``) for every
processed frame; the run publishes it over the WebSocket as
``{"type": "vision", "data": <VisionOverlay>}`` (<= 15 Hz, newest only). Seat status
comes from the evaluator's result for the same frame when available (the real check
outcome), otherwise the pipeline's own provisional status, which is never better than
UNKNOWN for an occupied seat (restraint is not observable).
"""

from __future__ import annotations

import math
from collections.abc import Collection
from typing import Any

from app.domain.models import (
    CheckStatus,
    EvaluationResult,
    Occupancy,
    SeatObservation,
    SeatReadings,
    VisionOverlay,
)

VISION_MESSAGE_TYPE = "vision"
#: Max publish rate of vision messages.
VISION_MAX_HZ = 15.0


def finite(v: float, nd: int = 1) -> float:
    v = float(v)
    return round(v, nd) if math.isfinite(v) else 0.0


def provisional_seat_status(seat_state: str) -> str:
    """Pipeline-only status from the annotation seat label. The pipeline cannot pass a seat
    (no restraint model), so an occupied / unverifiable seat is UNKNOWN."""
    return "EMPTY" if seat_state.split(" ", 1)[0] == "EMPTY" else "UNKNOWN"


def seat_status_from_result(status: CheckStatus, occupancy: Occupancy) -> str:
    if status == CheckStatus.FAULT:
        return "HOLD"
    if status == CheckStatus.NOT_APPLICABLE:
        return "EMPTY" if occupancy == Occupancy.EMPTY else "UNKNOWN"
    if status == CheckStatus.PASS and occupancy == Occupancy.EMPTY:
        return "EMPTY"
    return status.value if status.value in ("PASS", "WARN", "HOLD", "UNKNOWN") else "UNKNOWN"


def with_seat_status(overlay: VisionOverlay, result: EvaluationResult | None) -> VisionOverlay:
    """Copy of ``overlay`` with seat statuses from the evaluator result of the same frame."""
    if result is None or result.frame_id != overlay.frame_id:
        return overlay
    views = {s.seat_id: s for s in result.seats}
    seats = []
    for s in overlay.seats:
        v = views.get(s.seat_id)
        status = seat_status_from_result(v.status, v.occupancy) if v is not None else s.status
        seats.append(s.model_copy(update={"status": status}))
    return overlay.model_copy(update={"seats": seats})


def _probs(value: Any) -> dict[str, float] | None:
    """Finite scores in [0, 1] only; anything else is dropped rather than shown."""
    if not isinstance(value, dict):
        return None
    out = {
        str(k): float(v)
        for k, v in value.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0.0 <= v <= 1.0
    }
    return out or None


def view_problem(light: float, min_light: float, covered: float, max_covered: float) -> str | None:
    """Why the whole picture cannot be read (same limits as the camera health check), or None."""
    if light < min_light:
        return "picture too dark or too bright"
    if covered > max_covered:
        return "camera looks covered, or the wall behind is too plain"
    return None


WEBCAM_BACK_NOTE = "webcam came back"  # the bench screen reads this word (bench/readings.ts)
RECORDED_NOTE = "recorded clip"  # and this one: a clip must never look like the live camera


def seat_readings(
    detail: dict[str, Any], blocked: str | None = None, restraint: str | None = None, belt: str | None = None
) -> SeatReadings:
    """Raw scores from ``SeatObservation.detail`` (docs/team/CONTRACTS.md, contract 4), for display only, with
    what the app decided from them (``restraint``, ``belt``).
    A model gives confident scores for a black picture too, so a seat that cannot be seen shows none."""
    if "calibration" in detail:
        blocked = "seat map does not fit this camera"
    fits = blocked is None

    def gate(key: str) -> str | None:
        v = detail.get(key)
        return v if isinstance(v, str) else None

    def not_loaded(key: str) -> bool:
        # The model file is in the models folder but could not be loaded. Without this the screen would say
        # "No model yet", which sends the reader looking for a missing file.
        error = detail.get(key)
        return isinstance(error, str) and bool(error)

    reason = detail.get("reason")
    return SeatReadings(
        restraint_probs=_probs(detail.get("restraint_probs")) if fits else None,
        restraint_gate=gate("restraint_gate"),
        restraint_state=restraint if fits and isinstance(restraint, str) else None,
        restraint_not_loaded=not_loaded("restraint_model_error"),
        belt_probs=_probs(detail.get("belt_probs")) if fits else None,
        belt_gate=gate("belt_gate"),
        belt_state=belt if fits and isinstance(belt, str) else None,
        belt_not_loaded=not_loaded("belt_model_error"),
        blocked=blocked,
        unsure=reason if isinstance(reason, str) else None,
    )


def with_readings(
    overlay: VisionOverlay, observations: list[SeatObservation], problem: str | None = None,
    phone_model: dict[str, Any] | None = None, phone_scores: dict[str, float] | None = None, hands_unseen: Collection[str] = (),
) -> VisionOverlay:
    """Copy of ``overlay`` carrying each observed seat's raw scores; ``problem`` blanks every seat.
    ``phone_model``: ``phone_gate`` and ``phone_not_loaded``, the same for every seat. ``phone_scores``: seat -> what
    the phone model said about the hands there. ``hands_unseen``: the seats where it did not look at all of them."""
    by_id = {}
    for o in observations:
        blocked = problem or ("seat blocked from view" if o.occluded else None)
        r = seat_readings(o.detail, blocked, o.restraint.value, o.belt.value)
        score = (phone_scores or {}).get(o.seat_id) if r.blocked is None else None
        hands = {"phone_score": score, "phone_hands_unseen": r.blocked is None and o.seat_id in hands_unseen}
        by_id[o.seat_id] = r.model_copy(update={**(phone_model or {}), **hands})
    return overlay.model_copy(
        update={"seats": [s.model_copy(update={"readings": by_id.get(s.seat_id)}) for s in overlay.seats]}
    )


def vision_message(overlay: VisionOverlay, result: EvaluationResult | None = None) -> dict[str, Any]:
    return {"type": VISION_MESSAGE_TYPE, "data": with_seat_status(overlay, result).model_dump(mode="json")}
