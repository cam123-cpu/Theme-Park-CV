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
from typing import Any

from app.domain.models import (
    CheckStatus,
    EvaluationResult,
    Occupancy,
    OverlaySeat,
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
        seats.append(OverlaySeat(seat_id=s.seat_id, polygon=s.polygon, status=status, occupant=s.occupant))  # type: ignore[arg-type]
    return overlay.model_copy(update={"seats": seats})


def vision_message(overlay: VisionOverlay, result: EvaluationResult | None = None) -> dict[str, Any]:
    return {"type": VISION_MESSAGE_TYPE, "data": with_seat_status(overlay, result).model_dump(mode="json")}
