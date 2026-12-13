"""Run lifecycle, controls, faults, operator actions, audit queries and exports."""

from __future__ import annotations

import asyncio
import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.audit.export import LiveTail, build_export, verify_run
from app.audit.report import render_html_report
from app.domain.models import (
    AuditEvent,
    OperatorAction,
    OperatorActionResult,
    OperatorActionType,
    RunSummary,
    StationSnapshot,
)
from app.runtime.actions import TEXT_LIMITS, text_problem, visible_length
from app.runtime.errors import RuntimeApiError
from app.runtime.run_manager import RunRequest

from .deps import AppContext, Ctx

router = APIRouter(prefix="/api/runs", tags=["runs"])


MAX_VALUE_NODES = 2000  # scalars + containers in one free-form request value
SQLITE_INT_MAX = 2**63 - 1  # larger query integers overflow sqlite3 parameter binding


def ensure_finite(value: Any, depth: int = 0, _budget: list[int] | None = None) -> Any:
    """Reject NaN/Infinity anywhere in a request value (H2), integers too large to be a finite
    float (M1: ``float(10**400)`` raises OverflowError downstream), absurd nesting and more
    than ``MAX_VALUE_NODES`` elements (round 2: bounded validation work per request)."""
    if depth > 20:
        raise ValueError("value is nested too deeply")
    budget = _budget if _budget is not None else [MAX_VALUE_NODES]
    budget[0] -= 1
    if budget[0] < 0:
        raise ValueError(f"value has too many elements (max {MAX_VALUE_NODES})")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite numbers (NaN/Infinity) are not allowed")
    if isinstance(value, int) and not isinstance(value, bool):
        try:
            float(value)
        except OverflowError as e:
            raise ValueError("integer is too large to be a finite number") from e
    if isinstance(value, str) and text_problem("value", value):
        raise ValueError(text_problem("value", value))
    if isinstance(value, dict):
        for k, v in value.items():
            ensure_finite(k, depth + 1, budget)
            ensure_finite(v, depth + 1, budget)
    elif isinstance(value, (list, tuple)):
        for v in value:
            ensure_finite(v, depth + 1, budget)
    return value


class ControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["play", "pause", "reset", "speed", "load_scenario"]
    value: Any = None

    @field_validator("value")
    @classmethod
    def _finite(cls, v: Any) -> Any:
        return ensure_finite(v)


class FaultRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    preset_id: str | None = Field(default=None, max_length=120)
    command: dict[str, Any] | None = None

    @field_validator("command")
    @classmethod
    def _finite(cls, v: Any) -> Any:
        return ensure_finite(v)


class OperatorActionIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action_type: OperatorActionType
    operator_id: str = Field(default="operator-demo", min_length=1, max_length=TEXT_LIMITS["operator_id"])
    target_id: str | None = Field(default=None, max_length=TEXT_LIMITS["target_id"])
    reason: str | None = Field(default=None, max_length=TEXT_LIMITS["reason"])
    timestamp: float | None = None  # ignored; the server stamps run-clock time

    @field_validator("operator_id", "target_id", "reason")
    @classmethod
    def _clean_text(cls, v: str | None, info: Any) -> str | None:
        problem = text_problem(info.field_name, v)
        if problem:
            raise ValueError(problem)
        if info.field_name == "operator_id" and visible_length(v) == 0:
            raise ValueError("operator_id must contain visible characters")
        return v


def _run_not_found(run_id: str) -> RuntimeApiError:
    return RuntimeApiError(404, "RUN_NOT_FOUND", f"Run {run_id!r} not found")


@router.post("", status_code=201, response_model=StationSnapshot)
async def start_run(req: RunRequest, ctx: Ctx) -> StationSnapshot:
    return await ctx.manager.start_run_async(req)


@router.get("", response_model=list[RunSummary])
async def list_runs(ctx: Ctx) -> list[RunSummary]:
    return await ctx.manager.call(ctx.manager.list_runs)


@router.get("/current", response_model=StationSnapshot)
async def current(ctx: Ctx) -> StationSnapshot:
    return await ctx.manager.call(ctx.manager.current_snapshot)


@router.delete("/current", response_model=RunSummary)
async def stop_current(ctx: Ctx) -> RunSummary:
    summary = await ctx.manager.call(ctx.manager.stop_run, "stopped by operator")
    if summary is None:
        raise RuntimeApiError(404, "NO_ACTIVE_RUN", "No run is active.")
    return summary


@router.post("/current/control", response_model=StationSnapshot)
async def control(req: ControlRequest, ctx: Ctx) -> StationSnapshot:
    return await ctx.manager.call_in_thread(ctx.manager.control, req.action, req.value)


@router.post("/current/faults")
async def inject_fault(req: FaultRequest, ctx: Ctx) -> dict[str, Any]:
    reply = await ctx.manager.call_in_thread(ctx.manager.inject_fault, req.preset_id, req.command)
    return {"ok": True, "reply": reply}


@router.delete("/current/faults")
async def clear_faults(ctx: Ctx) -> dict[str, Any]:
    reply = await ctx.manager.call_in_thread(ctx.manager.clear_faults)
    return {"ok": True, "reply": reply}


@router.post("/current/operator-actions", response_model=OperatorActionResult)
async def operator_action(body: OperatorActionIn, ctx: Ctx) -> OperatorActionResult:
    action = OperatorAction(
        action_type=body.action_type,
        operator_id=body.operator_id,
        target_id=body.target_id,
        reason=body.reason,
        timestamp=0.0,
    )
    return await ctx.manager.call_in_thread(ctx.manager.operator_action, action)


def _require_run(ctx: AppContext, run_id: str) -> RunSummary:
    summary = ctx.manager.run_summary(run_id)
    if summary is None:
        raise _run_not_found(run_id)
    return summary


@router.get("/{run_id}/events", response_model=list[AuditEvent])
async def events(
    run_id: str,
    ctx: Ctx,
    after_seq: Annotated[int, Query(ge=0, le=SQLITE_INT_MAX)] = 0,
    limit: Annotated[int, Query(ge=1, le=10000)] = 1000,
    tail: Annotated[int | None, Query(ge=1, le=10000, description="the newest N events (ascending)")] = None,
) -> list[AuditEvent]:
    _require_run(ctx, run_id)
    if tail is not None:
        return ctx.db.get_events_tail(run_id, tail)
    return ctx.db.get_events(run_id, after_seq=after_seq, limit=limit)


def _live(ctx: AppContext, run_id: str) -> LiveTail | None:
    tail = ctx.manager.live_tail(run_id)
    return LiveTail(*tail) if tail else None


@router.get("/{run_id}/snapshots/{snapshot_id}.jpg")
async def snapshot_jpeg(run_id: str, snapshot_id: str, ctx: Ctx) -> Response:
    _require_run(ctx, run_id)
    jpeg = ctx.db.get_snapshot_jpeg(run_id, snapshot_id)
    if jpeg is None:
        raise RuntimeApiError(
            404, "SNAPSHOT_IMAGE_NOT_FOUND", f"No annotated frame stored for snapshot {snapshot_id!r}"
        )
    return Response(content=jpeg, media_type="image/jpeg")


@router.get("/{run_id}/snapshots/{snapshot_id}")
async def snapshot(run_id: str, snapshot_id: str, ctx: Ctx) -> Response:
    _require_run(ctx, run_id)
    data = ctx.db.get_snapshot_json(run_id, snapshot_id)
    if data is None:
        raise RuntimeApiError(404, "SNAPSHOT_NOT_FOUND", f"Snapshot {snapshot_id!r} not found")
    return Response(content=data, media_type="application/json")


RESPONSE_CACHE_ENTRIES = 8
_cache_lock = threading.Lock()


def _cache_get(ctx: AppContext, key: tuple[Any, ...]) -> Any:
    with _cache_lock:
        cache: OrderedDict[tuple[Any, ...], Any] | None = ctx.response_cache
        if cache is None or key not in cache:
            return None
        cache.move_to_end(key)
        return cache[key]


def _cache_put(ctx: AppContext, key: tuple[Any, ...], value: Any) -> None:
    with _cache_lock:
        if ctx.response_cache is None:
            ctx.response_cache = OrderedDict()
        cache: OrderedDict[tuple[Any, ...], Any] = ctx.response_cache
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > RESPONSE_CACHE_ENTRIES:
            cache.popitem(last=False)


async def _cached_render(
    ctx: AppContext, kind: str, run_id: str, render: Callable[[dict[str, Any]], bytes]
) -> bytes:
    """Build export/report bytes in a worker thread (the event loop keeps serving the stream);
    ended runs are immutable, so their output is cached (L2)."""
    summary = _require_run(ctx, run_id)
    live = _live(ctx, run_id)
    cacheable = live is None and summary.ended_at is not None
    key = (kind, run_id, summary.ended_at)
    if cacheable:
        hit = _cache_get(ctx, key)
        if hit is not None:
            return hit  # type: ignore[no-any-return]

    def build() -> bytes:
        export = build_export(ctx.db, run_id, summary, live)
        if export is None:
            raise _run_not_found(run_id)
        return render(export)

    body = await asyncio.to_thread(build)
    if cacheable:
        _cache_put(ctx, key, body)
    return body


def _json_bytes(export: dict[str, Any]) -> bytes:
    return JSONResponse(export).body


@router.get("/{run_id}/export.json")
async def export_json(run_id: str, ctx: Ctx) -> Response:
    body = await _cached_render(ctx, "export", run_id, _json_bytes)
    return Response(
        content=body,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{run_id}-audit.json"'},
    )


@router.get("/{run_id}/report.html", response_class=HTMLResponse)
async def report_html(run_id: str, ctx: Ctx) -> HTMLResponse:
    body = await _cached_render(ctx, "report", run_id, lambda e: render_html_report(e).encode("utf-8"))
    return HTMLResponse(body)


@router.get("/{run_id}/verify")
async def verify(run_id: str, ctx: Ctx) -> dict[str, Any]:
    """Re-verify a run's chain, signatures and anchors in a worker thread (cost is linear in the
    run's events). Concurrent requests for the same run share one computation. Results are
    deliberately *not* cached across requests: verify exists to notice an edit of the DB, key or
    anchor log made after the run ended, so every new request re-reads them (the ``verify``
    rate rule bounds the cost instead)."""
    summary = _require_run(ctx, run_id)
    live = _live(ctx, run_id)
    key = (run_id, summary.ended_at, (live.last_seq, live.last_hash) if live else None)
    inflight: dict[Any, asyncio.Future[dict[str, Any] | None]]
    inflight = ctx.extra.setdefault("verify_inflight", {})  # type: ignore[assignment]
    fut = inflight.get(key)
    if fut is None:
        fut = asyncio.ensure_future(asyncio.to_thread(verify_run, ctx.db, run_id, summary, live))
        inflight[key] = fut
        fut.add_done_callback(lambda _f: inflight.pop(key, None))
    report = await asyncio.shield(fut)
    if report is None:
        raise _run_not_found(run_id)
    return {"run_id": run_id, **report}
