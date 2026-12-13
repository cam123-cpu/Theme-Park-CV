"""Run lifecycle, controls, faults, operator actions, audit queries and exports."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict

from app.audit.events import verify_chain
from app.audit.export import build_export
from app.audit.report import render_html_report
from app.domain.models import (
    AuditEvent,
    OperatorAction,
    OperatorActionResult,
    OperatorActionType,
    RunSummary,
    StationSnapshot,
)
from app.runtime.errors import RuntimeApiError
from app.runtime.run_manager import RunRequest

from .deps import AppContext, Ctx

router = APIRouter(prefix="/api/runs", tags=["runs"])


class ControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["play", "pause", "reset", "speed", "load_scenario"]
    value: Any = None


class FaultRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preset_id: str | None = None
    command: dict[str, Any] | None = None


class OperatorActionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action_type: OperatorActionType
    operator_id: str = "operator-demo"
    target_id: str | None = None
    reason: str | None = None
    timestamp: float | None = None  # ignored; the server stamps run-clock time


def _run_not_found(run_id: str) -> RuntimeApiError:
    return RuntimeApiError(404, "RUN_NOT_FOUND", f"Run {run_id!r} not found")


@router.post("", status_code=201, response_model=StationSnapshot)
async def start_run(req: RunRequest, ctx: Ctx) -> StationSnapshot:
    return await ctx.manager.call(ctx.manager.start_run, req)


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
    return await ctx.manager.call(ctx.manager.control, req.action, req.value)


@router.post("/current/faults")
async def inject_fault(req: FaultRequest, ctx: Ctx) -> dict[str, Any]:
    reply = await ctx.manager.call(ctx.manager.inject_fault, req.preset_id, req.command)
    return {"ok": True, "reply": reply}


@router.delete("/current/faults")
async def clear_faults(ctx: Ctx) -> dict[str, Any]:
    reply = await ctx.manager.call(ctx.manager.clear_faults)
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
    return await ctx.manager.call(ctx.manager.operator_action, action)


def _require_run(ctx: AppContext, run_id: str) -> RunSummary:
    summary = ctx.manager.run_summary(run_id)
    if summary is None:
        raise _run_not_found(run_id)
    return summary


@router.get("/{run_id}/events", response_model=list[AuditEvent])
async def events(
    run_id: str,
    ctx: Ctx,
    after_seq: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=10000)] = 1000,
) -> list[AuditEvent]:
    _require_run(ctx, run_id)
    return ctx.db.get_events(run_id, after_seq=after_seq, limit=limit)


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


@router.get("/{run_id}/export.json")
async def export_json(run_id: str, ctx: Ctx) -> JSONResponse:
    summary = _require_run(ctx, run_id)
    export = build_export(ctx.db, run_id, summary)
    if export is None:
        raise _run_not_found(run_id)
    return JSONResponse(
        export, headers={"Content-Disposition": f'attachment; filename="{run_id}-audit.json"'}
    )


@router.get("/{run_id}/report.html", response_class=HTMLResponse)
async def report_html(run_id: str, ctx: Ctx) -> HTMLResponse:
    summary = _require_run(ctx, run_id)
    export = build_export(ctx.db, run_id, summary)
    if export is None:
        raise _run_not_found(run_id)
    return HTMLResponse(render_html_report(export))


@router.get("/{run_id}/verify")
async def verify(run_id: str, ctx: Ctx) -> dict[str, Any]:
    _require_run(ctx, run_id)
    events = ctx.db.get_event_dicts(run_id)
    ok, bad = verify_chain(events)
    return {"run_id": run_id, "ok": ok, "first_bad_seq": bad, "event_count": len(events)}
