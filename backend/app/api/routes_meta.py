"""Health, config, scenario and fault catalogues, vision status."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.domain.models import SCHEMA_VERSION

from .deps import API_VERSION, Ctx

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health")
async def health(ctx: Ctx) -> dict[str, Any]:
    run = ctx.manager.run
    return {
        "status": "ok",
        "version": API_VERSION,
        "schema_version": SCHEMA_VERSION,
        "mode": run.mode.value if run else None,
        "run_id": run.run_id if run else None,
        "station_state": run.sm.state.value if run else "IDLE",
        "stream_clients": ctx.manager.hub.client_count,
        "vision": ctx.manager.factory.vision_status(),
        "disclaimer": "Decision-support prototype. Simulated interlock. Not a certified safety system.",
    }


@router.get("/config")
async def get_config(ctx: Ctx) -> dict[str, Any]:
    cfg = ctx.loaded.config
    return {
        "config": cfg.model_dump(mode="json"),
        "config_hash": ctx.loaded.config_hash,
        "config_version": cfg.config_version,
        "policy_version": cfg.policy_version,
        "schema_version": SCHEMA_VERSION,
        "seat_ids": cfg.seat_ids(),
        "path": str(ctx.loaded.path),
    }


@router.get("/scenarios")
async def scenarios(ctx: Ctx) -> list[dict[str, Any]]:
    return ctx.manager.factory.list_scenarios()


@router.get("/faults")
async def faults(ctx: Ctx) -> list[dict[str, Any]]:
    return ctx.manager.factory.fault_presets()


@router.get("/vision/status")
async def vision_status(ctx: Ctx) -> dict[str, Any]:
    return ctx.manager.factory.vision_status()
