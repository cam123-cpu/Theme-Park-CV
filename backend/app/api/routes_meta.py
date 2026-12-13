"""Health, config, scenario and fault catalogues, vision status."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.domain.models import SCHEMA_VERSION
from app.runtime.run_manager import public_path

from .deps import API_VERSION, Ctx

router = APIRouter(prefix="/api", tags=["meta"])


def _unsafe_config(ctx: Ctx) -> list[str]:
    """Safety-weakening config toggles in force (only loadable with CTD_ALLOW_UNSAFE_CONFIG=1)."""
    try:
        from app.config.loader import unsafe_config_flags

        return list(unsafe_config_flags(ctx.loaded.config))
    except Exception:  # never let a status endpoint fail; fall back to what the loader recorded
        return list(getattr(ctx.loaded, "unsafe_overrides", ()) or ())


def public_vision_status(status: dict[str, Any]) -> dict[str, Any]:
    """L1: never disclose absolute server paths (``model_path`` and any other ``*_path``)."""
    out = dict(status)
    for key, value in status.items():
        if key.endswith("_path") and isinstance(value, str) and value:
            out[key] = public_path(value)
    return out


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
        "vision": public_vision_status(ctx.manager.factory.vision_status()),
        "features": {"webcam": ctx.manager.video_policy.allow_webcam},
        "unsafe_config": _unsafe_config(ctx),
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
        "path": public_path(ctx.loaded.path),
    }


@router.get("/scenarios")
async def scenarios(ctx: Ctx) -> list[dict[str, Any]]:
    return ctx.manager.factory.list_scenarios()


@router.get("/faults")
async def faults(ctx: Ctx) -> list[dict[str, Any]]:
    return ctx.manager.factory.fault_presets()


@router.get("/vision/status")
async def vision_status(ctx: Ctx) -> dict[str, Any]:
    return public_vision_status(ctx.manager.factory.vision_status())
