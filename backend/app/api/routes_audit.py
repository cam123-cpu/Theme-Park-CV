"""Audit integrity: anchor log vs database (runs deleted without a tombstone, missing manifests)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Query

from app.audit.export import integrity_report

from .deps import Ctx

router = APIRouter(prefix="/api/audit", tags=["audit"])


@router.get("/integrity")
async def integrity(
    ctx: Ctx,
    deep: Annotated[bool, Query(description="also verify every stored run (slower)")] = False,
) -> dict[str, Any]:
    run = ctx.manager.run
    return integrity_report(ctx.db, active_run_id=run.run_id if run else None, deep=deep)
