"""Audit integrity: anchor log vs database (runs deleted without a tombstone, missing manifests,
forged or truncated anchor records, runs the current key cannot verify)."""

from __future__ import annotations

from typing import Annotated, Any

import anyio.to_thread
from fastapi import APIRouter, Query

from app.audit.export import DEEP_DEFAULT_LIMIT, DEEP_MAX_LIMIT, integrity_report

from .deps import Ctx

router = APIRouter(prefix="/api/audit", tags=["audit"])


@router.get("/integrity")
async def integrity(
    ctx: Ctx,
    deep: Annotated[bool, Query(description="also verify stored runs (slower; paginated)")] = False,
    limit: Annotated[int, Query(ge=1, le=DEEP_MAX_LIMIT, description="deep mode: runs per page")] = DEEP_DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0, le=2**63 - 1, description="deep mode: first run (oldest first)")] = 0,
) -> dict[str, Any]:
    run = ctx.manager.run
    active = run.run_id if run else None
    # File/HMAC/SQLite work runs in a worker thread so the event loop (live stream) never blocks.
    return await anyio.to_thread.run_sync(
        lambda: integrity_report(ctx.db, active_run_id=active, deep=deep, limit=limit, offset=offset)
    )
