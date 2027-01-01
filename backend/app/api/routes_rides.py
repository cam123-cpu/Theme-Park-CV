"""The ride log as a file for a spreadsheet. Counts only, nothing about a person."""

from __future__ import annotations

import anyio.to_thread
from fastapi import APIRouter
from fastapi.responses import Response

from app.runtime.ride_log import rides_csv

from .deps import Ctx

router = APIRouter(prefix="/api", tags=["rides"])


@router.get("/rides.csv")
async def rides_file(ctx: Ctx) -> Response:
    body = await anyio.to_thread.run_sync(lambda: rides_csv(ctx.db.list_rides()))
    return Response(body, media_type="text/csv; charset=utf-8", headers={"Content-Disposition": 'attachment; filename="rides.csv"'})
