"""The ride log as a file for a spreadsheet, and as a page to read or print. Counts only, nothing about a person."""

from __future__ import annotations

import time

import anyio.to_thread
from fastapi import APIRouter
from fastapi.responses import HTMLResponse, Response

from app.runtime.ride_log import rides_csv
from app.runtime.ride_report import read_passes, report_html

from . import routes_ride_watch
from .deps import Ctx

router = APIRouter(prefix="/api", tags=["rides"])


@router.get("/rides.csv")
async def rides_file(ctx: Ctx) -> Response:
    body = await anyio.to_thread.run_sync(lambda: rides_csv(ctx.db.list_rides()))
    return Response(body, media_type="text/csv; charset=utf-8", headers={"Content-Disposition": 'attachment; filename="rides.csv"'})


@router.get("/rides/report.html", response_class=HTMLResponse)
async def rides_report(ctx: Ctx) -> HTMLResponse:
    return HTMLResponse(await anyio.to_thread.run_sync(
        lambda: report_html(ctx.db.list_rides(), read_passes(routes_ride_watch.FOLDER), time.time())
    ))  # fmt: skip
