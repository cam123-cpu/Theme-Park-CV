"""What scripts/ride_watch.py sees right now, for the screen. That tool runs by itself, mostly with its own camera, and
writes a small file every two seconds. Display only: no check reads it."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Literal

import anyio.to_thread
from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config.loader import REPO_ROOT

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["rides"])

FOLDER = REPO_ROOT / "data" / "ride_watch"
LIVE_S = 10.0  # the tool writes every 2 seconds
SHOWN_S = 12 * 3600.0
MOST = 20


class RideWatchNow(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)
    name: str = Field(max_length=40)
    source: Literal["camera", "clip"]
    running: bool
    updated: float  # the computer's clock
    passes: int = Field(ge=0)
    not_watched_s: float = Field(default=0.0, ge=0)  # could not see the track: any number of trains can have passed
    slow: bool = False  # few pictures a second: a fast train can be missed
    not_saved: int = Field(default=0, ge=0)  # lines that wait for the table
    lost: bool = False  # the camera turned away: nothing is counted
    unsure: int = Field(default=0, ge=0)  # something came by, or not: not counted
    per_hour: float | None = None
    last_seconds: float | None = None
    shake: float | None = None
    word: Literal["LEARNING", "AS USUAL", "CHECKING", "MORE THAN USUAL", "NOT MEASURED"] | None = None
    why: str | None = Field(default=None, max_length=400)


def read_watches(folder: Path, now: float) -> list[RideWatchNow]:
    """Newest first. ``running`` is only true while the tool still writes."""
    out = []
    for f in sorted(folder.glob("*.live.json"))[:200]:
        try:
            if f.stat().st_size > 10_000:
                continue
            w = RideWatchNow.model_validate_json(f.read_bytes())
        except (OSError, ValidationError):
            log.warning("cannot read %s", f.name)
            continue
        age = now - w.updated
        if age <= SHOWN_S:
            out.append(w.model_copy(update={"running": w.running and abs(age) <= LIVE_S}))
    return sorted(out, key=lambda w: -w.updated)[:MOST]


@router.get("/ride-watch", response_model=list[RideWatchNow])
async def ride_watch() -> list[RideWatchNow]:
    return await anyio.to_thread.run_sync(lambda: read_watches(FOLDER, time.time()))
