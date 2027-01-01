"""Ride log: how often the ride ran, and how many people were on it.

Counts only. A row holds no name, no track id, no picture and nothing else about a person. Nothing here decides
anything: no check reads it, and a row that cannot be saved never stops the station.

A ride is counted when the operator sends the train off. A seat the app was not sure about is counted apart, never
quietly as empty or as taken.
"""

from __future__ import annotations

import csv
import io
import logging
import time
from typing import Any

from app.domain.models import CameraStatus, EvaluationResult, Occupancy, RideData, RunMode
from app.storage.db import Database

log = logging.getLogger(__name__)

COLUMNS = ("started", "ride", "source", "ride_number", "people", "seats_unsure", "seats", "seconds", "run_id")


def source_kind(mode: RunMode, video_source: str | None) -> str:
    """Where the numbers come from, so a practice run is never added up with a real camera. Never the file's name:
    it can hold somebody's name."""
    if mode == RunMode.SIMULATOR:
        return "simulator"
    return "camera" if (video_source or "").startswith("webcam:") else "recorded clip"


def count_people(result: EvaluationResult | None) -> tuple[int, int, int]:
    """(seats taken, seats nobody can be sure about, all seats)"""
    seats = result.seats if result else []
    taken = sum(s.occupancy == Occupancy.OCCUPIED for s in seats)
    return taken, sum(s.occupancy == Occupancy.UNKNOWN for s in seats), len(seats)


class RideLog:
    """The rides of one run."""

    def __init__(self, db: Database, run_id: str, ride_name: str, source: str) -> None:
        self.db, self.run_id, self.ride_name, self.source = db, run_id, ride_name, source
        self.rides = self.people = self.unsure = 0
        self.last_people: int | None = None
        self.last_seconds: float | None = None
        self.not_saved = 0
        self._left_at: float | None = None

    def sent_off(self, result: EvaluationResult | None, t: float) -> None:
        taken, unsure, seats = count_people(result)
        self.rides += 1
        self.people += taken
        self.unsure += unsure
        self.last_people, self.last_seconds, self._left_at = taken, None, t
        try:
            self.db.insert_ride(self.run_id, self.rides, time.time(), self.ride_name, self.source, taken, unsure, seats)
        except Exception:
            self.not_saved += 1
            log.exception("ride %s could not be saved", self.rides)

    def came_back(self, t: float) -> None:
        if self._left_at is None or self.source != "simulator":
            return  # with a camera the station goes on by a timer: nobody saw the train come back
        self.last_seconds, self._left_at = max(0.0, t - self._left_at), None
        try:
            self.db.set_ride_seconds(self.run_id, self.rides, self.last_seconds)
        except Exception:
            log.exception("the length of ride %s could not be saved", self.rides)

    def view(self, result: EvaluationResult | None, camera: CameraStatus | None) -> RideData:
        """What the screen shows. Without a good picture nobody knows who sits there now, so then it says nothing."""
        taken, unsure, seats = count_people(result)
        known = camera == CameraStatus.OK and seats > 0
        return RideData(
            source=self.source, people_now=taken if known else None, seats_unsure=unsure if known else 0, seats=seats,
            rides=self.rides, people_total=self.people, unsure_total=self.unsure, last_people=self.last_people,
            last_seconds=self.last_seconds, not_saved=self.not_saved,
        )  # fmt: skip


def rides_csv(rows: list[dict[str, Any]]) -> str:
    """One line per ride, oldest first. Opens in Excel, Numbers and Google Sheets."""
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(COLUMNS)
    for r in rows:
        name = str(r["ride_name"])
        w.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["started_at"])),
            f"'{name}" if name[:1] in "=+-@" else name,  # a spreadsheet would run it as a formula
            r["source"], r["ride_number"], r["people"], r["seats_unsure"], r["seats"],
            "" if r["seconds"] is None else round(r["seconds"], 1), r["run_id"],
        ])  # fmt: skip
    return out.getvalue()
