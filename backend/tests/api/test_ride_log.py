"""The ride log: how often the ride ran and how many people were on it. Counts only."""

from __future__ import annotations

import csv
import io
import sqlite3

import pytest

from app.domain.models import (
    CameraStatus,
    DispatchDecision,
    Occupancy,
    OperatorAction,
    OperatorActionType,
    RunMode,
    StationState,
)
from app.runtime.clock import ManualClock
from app.runtime.factories import DefaultRunFactory
from app.runtime.ride_log import COLUMNS, RideLog, count_people, rides_csv, source_kind
from app.runtime.run_manager import RunManager, RunRequest
from app.storage.db import Database


@pytest.fixture
def real(loaded_config, db):
    return RunManager(loaded_config, db, factory=DefaultRunFactory(),
                      clock_factory=lambda s: ManualClock(start=1000.0, speed=s), loop_enabled=False)  # fmt: skip


def _until(m, good, limit=600):
    for _ in range(limit):
        if good(m.current_snapshot()):
            return m.current_snapshot()
        m.run.clock.advance(0.1)
        m.tick()
    raise AssertionError("never happened")


def _ride(m):
    """Loads, sends the train off and waits until it is back. Returns what the screen showed just before."""
    before = _until(m, lambda s: s.actions.can_confirm)
    for kind in (OperatorActionType.CONFIRM_CLEAR, OperatorActionType.DISPATCH):
        assert m.operator_action(OperatorAction(action_type=kind, timestamp=0)).accepted
    _until(m, lambda s: s.station_state == StationState.UNLOADING)
    return before


def test_a_ride_is_counted_with_the_people_who_were_in_the_seats(real, db):
    real.start_run(RunRequest(scenario_id="all_clear", seed=7))
    before = _ride(real)
    seated = sum(s.occupancy == Occupancy.OCCUPIED for s in before.seats)
    assert seated > 0 and before.ride_data.people_now == seated and before.ride_data.rides == 0
    d = real.current_snapshot().ride_data
    c = real.run.config.cycle
    assert (d.rides, d.people_total, d.last_people, d.source) == (1, seated, seated, "simulator")
    assert d.last_seconds == pytest.approx(c.dispatching_s + c.cycle_running_s)
    (row,) = db.list_rides()
    assert (row["ride_number"], row["people"], row["seats"]) == (1, seated, len(before.seats))
    assert row["seconds"] == pytest.approx(d.last_seconds)


def test_the_counts_stay_when_the_run_with_its_pictures_is_deleted(real, db):
    real.start_run(RunRequest(scenario_id="all_clear", seed=7))
    _ride(real)
    run_id = real.run.run_id
    real.stop_run("test")
    db.delete_run(run_id)
    assert db.get_run(run_id) is None and [r["run_id"] for r in db.list_rides()] == [run_id]


def test_nothing_about_a_person_is_in_the_file(db):
    """Somebody who adds a name, a track id or a picture here has to change this test first."""
    assert COLUMNS == ("started", "ride", "source", "ride_number", "people", "seats_unsure", "seats", "seconds", "run_id")
    cols = {r["name"] for r in db._conn.execute("PRAGMA table_info(rides)")}
    assert cols == {"run_id", "ride_number", "started_at", "ride_name", "source", "people", "seats_unsure", "seats", "seconds"}


def test_a_row_that_cannot_be_saved_does_not_stop_the_station(real, db, monkeypatch):
    def full(*a, **k):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(db, "insert_ride", full)
    monkeypatch.setattr(db, "set_ride_seconds", full)
    real.start_run(RunRequest(scenario_id="all_clear", seed=7))
    _ride(real)
    snap = real.current_snapshot()
    assert snap.decision != DispatchDecision.FAULT and (snap.ride_data.rides, snap.ride_data.not_saved) == (1, 1)


def test_an_unsure_seat_is_neither_empty_nor_taken(real, db):
    real.start_run(RunRequest(scenario_id="all_clear", seed=7))
    _until(real, lambda s: s.actions.can_confirm)
    result = real.run.last_result
    taken, unsure, seats = count_people(result)
    i = next(i for i, s in enumerate(result.seats) if s.occupancy == Occupancy.OCCUPIED)
    changed = [s.model_copy(update={"occupancy": Occupancy.UNKNOWN}) if j == i else s for j, s in enumerate(result.seats)]
    result = result.model_copy(update={"seats": changed})
    assert count_people(result) == (taken - 1, unsure + 1, seats)
    log = RideLog(db, "r", "Ride", "camera")
    log.sent_off(result, 1.0)
    assert (log.people, log.unsure) == (taken - 1, unsure + 1)
    assert log.view(result, CameraStatus.OK).people_now == taken - 1
    for bad in (CameraStatus.FAILED, CameraStatus.STALE, CameraStatus.DEGRADED, None):
        assert log.view(result, bad).people_now is None
    assert log.view(None, CameraStatus.OK).people_now is None


def test_an_old_picture_says_nothing_about_who_sits_there_now(manager, factory):
    manager.start_run(RunRequest())
    manager.run.clock.advance(0.1)
    manager.tick()
    assert manager.run.camera_now(manager.run.clock.now()) == CameraStatus.OK
    factory.source.dead = True
    manager.run.clock.advance(5.0)
    manager.tick()
    assert manager.run.camera_now(manager.run.clock.now()) == CameraStatus.STALE
    assert manager.current_snapshot().ride_data.people_now is None


def test_a_clip_never_counts_as_the_camera_and_its_name_stays_out():
    assert source_kind(RunMode.VIDEO, "webcam:0") == "camera"
    assert source_kind(RunMode.VIDEO, "/clips/anna.mp4") == source_kind(RunMode.VIDEO, "sample:x") == "recorded clip"
    assert source_kind(RunMode.SIMULATOR, None) == "simulator"


def test_an_older_database_gets_the_table(tmp_path):
    f = tmp_path / "old.sqlite3"
    db = Database(f)
    db._conn.execute("DROP TABLE rides")
    db._conn.commit()
    db.close()
    db = Database(f)
    db.insert_ride("r", 1, 0.0, "=1+1", "camera", 2, 0, 2)
    db.set_ride_seconds("r", 1, 61.25)
    rows = list(csv.DictReader(io.StringIO(rides_csv(db.list_rides()))))
    db.close()
    assert rows[0]["ride"] == "'=1+1" and rows[0]["people"] == "2" and rows[0]["seconds"] == "61.2"


def test_the_file_can_be_downloaded():
    from fastapi.testclient import TestClient

    from app.main import AppSettings, create_app

    app = create_app(AppSettings(db_path=":memory:", autostart=False, loop_enabled=False))
    with TestClient(app) as c:
        app.state.ctx.db.insert_ride("r", 1, 0.0, "Ride", "camera", 2, 0, 2)
        r = c.get("/api/rides.csv")
    assert r.status_code == 200 and "rides.csv" in r.headers["content-disposition"]
    assert r.text.splitlines()[0] == ",".join(COLUMNS) and len(r.text.splitlines()) == 2


def test_with_a_camera_nobody_saw_the_train_come_back():
    """The station goes on by a timer then. That time says nothing about the ride, so it stays unknown."""
    from app.runtime.ride_log import RideLog

    class Db:
        def insert_ride(self, *a): ...
        def set_ride_seconds(self, *a):
            raise AssertionError("made up")

    for source in ("camera", "recorded clip"):
        ride_log = RideLog(Db(), "r", "Coaster", source)
        ride_log.sent_off(None, 10.0)
        ride_log.came_back(20.0)
        assert ride_log.last_seconds is None
