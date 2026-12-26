"""The audit check of a run that is still going on. The live loop saves and deletes while the check reads: it must not
have to wait for the check, and what it does must not look like tampering."""

from __future__ import annotations

import os
import sqlite3
import threading

import pytest

from app.audit import export as export_mod
from app.audit.export import LiveTail, build_export, verify_context, verify_run
from app.audit.retention import thin_snapshots
from app.config import load_ride_config
from app.domain.models import AuditEventType
from app.runtime.clock import ManualClock
from app.runtime.factories import DefaultRunFactory
from app.runtime.run_manager import RunManager, RunRequest
from app.storage import db as db_mod
from app.storage.db import CHECKPOINT_EVERY_EVENTS, Database


@pytest.fixture
def run(tmp_path):
    """A run that goes on, with 12 routine pictures that the clean-up may delete."""
    db = Database(tmp_path / "live.sqlite3")
    mgr = RunManager(load_ride_config(), db, factory=DefaultRunFactory(),
                     clock_factory=lambda s: ManualClock(start=1000.0, speed=s), loop_enabled=False)
    mgr.start_run(RunRequest(scenario_id="lap_bar_open", seed=7))
    for _ in range(12):
        note(mgr.run)
    yield mgr.run
    db.close()


def note(run):
    now = run.clock.now()
    run.record(AuditEventType.SYSTEM_HEALTH, "routine", now, snapshot_id=run.store_evidence(now))


def tail(run):
    return LiveTail(run.audit.last_seq, run.audit.last_hash)


def check(run):
    return verify_run(run.db, run.run_id, live=tail(run))


def report(run):
    return build_export(run.db, run.run_id, live=tail(run))["chain_verification"]


def while_reading(monkeypatch, what):
    """Runs ``what`` in another thread, as the live loop does, once the check has read its first picture. Returns a
    list that says whether it was done before the check went on."""
    done, real, first = [], db_mod._digest, [True]

    def digest(row):
        if first:
            first.clear()
            t = threading.Thread(target=what, daemon=True)
            t.start()
            t.join(5)
            done.append(not t.is_alive())
        return real(row)

    monkeypatch.setattr(db_mod, "_digest", digest)
    return done


@pytest.mark.parametrize("look", [check, report])
def test_the_live_loop_goes_on_during_the_check_and_is_not_taken_for_tampering(run, monkeypatch, look):
    """With thousands of pictures the check takes seconds, and the live picture stood still for that long. Reading
    them one by one instead made it say FAILED as soon as the clean-up deleted a picture in between."""
    deleted = []
    done = while_reading(monkeypatch, lambda: (deleted.extend(thin_snapshots(run, cap=1, force=True)), note(run)))
    found = look(run)
    assert done == [True], "the live loop had to wait for the check"
    assert deleted and found["ok"] is True, found
    assert look(run)["ok"] is True  # and the next check sees the clean-up, with its record


def test_an_export_is_from_one_moment(run, monkeypatch):
    """Its events and its list of pictures are read one after the other."""
    before = run.db.snapshot_ids(run.run_id)
    while_reading(monkeypatch, lambda: thin_snapshots(run, cap=1, force=True))
    out = build_export(run.db, run.run_id, live=tail(run))
    assert [s["snapshot_id"] for s in out["snapshots"]] == before and all(s["sha256"] for s in out["snapshots"])
    assert {e["snapshot_id"] for e in out["events"] if e.get("snapshot_id")} <= set(before)
    assert run.db.snapshot_ids(run.run_id) != before


def test_a_line_that_the_live_loop_adds_to_the_signed_log_is_no_tampering(run, monkeypatch):
    """It adds one every 5 seconds. Added between the two looks at the log, it read "Anchor log truncated"."""
    lines = run.db.anchor_log.lines

    def then_one_more():
        seen = lines()
        for _ in range(CHECKPOINT_EVERY_EVENTS):
            run.record(AuditEventType.SYSTEM_HEALTH, "busy", run.clock.now())
        return seen

    before = run.db.anchor_head()
    monkeypatch.setattr(run.db.anchor_log, "lines", then_one_more)
    ctx = verify_context(run.db)
    assert run.db.anchor_head() > before, "this test needs a new line"
    assert ctx.index.problems == []


@pytest.mark.parametrize("look", [check, report])
def test_the_log_is_read_before_the_events_it_speaks_of(run, monkeypatch, look):
    """The other way round, the log could name an event that this look at the database does not have yet."""

    def late(db):
        for _ in range(CHECKPOINT_EVERY_EVENTS):
            run.record(AuditEventType.SYSTEM_HEALTH, "busy", run.clock.now())
        return verify_context(db)

    monkeypatch.setattr(export_mod, "verify_context", late)
    assert look(run)["ok"] is True


def test_one_moment_shows_nothing_newer_and_cannot_write(run):
    before = run.db.snapshot_ids(run.run_id)
    with run.db.one_moment() as then:
        note(run)  # before the first look: the moment is when the block starts
        assert then.snapshot_ids(run.run_id) == before == run.db.snapshot_ids(run.run_id)[:-1]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            then.delete_snapshots(run.run_id, before)
        with then.one_moment() as again:  # a check inside an export
            assert again is then
    with pytest.raises(sqlite3.ProgrammingError):  # closed: it must not keep the file open
        then.snapshot_ids(run.run_id)
    assert len(run.db.snapshot_ids(run.run_id)) == len(before) + 1


def test_without_wal_the_check_keeps_the_lock(tmp_path):
    """In a database in memory there is no second connection, and on a drive without WAL a reader would make the live
    loop's saving fail ("database is locked"), which is a FAULT. So there the live loop waits, as before."""
    memory, no_wal = Database(":memory:"), Database(tmp_path / "x.sqlite3")
    assert no_wal._wal and not memory._wal
    no_wal._wal = False
    for db in (memory, no_wal):
        free = []
        with db.one_moment() as now:
            assert now is db
            t = threading.Thread(target=lambda db=db, free=free: free.append(db._lock.acquire(blocking=False)))
            t.start()
            t.join()
        assert free == [False]
        db.close()


@pytest.mark.skipif(os.name == "nt", reason="Windows does not remove an open file")
def test_a_database_that_was_removed_while_the_app_runs_can_still_be_checked(run, tmp_path, caplog):
    for f in tmp_path.glob("live.sqlite3*"):
        f.unlink()
    assert check(run)["ok"] is True
    assert "a second time" in caplog.text
    assert not list(tmp_path.glob("live.sqlite3*")), "a check must not make a new, empty database"
