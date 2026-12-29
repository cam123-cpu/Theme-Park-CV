from __future__ import annotations

import pytest

from app.audit.events import AuditLog
from app.domain.models import AuditEventType, EvidenceSource, RunMode, RunSummary
from app.runtime.clock import ManualClock, RunClock
from app.storage.db import Database


def _summary(run_id: str, started: float) -> RunSummary:
    return RunSummary(run_id=run_id, mode=RunMode.SIMULATOR, scenario_id="all_clear", started_at=started,
                      config_hash="h", source_version="v")


def test_storage_round_trip(db):
    db.insert_run(_summary("r1", 1.0), {"config_version": "x"})
    log = AuditLog("r1", "h", listeners=[db.append_event])
    for i in range(3):
        log.append(AuditEventType.CYCLE_EVENT, f"e{i}", timestamp=float(i), source=EvidenceSource.SYSTEM_HEALTH,
                   source_version="v", data={"i": i})
    assert [e.seq for e in db.get_events("r1")] == [1, 2, 3]
    assert [e.seq for e in db.get_events("r1", after_seq=1, limit=1)] == [2]
    assert db.get_events("r1") == log.events
    assert db.get_run("r1").run_id == "r1"
    assert db.get_run_config("r1") == {"config_version": "x"}
    db.insert_snapshot("s1", "r1", 7, 2.0, '{"a":1}', b"jpg")
    db.insert_snapshot("s2", "r1", 8, 3.0, '{"a":2}', None)
    assert db.get_snapshot_json("r1", "s1") == '{"a":1}'
    assert db.get_snapshot_jpeg("r1", "s1") == b"jpg"
    assert db.get_snapshot_jpeg("r1", "s2") is None
    assert [s["has_jpeg"] for s in db.list_snapshots("r1")] == [True, False]
    updated = db.get_run("r1").model_copy(update={"ended_at": 9.0, "frames": 5})
    db.update_run(updated)
    assert db.get_run("r1").ended_at == 9.0 and db.get_run("r1").frames == 5


def test_digests_of_some_are_the_digests_of_all(db):
    db.insert_run(_summary("r1", 1.0), {})
    for i in range(4):
        db.insert_snapshot(f"s{i}", "r1", i, 9.0 - i, f'{{"a":{i}}}', b"jpg%d" % i if i else None)
    every = {d["snapshot_id"]: d for d in db.snapshot_digests("r1")}
    assert list(every) == ["s0", "s1", "s2", "s3"] and every["s0"]["jpeg_sha256"] is None
    assert db.snapshot_digests("r1", ["s2", "gone", "s0"]) == [every["s2"], every["s0"]]
    assert db.snapshot_digests("r1", []) == [] == db.snapshot_digests("other")
    assert db.snapshot_ids("r1") == ["s3", "s2", "s1", "s0"], "oldest first"


def test_a_deleted_picture_is_gone_from_the_file(tmp_path):
    """Not only its row: SQLite normally leaves the bytes in the file until something else needs the space."""
    d = Database(tmp_path / "x.sqlite3")
    for run in ("r1", "r2"):
        d.insert_run(_summary(run, 1.0), {})
        for i in range(5):
            d.insert_snapshot(f"{run}-{i}", run, i, float(i), "{}", f"face-{run}-{i} ".encode() * 5000)
    d.delete_snapshots("r1", ["r1-0"])
    d.delete_run("r2", reason="retention")
    d.close()
    left = (tmp_path / "x.sqlite3").read_bytes()
    assert b"face-r1-1 " in left and b"face-r1-0 " not in left and b"face-r2-" not in left
    assert not list(tmp_path.glob("x.sqlite3-*"))


def test_storage_file_uses_wal(tmp_path):
    d = Database(tmp_path / "x.sqlite3")
    mode = d._conn.execute("PRAGMA journal_mode").fetchone()[0]
    d.close()
    assert mode.lower() == "wal"


def test_retention_deletes_oldest_but_protects_active(db):
    for i in range(5):
        db.insert_run(_summary(f"r{i}", float(i)), {})
        db.insert_snapshot(f"s{i}", f"r{i}", 1, 1.0, "{}")
    deleted = db.apply_retention(2, protect="r0")
    assert sorted(deleted) == ["r1", "r2"]
    assert {r.run_id for r in db.list_runs()} == {"r4", "r3", "r0"}
    assert db.list_snapshots("r1") == []


def test_run_clock_speed_and_pause():
    t = [0.0]
    clock = RunClock(speed=1.0, start=500.0, monotonic=lambda: t[0])
    t[0] = 2.0
    assert clock.now() == pytest.approx(502.0)
    clock.set_speed(2.0)
    t[0] = 3.0
    assert clock.now() == pytest.approx(504.0)
    clock.pause()
    t[0] = 10.0
    assert clock.now() == pytest.approx(504.0) and clock.paused
    clock.resume()
    t[0] = 11.0
    assert clock.now() == pytest.approx(506.0)


def test_run_clock_rejects_bad_speed():
    with pytest.raises(ValueError):
        RunClock(speed=5.0)
    clock = RunClock()
    with pytest.raises(ValueError):
        clock.set_speed(0.1)


def test_manual_clock_deterministic():
    c = ManualClock(start=10.0, speed=0.5)
    assert c.advance(1.0) == 10.5
    c.pause()
    assert c.advance(1.0) == 10.5
    c.resume()
    c.set_speed(4.0)
    assert c.advance(0.25) == 11.5
