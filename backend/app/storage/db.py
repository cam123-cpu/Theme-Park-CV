"""SQLite persistence for runs, audit events and evidence snapshots (stdlib sqlite3).

Default file: ``data/ctd.sqlite3`` under the repo root; override with ``CTD_DB_PATH``
(``:memory:`` is supported for tests). One connection guarded by a lock; WAL for files.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

from app.config.loader import REPO_ROOT
from app.domain.models import AuditEvent, RunSummary

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    scenario_id TEXT,
    video_source TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    config_hash TEXT NOT NULL,
    source_version TEXT NOT NULL,
    config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    timestamp REAL NOT NULL,
    event_type TEXT NOT NULL,
    json TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    frame_id INTEGER,
    created_at REAL NOT NULL,
    json TEXT NOT NULL,
    jpeg BLOB
);
CREATE INDEX IF NOT EXISTS idx_snapshots_run ON snapshots(run_id);
"""


def default_db_path() -> str:
    env = os.environ.get("CTD_DB_PATH")
    return env if env else str(REPO_ROOT / "data" / "ctd.sqlite3")


class Database:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = str(path) if path is not None else default_db_path()
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(SCHEMA)
            cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(runs)").fetchall()}
            # Tail anchor (M3): the last seq/hash the runtime appended, so truncation of the
            # newest events is detectable. Added by migration for databases created earlier.
            if "last_seq" not in cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN last_seq INTEGER")
            if "last_hash" not in cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN last_hash TEXT")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- runs ---------------------------------------------------------------
    def insert_run(self, summary: RunSummary, config: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO runs (run_id, mode, scenario_id, video_source, started_at, ended_at,"
                " config_hash, source_version, config_json, summary_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    summary.run_id,
                    summary.mode.value,
                    summary.scenario_id,
                    summary.video_source,
                    summary.started_at,
                    summary.ended_at,
                    summary.config_hash,
                    summary.source_version,
                    json.dumps(config, sort_keys=True),
                    summary.model_dump_json(),
                ),
            )
            self._conn.commit()

    def update_run(self, summary: RunSummary) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET scenario_id=?, ended_at=?, source_version=?, summary_json=? WHERE run_id=?",
                (
                    summary.scenario_id,
                    summary.ended_at,
                    summary.source_version,
                    summary.model_dump_json(),
                    summary.run_id,
                ),
            )
            self._conn.commit()

    def update_run_tail(self, run_id: str, last_seq: int, last_hash: str) -> None:
        """Record the newest appended event (never moves backwards)."""
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET last_seq=?, last_hash=? WHERE run_id=? AND (last_seq IS NULL OR last_seq<=?)",
                (last_seq, last_hash, run_id, last_seq),
            )
            self._conn.commit()

    def get_run_tail(self, run_id: str) -> tuple[int | None, str | None]:
        with self._lock:
            row = self._conn.execute("SELECT last_seq, last_hash FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            return None, None
        return row["last_seq"], row["last_hash"]

    def get_run(self, run_id: str) -> RunSummary | None:
        with self._lock:
            row = self._conn.execute("SELECT summary_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return RunSummary.model_validate_json(row["summary_json"]) if row else None

    def get_run_config(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT config_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return json.loads(row["config_json"]) if row else None

    def list_runs(self, limit: int = 200) -> list[RunSummary]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT summary_json FROM runs ORDER BY started_at DESC, run_id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [RunSummary.model_validate_json(r["summary_json"]) for r in rows]

    def delete_run(self, run_id: str) -> None:
        with self._lock:
            for table in ("events", "snapshots", "runs"):
                self._conn.execute(f"DELETE FROM {table} WHERE run_id=?", (run_id,))
            self._conn.commit()

    def apply_retention(self, keep: int, protect: str | None = None) -> list[str]:
        """Delete the oldest runs beyond ``keep`` (never the protected/active run)."""
        keep = max(1, keep)
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id FROM runs ORDER BY started_at DESC, run_id DESC"
            ).fetchall()
            ids = [r["run_id"] for r in rows]
            doomed = [rid for rid in ids[keep:] if rid != protect]
            for rid in doomed:
                self.delete_run(rid)
        return doomed

    # -- events -------------------------------------------------------------
    def append_event(self, event: AuditEvent) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO events (run_id, seq, timestamp, event_type, json) VALUES (?,?,?,?,?)",
                (event.run_id, event.seq, event.timestamp, event.event_type.value, event.model_dump_json()),
            )
            self._conn.commit()

    def get_events_tail(self, run_id: str, count: int) -> list[AuditEvent]:
        """The newest ``count`` events, ascending by seq."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT json FROM events WHERE run_id=? ORDER BY seq DESC LIMIT ?", (run_id, count)
            ).fetchall()
        return [AuditEvent.model_validate_json(r["json"]) for r in reversed(rows)]

    def get_events(self, run_id: str, after_seq: int = 0, limit: int | None = None) -> list[AuditEvent]:
        sql = "SELECT json FROM events WHERE run_id=? AND seq>? ORDER BY seq"
        params: tuple[Any, ...] = (run_id, after_seq)
        if limit is not None:
            sql += " LIMIT ?"
            params = (*params, limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [AuditEvent.model_validate_json(r["json"]) for r in rows]

    def get_event_dicts(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT json FROM events WHERE run_id=? ORDER BY seq", (run_id,)
            ).fetchall()
        return [json.loads(r["json"]) for r in rows]

    def count_events(self, run_id: str) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM events WHERE run_id=?", (run_id,)).fetchone()
        return int(row["n"])

    def _tamper_event_json(self, run_id: str, seq: int, new_json: str) -> None:
        """Test helper: overwrite a stored event (simulates tampering)."""
        with self._lock:
            self._conn.execute("UPDATE events SET json=? WHERE run_id=? AND seq=?", (new_json, run_id, seq))
            self._conn.commit()

    # -- snapshots ----------------------------------------------------------
    def insert_snapshot(
        self,
        snapshot_id: str,
        run_id: str,
        frame_id: int | None,
        created_at: float,
        snapshot_json: str,
        jpeg: bytes | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO snapshots (snapshot_id, run_id, frame_id, created_at, json, jpeg)"
                " VALUES (?,?,?,?,?,?)",
                (snapshot_id, run_id, frame_id, created_at, snapshot_json, jpeg),
            )
            self._conn.commit()

    def get_snapshot_json(self, run_id: str, snapshot_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT json FROM snapshots WHERE run_id=? AND snapshot_id=?", (run_id, snapshot_id)
            ).fetchone()
        return row["json"] if row else None

    def get_snapshot_jpeg(self, run_id: str, snapshot_id: str) -> bytes | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT jpeg FROM snapshots WHERE run_id=? AND snapshot_id=?", (run_id, snapshot_id)
            ).fetchone()
        return bytes(row["jpeg"]) if row and row["jpeg"] is not None else None

    def list_snapshots(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT snapshot_id, frame_id, created_at, jpeg IS NOT NULL AS has_jpeg FROM snapshots"
                " WHERE run_id=? ORDER BY created_at, snapshot_id",
                (run_id,),
            ).fetchall()
        return [
            {
                "snapshot_id": r["snapshot_id"],
                "frame_id": r["frame_id"],
                "created_at": r["created_at"],
                "has_jpeg": bool(r["has_jpeg"]),
            }
            for r in rows
        ]
