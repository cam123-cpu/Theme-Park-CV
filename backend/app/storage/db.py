"""SQLite persistence for runs, audit events and evidence snapshots (stdlib sqlite3).

Default file: ``data/ctd.sqlite3`` under the repo root; override with ``CTD_DB_PATH``
(``:memory:`` is supported for tests). One connection guarded by a lock; WAL for files. The audit
check of a whole run reads through a second connection (``one_moment``), so the live loop goes on.

Audit integrity (ARCHITECTURE §9): the audit key and the append-only anchor log live outside
this database (``app.audit.keys``: ``<db dir>/keys/`` by default). ``insert_run`` anchors a
signed run-start record, ``append_event`` anchors a signed checkpoint (last_seq, last_hash)
every ``CHECKPOINT_EVERY_EVENTS`` keyed events or ``CHECKPOINT_INTERVAL_S`` seconds,
``update_run`` on an ended run writes the signed manifest (appended to the anchor log, and a
copy stored in ``runs.manifest_json``), and deleting a run (retention) first appends a signed
tombstone. ``audit_meta`` records the newest anchor-log seq this database appended, so
removing lines from the end of the anchor log is detectable.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from app.audit.keys import (
    AnchorLog,
    AuditKey,
    AuditKeyError,
    default_anchor_path,
    default_key_path,
    load_or_create_key,
    read_key,
)
from app.audit.manifest import (
    checkpoint_record,
    config_json_text,
    config_sha256,
    manifest_record,
    run_started_record,
    tombstone_record,
    unsafe_flags,
)
from app.config.loader import REPO_ROOT
from app.domain.models import AuditEvent, RunSummary

log = logging.getLogger(__name__)
SNAPSHOT_HASH_CACHE = 512
CHECKPOINT_EVERY_EVENTS = 100
CHECKPOINT_INTERVAL_S = 5.0
KEY_RECOVERY_HELP = (
    "Recovery: restore the original key file from a backup (see docs/SAFETY_AND_LIMITATIONS.md, "
    "'Audit key lost or replaced'). Only if the key is truly lost: set CTD_AUDIT_ALLOW_NEW_KEY=1 to "
    "start a new key era (existing keyed runs stay unverifiable) and list the old key_id in "
    "CTD_AUDIT_RETIRED_KEYS."
)


def _loads_or_none(text: Any) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None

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
CREATE TABLE IF NOT EXISTS rides (
    run_id TEXT NOT NULL,
    ride_number INTEGER NOT NULL,
    started_at REAL NOT NULL,
    ride_name TEXT NOT NULL,
    source TEXT NOT NULL,
    people INTEGER NOT NULL,
    seats_unsure INTEGER NOT NULL,
    seats INTEGER NOT NULL,
    seconds REAL,
    PRIMARY KEY (run_id, ride_number)
);
CREATE TABLE IF NOT EXISTS audit_meta (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);
"""


def default_db_path() -> str:
    env = os.environ.get("CTD_DB_PATH")
    return env if env else str(REPO_ROOT / "data" / "ctd.sqlite3")


def _digest(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "snapshot_id": row["snapshot_id"],
        "sha256": hashlib.sha256(str(row["json"]).encode("utf-8")).hexdigest(),
        "jpeg_sha256": hashlib.sha256(bytes(row["jpeg"])).hexdigest() if row["jpeg"] is not None else None,
    }


class Database:
    _wal = False  # whether the file is really in WAL mode, where a reader and a writer never wait for each other

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = str(path) if path is not None else default_db_path()
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.key_path = default_key_path(self.path)
        self.anchor_log = AnchorLog(default_anchor_path(self.path))
        self._key: AuditKey | None = None
        self._manifested: set[str] = set()
        # Newest (seq, hash) appended per run, and checkpoint bookkeeping (count, monotonic time).
        self._tails: dict[str, tuple[int, str]] = {}
        self._cp_state: dict[str, tuple[int, float]] = {}
        self._snap_hashes: OrderedDict[str, tuple[str, str | None]] = OrderedDict()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.path != ":memory:":
                mode = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()  # some network drives cannot do it
                self._wal = str(mode[0]).lower() == "wal"
                self._conn.execute("PRAGMA synchronous=NORMAL")
            # A deleted picture shows people: overwrite it in the file, instead of only marking its space as free.
            self._conn.execute("PRAGMA secure_delete=ON")
            self._conn.executescript(SCHEMA)
            cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(runs)").fetchall()}
            # Tail anchor (M3): the last seq/hash the runtime appended, so truncation of the
            # newest events is detectable. Added by migration for databases created earlier.
            if "last_seq" not in cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN last_seq INTEGER")
            if "last_hash" not in cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN last_hash TEXT")
            # Signed run manifest (written once, when the run ends).
            if "manifest_json" not in cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN manifest_json TEXT")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def one_moment(self) -> Iterator[Database]:
        """This database as it is right now, only for reading. What the live loop saves or deletes meanwhile stays out of it.

        The audit check reads every picture of a run, which takes seconds after some hours. Behind the one lock, the
        live picture stood still for that long. One lock per picture is no way out: a picture that the clean-up
        deleted between two looks was then reported as tampering. So this opens a second connection."""
        reader = self._second_connection() if self._wal else None
        if reader is None:
            with self._lock:
                yield self
            return
        moment = copy.copy(self)
        moment._conn, moment._lock, moment._wal = reader, threading.RLock(), False
        try:
            yield moment
        finally:
            reader.close()

    def _second_connection(self) -> sqlite3.Connection | None:
        """A connection that keeps seeing the database as it is now. None if the file cannot be opened again, because
        somebody moved it away while the app runs: the first connection still has it."""
        conn = None
        try:
            # "rw": never makes a new, empty file
            conn = sqlite3.connect(f"{Path(self.path).absolute().as_uri()}?mode=rw", uri=True, check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=ON")
            conn.execute("BEGIN")
            conn.execute("SELECT 1 FROM runs LIMIT 1").fetchone()  # the moment is the first look, not the BEGIN
            return conn
        except (sqlite3.Error, ValueError) as e:
            log.warning("could not open %s a second time (%s): the live picture may stand still during this check", self.path, e)
            if conn is not None:
                conn.close()
            return None

    # -- audit key / anchor log ---------------------------------------------
    def audit_key(self) -> AuditKey:
        """The audit key for *writing*.

        Created on first use, but never silently replaced: if the key file is missing while
        this database holds keyed runs or the anchor log holds records, ``AuditKeyError`` is
        raised (``KEY_RECOVERY_HELP``) unless ``CTD_AUDIT_ALLOW_NEW_KEY=1``.
        """
        with self._lock:
            if self._key is None:
                path = self.key_path
                if path is not None and not path.exists() and os.environ.get("CTD_AUDIT_ALLOW_NEW_KEY") != "1":
                    reasons = []
                    if self.has_keyed_runs():
                        reasons.append("the database holds keyed runs")
                    if self.anchor_log.exists() and self.anchor_log.lines():
                        reasons.append("the anchor log holds signed records")
                    if self.anchor_head() > 0:
                        reasons.append("this database has written anchor records")
                    if reasons:
                        raise AuditKeyError(
                            f"Audit key file {path} is missing but {' and '.join(reasons)}: refusing to create a "
                            f"new key (that would make every existing run unverifiable). {KEY_RECOVERY_HELP}"
                        )
                self._key = load_or_create_key(path)
            return self._key

    def verification_key(self) -> AuditKey | None:
        """The audit key for *verifying*: never created; ``None`` when the key file is missing."""
        if self.key_path is None:
            return self._key  # in-memory database: the ephemeral key, if one was ever made
        return read_key(self.key_path)

    def _anchor(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """Sign, chain and append an anchor record; remember the new head seq in ``audit_meta``."""
        try:
            signed = self.anchor_log.append_signed(self.audit_key(), record)
        except Exception:
            log.exception("could not append %s to the audit anchor log", record.get("kind"))
            return None
        try:
            with self._lock:
                self._conn.execute(
                    "INSERT INTO audit_meta (k, v) VALUES ('anchor_head', ?) ON CONFLICT(k) DO UPDATE SET v="
                    "CASE WHEN CAST(v AS INTEGER) < CAST(excluded.v AS INTEGER) THEN excluded.v ELSE v END",
                    (str(signed["seq"]),),
                )
                self._conn.commit()
        except Exception:
            log.exception("could not record the anchor head")
        return signed

    def anchor_head(self) -> int:
        """The newest anchor-log seq this database appended (0 if none)."""
        with self._lock:
            row = self._conn.execute("SELECT v FROM audit_meta WHERE k='anchor_head'").fetchone()
        try:
            return int(row["v"]) if row else 0
        except (TypeError, ValueError):
            return 0

    def has_keyed_runs(self) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM runs r JOIN events e ON e.run_id = r.run_id AND e.seq = 1"
                " WHERE e.json LIKE '%\"key_id\":\"%' LIMIT 1"
            ).fetchone()
        return row is not None

    def keyed_era_start(self) -> float | None:
        """``started_at`` of the earliest run whose chain is keyed (None: no keyed runs)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT MIN(r.started_at) AS t FROM runs r JOIN events e ON e.run_id = r.run_id AND e.seq = 1"
                " WHERE e.json LIKE '%\"key_id\":\"%'"
            ).fetchone()
        return float(row["t"]) if row and row["t"] is not None else None

    def run_chain_kinds(self) -> dict[str, tuple[str | None, bool]]:
        """run_id -> (key_id of its first event, first event hashed) for every stored chain."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT e.run_id AS run_id, e.json AS json FROM runs r JOIN events e ON e.run_id = r.run_id AND e.seq = 1"
            ).fetchall()
        out: dict[str, tuple[str | None, bool]] = {}
        for r in rows:
            ev = _loads_or_none(r["json"])
            if isinstance(ev, dict):
                kid = ev.get("key_id")
                out[r["run_id"]] = (kid if isinstance(kid, str) else None, bool(ev.get("hash")))
            else:
                out[r["run_id"]] = (None, False)
        return out

    def anchor_required(self) -> bool:
        """The anchor log must exist: a key file exists, keyed runs exist, or anchors were written."""
        if self.anchor_log.path is None:
            return False
        key_exists = self.key_path is not None and self.key_path.exists()
        return key_exists or self.anchor_head() > 0 or self.has_keyed_runs()

    def _note_event(self, run_id: str, seq: int, digest: str, key_id: str | None) -> None:
        """Track the run tail; anchor a signed checkpoint every N keyed events or T seconds."""
        prev = self._tails.get(run_id)
        if prev is None or seq > prev[0]:
            self._tails[run_id] = (seq, digest)
        if not key_id or not digest:
            return
        now = time.monotonic()
        count, since = self._cp_state.get(run_id, (0, now))
        count += 1
        if count >= CHECKPOINT_EVERY_EVENTS or now - since >= CHECKPOINT_INTERVAL_S:
            if self._anchor(checkpoint_record(run_id, last_seq=seq, last_hash=digest)) is not None:
                count, since = 0, now
        self._cp_state[run_id] = (count, since)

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
                    config_json_text(config),
                    summary.model_dump_json(),
                ),
            )
            self._conn.commit()
        hash_chain = bool(((config or {}).get("audit") or {}).get("hash_chain", True))
        self._anchor(run_started_record(summary.run_id, summary.started_at, config_sha256(config), hash_chain))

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
        if summary.ended_at is not None:
            self._write_manifest(summary)

    def _manifest_anchored(self, run_id: str) -> bool:
        """A MAC-valid manifest for this run is already in the anchor log (never trusts the DB)."""
        from app.audit.anchors import build_index

        try:
            idx = build_index(self.anchor_log.lines(), self.audit_key())
        except Exception:
            log.exception("could not read the anchor log")
            return False
        return idx.run(run_id).manifest is not None

    def _write_manifest(self, summary: RunSummary) -> None:
        """Sign and anchor the run manifest once, when the run has ended.

        "Once" is decided by this process and the anchor log, never by ``runs.manifest_json``
        (a database-only attacker could pre-fill that column to suppress the manifest).
        """
        with self._lock:
            if summary.run_id in self._manifested or self._manifest_anchored(summary.run_id):
                self._manifested.add(summary.run_id)
                return
            row = self._conn.execute(
                "SELECT config_json, last_seq, last_hash FROM runs WHERE run_id=?",
                (summary.run_id,),
            ).fetchone()
            if row is None:
                return
            stored = self.count_events(summary.run_id)
            tail = self._tails.get(summary.run_id)
            last_seq, last_hash = (tail if tail is not None else (row["last_seq"], row["last_hash"]))
            if last_seq is None:
                tail = self._conn.execute(
                    "SELECT seq, json FROM events WHERE run_id=? ORDER BY seq DESC LIMIT 1", (summary.run_id,)
                ).fetchone()
                if tail is not None:
                    last_seq, last_hash = tail["seq"], json.loads(tail["json"]).get("hash")
            record = manifest_record(
                summary.model_dump(mode="json"),
                last_seq=last_seq,
                last_hash=last_hash,
                event_count=summary.events,
                stored_event_count=stored,
                config_sha=hashlib.sha256(str(row["config_json"]).encode("utf-8")).hexdigest(),
                snapshots=self.snapshot_digests(summary.run_id),
                unsafe_config_flags=unsafe_flags(_loads_or_none(row["config_json"])),
            )
            signed = self._anchor(record)
            if signed is not None:
                self._manifested.add(summary.run_id)
                self._conn.execute(
                    "UPDATE runs SET manifest_json=? WHERE run_id=?", (json.dumps(signed), summary.run_id)
                )
                self._conn.commit()

    def get_manifest(self, run_id: str) -> str | None:
        """The stored manifest JSON text (parse it strictly: ``app.audit.events.loads_strict``)."""
        with self._lock:
            row = self._conn.execute("SELECT manifest_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return row["manifest_json"] if row else None

    def get_config_json_text(self, run_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT config_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return row["config_json"] if row else None

    def get_summary_json_text(self, run_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT summary_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return row["summary_json"] if row else None

    def list_run_ids(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT run_id FROM runs ORDER BY started_at, run_id").fetchall()
        return [r["run_id"] for r in rows]

    def run_start_times(self) -> dict[str, float]:
        with self._lock:
            rows = self._conn.execute("SELECT run_id, started_at FROM runs").fetchall()
        return {r["run_id"]: float(r["started_at"]) for r in rows}

    def update_run_tail(self, run_id: str, last_seq: int, last_hash: str) -> None:
        """Record the newest appended event (never moves backwards)."""
        with self._lock:
            prev = self._tails.get(run_id)
            if prev is None or last_seq > prev[0]:
                self._tails[run_id] = (last_seq, last_hash)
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

    def delete_run(self, run_id: str, reason: str = "deleted") -> None:
        """Delete a run; a signed tombstone is appended to the anchor log first."""
        with self._lock:
            row = self._conn.execute(
                "SELECT last_seq, last_hash, summary_json FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if row is not None:
                try:
                    holds = json.loads(row["summary_json"]).get("holds")
                except (TypeError, ValueError):
                    holds = None
                self._anchor(tombstone_record(
                    run_id, reason=reason, last_seq=row["last_seq"], last_hash=row["last_hash"],
                    event_count=self.count_events(run_id), holds=holds,
                ))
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
                self.delete_run(rid, reason="retention")
        return doomed

    # -- rides (counts only, nothing about a person, so they stay when an old run is deleted) -------------
    def insert_ride(
        self, run_id: str, number: int, started_at: float, ride_name: str, source: str, people: int, unsure: int, seats: int
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO rides (run_id, ride_number, started_at, ride_name, source, people, seats_unsure, seats)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (run_id, number, started_at, ride_name, source, people, unsure, seats),
            )
            self._conn.commit()

    def set_ride_seconds(self, run_id: str, number: int, seconds: float) -> None:
        with self._lock:
            self._conn.execute("UPDATE rides SET seconds=? WHERE run_id=? AND ride_number=?", (seconds, run_id, number))
            self._conn.commit()

    def list_rides(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM rides ORDER BY started_at, run_id, ride_number").fetchall()
        return [dict(r) for r in rows]

    # -- events -------------------------------------------------------------
    def append_event(self, event: AuditEvent) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO events (run_id, seq, timestamp, event_type, json) VALUES (?,?,?,?,?)",
                (event.run_id, event.seq, event.timestamp, event.event_type.value, event.model_dump_json()),
            )
            # Tail anchor on every stored event, in the same transaction (never moves backwards).
            self._conn.execute(
                "UPDATE runs SET last_seq=?, last_hash=? WHERE run_id=? AND (last_seq IS NULL OR last_seq<?)",
                (event.seq, event.hash, event.run_id, event.seq),
            )
            self._conn.commit()
            self._note_event(event.run_id, event.seq, event.hash, event.key_id)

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

    def get_event_rows(self, run_id: str) -> list[dict[str, Any]]:
        """Raw stored rows (column values + unparsed JSON text) for verification."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, timestamp, event_type, json FROM events WHERE run_id=? ORDER BY seq", (run_id,)
            ).fetchall()
        return [dict(r) for r in rows]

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
        digest = (
            hashlib.sha256(snapshot_json.encode("utf-8")).hexdigest(),
            hashlib.sha256(jpeg).hexdigest() if jpeg is not None else None,
        )
        with self._lock:
            self._snap_hashes[snapshot_id] = digest
            self._snap_hashes.move_to_end(snapshot_id)
            while len(self._snap_hashes) > SNAPSHOT_HASH_CACHE:
                self._snap_hashes.popitem(last=False)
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

    def snapshot_hashes(self, snapshot_id: str) -> tuple[str, str | None] | None:
        """(sha256 of the snapshot JSON, sha256 of the JPEG or None) for a stored snapshot."""
        with self._lock:
            cached = self._snap_hashes.get(snapshot_id)
            if cached is not None:
                return cached
            row = self._conn.execute(
                "SELECT json, jpeg FROM snapshots WHERE snapshot_id=?", (snapshot_id,)
            ).fetchone()
        if row is None:
            return None
        return (
            hashlib.sha256(str(row["json"]).encode("utf-8")).hexdigest(),
            hashlib.sha256(bytes(row["jpeg"])).hexdigest() if row["jpeg"] is not None else None,
        )

    def snapshot_ids(self, run_id: str) -> list[str]:
        """Ids of the stored snapshots of a run, oldest first. Does not read the pictures."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT snapshot_id FROM snapshots WHERE run_id=? ORDER BY created_at, snapshot_id", (run_id,)
            ).fetchall()
        return [r["snapshot_id"] for r in rows]

    def snapshot_digests(self, run_id: str, snapshot_ids: list[str] | None = None) -> list[dict[str, Any]]:
        """Recomputed content hashes of the stored snapshots of a run: of all, or only of ``snapshot_ids``.

        Hashed one by one while reading: the pictures of a whole day do not fit in memory."""
        sql = "SELECT snapshot_id, json, jpeg FROM snapshots WHERE run_id=?"
        with self._lock:
            if snapshot_ids is None:
                return [_digest(r) for r in self._conn.execute(f"{sql} ORDER BY snapshot_id", (run_id,))]
            found = (self._conn.execute(f"{sql} AND snapshot_id=?", (run_id, i)).fetchone() for i in snapshot_ids)
            return [_digest(r) for r in found if r is not None]

    def delete_snapshots(self, run_id: str, snapshot_ids: list[str]) -> int:
        """Delete snapshot rows (callers must first record the removal in the audit chain)."""
        if not snapshot_ids:
            return 0
        with self._lock:
            n = 0
            for sid in snapshot_ids:
                n += self._conn.execute(
                    "DELETE FROM snapshots WHERE run_id=? AND snapshot_id=?", (run_id, sid)
                ).rowcount
                self._snap_hashes.pop(sid, None)
            self._conn.commit()
        return n

    def snapshot_count(self, run_id: str) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM snapshots WHERE run_id=?", (run_id,)).fetchone()
        return int(row["n"])

    def get_snapshot_citations(self, run_id: str, after_seq: int = 0) -> list[dict[str, Any]]:
        """Events (seq > after_seq) that cite a snapshot: seq, event_type, snapshot_id, data."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, json FROM events WHERE run_id=? AND seq>? AND json LIKE '%\"snapshot_id\":\"%'"
                " ORDER BY seq",
                (run_id, after_seq),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                ev = json.loads(r["json"])
            except ValueError:
                continue
            if ev.get("snapshot_id"):
                out.append({"seq": r["seq"], "event_type": ev.get("event_type"),
                            "snapshot_id": ev["snapshot_id"], "data": ev.get("data") or {}})
        return out

    def max_event_seq(self, run_id: str) -> int:
        with self._lock:
            row = self._conn.execute("SELECT MAX(seq) AS m FROM events WHERE run_id=?", (run_id,)).fetchone()
        return int(row["m"] or 0)
