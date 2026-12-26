"""Audit tamper detection, round 2 (ported from the round-2 white-box review; expectations flipped).

The review's ``test_ND_*`` cases asserted holes (attack NOT detected). Here each one asserts the
fix: the attack is reported as ``failed`` (or, where nothing can be proven, as a non-ok status such
as ``unverified_tail`` / exit code 2), never as ``ok``. ``test_HELD_*`` cases are kept as-is.
Attacker model unless stated: write access to the SQLite database and/or the anchor log file,
no read access to the audit key.
"""

from __future__ import annotations

import copy
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from app.audit import export as export_mod
from app.audit.events import GENESIS_HASH, AuditLog, compute_hash, compute_keyed_hash
from app.audit.export import build_export, chain_report, integrity_report, verify_run
from app.audit.keys import AuditKey, AuditKeyError, load_or_create_key, read_key
from app.audit.report import render_html_report
from app.audit.retention import thin_snapshots
from app.audit.verify import main as verify_main
from app.config import load_ride_config
from app.domain.models import (
    AuditEventType,
    EvidenceSource,
    OperatorAction,
    OperatorActionType,
    RunMode,
    RunSummary,
)
from app.runtime.clock import ManualClock
from app.runtime.factories import DefaultRunFactory
from app.runtime.run_manager import RunManager, RunRequest
from app.storage import db as db_mod
from app.storage.db import Database

DB_NAME = "base.sqlite3"
BACKEND = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("CTD_AUDIT_KEY_PATH", "CTD_AUDIT_ANCHOR_PATH", "CTD_AUDIT_KEY_ID", "CTD_AUDIT_RETIRED_KEYS",
              "CTD_AUDIT_ALLOW_NEW_KEY"):
        monkeypatch.delenv(k, raising=False)


# ----------------------------------------------------------------------------- helpers
def manager(db: Database) -> RunManager:
    return RunManager(load_ride_config(), db, factory=DefaultRunFactory(),
                      clock_factory=lambda s: ManualClock(start=1000.0, speed=s), loop_enabled=False)


def make_run(d: Path, scenario: str = "lap_bar_open", seconds: float = 15.0, end: bool = True) -> str:
    db = Database(str(d / DB_NAME))
    mgr = manager(db)
    mgr.start_run(RunRequest(scenario_id=scenario, seed=7))
    run_id = mgr.run.run_id
    for _ in range(int(seconds / 0.1)):
        mgr.run.clock.advance(0.1)
        mgr.tick()
    mgr.operator_action(OperatorAction(action_type=OperatorActionType.ACKNOWLEDGE, operator_id="op1",
                                       reason="visual check ok", timestamp=0))
    mgr.run.clock.advance(0.1)
    mgr.tick()
    if end:
        mgr.stop_run("test done")
    db.close()  # end=False simulates a crash: no RUN_ENDED, no manifest
    return run_id


def clone(base_dir: Path, tmp_path: Path, name: str) -> Path:
    dst = tmp_path / name
    dst.mkdir()
    shutil.copy(base_dir / DB_NAME, dst / DB_NAME)
    shutil.copytree(base_dir / "keys", dst / "keys")
    return dst / DB_NAME


_OPENED: list[sqlite3.Connection] = []


def raw(path: Path) -> sqlite3.Connection:
    c = sqlite3.connect(str(path))
    c.row_factory = sqlite3.Row
    _OPENED.append(c)  # closed after the test by _close_raw_connections
    return c


@pytest.fixture(autouse=True)
def _close_raw_connections():
    """Close what raw() opened. A connection nobody closes stays open until Python's garbage collector runs,
    at a random later moment, and only then SQLite rewrites the database file and removes its helper files."""
    yield
    while _OPENED:
        _OPENED.pop().close()


def events(c, run_id):
    return [json.loads(r["json"]) for r in c.execute("SELECT json FROM events WHERE run_id=? ORDER BY seq",
                                                      (run_id,))]


def put_event(c, ev, run_id=None):
    c.execute("INSERT OR REPLACE INTO events (run_id, seq, timestamp, event_type, json) VALUES (?,?,?,?,?)",
              (run_id or ev["run_id"], ev["seq"], ev["timestamp"], ev["event_type"], json.dumps(ev)))


def set_summary(c, run_id, **upd):
    s = json.loads(c.execute("SELECT summary_json FROM runs WHERE run_id=?", (run_id,)).fetchone()[0])
    s.update(upd)
    c.execute("UPDATE runs SET summary_json=? WHERE run_id=?", (json.dumps(s), run_id))
    if "ended_at" in upd:
        c.execute("UPDATE runs SET ended_at=? WHERE run_id=?", (upd["ended_at"], run_id))


def rewrite(c, run_id, evs):
    c.execute("DELETE FROM events WHERE run_id=?", (run_id,))
    for e in evs:
        put_event(c, e)
    c.execute("UPDATE runs SET last_seq=?, last_hash=? WHERE run_id=?", (evs[-1]["seq"], evs[-1]["hash"], run_id))
    set_summary(c, run_id, events=len(evs))
    c.commit()


def counts(evs):
    holds = sum(1 for e in evs if e["event_type"] == "STATE_TRANSITION" and e["data"].get("to") == "HOLD")
    return holds, sum(1 for e in evs if e["event_type"] == "DISPATCH")


def to_legacy(evs):
    """Strip key_id and recompute the old unkeyed sha256 chain (no key needed)."""
    prev = "0" * 64
    for ev in evs:
        ev["key_id"] = None
        ev["prev_hash"] = prev
        ev["hash"] = compute_hash(prev, ev)
        prev = ev["hash"]


def anchor_path(p: Path) -> Path:
    return p.parent / "keys" / "audit-anchors.jsonl"


def anchor_lines(p: Path) -> list[dict]:
    return [json.loads(x) for x in anchor_path(p).read_text().splitlines() if x.strip()]


def write_anchor(p: Path, entries: list[dict]) -> None:
    anchor_path(p).write_text("".join(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n" for e in entries))


def append_anchor(p: Path, entry: dict) -> None:
    with open(anchor_path(p), "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")


def next_link(p: Path) -> dict:
    """seq/prev_mac a forger copies from the last line (no key needed), so the line chain holds."""
    last = anchor_lines(p)[-1]
    return {"v": 2, "seq": last["seq"] + 1, "prev_mac": last["mac"]}


def verify(path: Path, run_id: str, **kw):
    db = Database(str(path))
    try:
        return verify_run(db, run_id, **kw)
    finally:
        db.close()


def integrity(path: Path, deep: bool = False, **kw):
    db = Database(str(path))
    try:
        return integrity_report(db, deep=deep, **kw)
    finally:
        db.close()


def export(path: Path, run_id: str) -> dict:
    db = Database(str(path))
    try:
        return json.loads(json.dumps(build_export(db, run_id)))
    finally:
        db.close()


def failed(rep) -> bool:
    return rep is not None and rep["ok"] is False and rep["status"] == "failed"


def key_of(p: Path) -> AuditKey:
    k = read_key(p.parent / "keys" / "audit.key")
    assert k is not None
    return k


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("r2_base")
    rid = make_run(d)
    rep = verify(d / DB_NAME, rid)
    assert rep["status"] == "ok" and rep["ok"] is True, rep
    return d, rid


@pytest.fixture(scope="module")
def crashed(tmp_path_factory):
    d = tmp_path_factory.mktemp("r2_crash")
    rid = make_run(d, seconds=8.0, end=False)
    return d, rid


# ============================================================================ HMAC construction
def test_HELD_hmac_message_unambiguous(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "amb")
    key = key_of(p)
    e = dict(events(raw(p), rid)[1])
    e2 = dict(e, prev_hash=e["prev_hash"][:-1])
    assert compute_keyed_hash(key, e["prev_hash"], e) == e["hash"]
    assert compute_keyed_hash(key, e2["prev_hash"], e2) != e["hash"]


def test_HELD_key_id_is_truncated_hash_only(base):
    key = key_of(base[0] / DB_NAME)
    assert len(key.key_id) == 16 and key.key_id not in key.secret.hex()


def test_HELD_anchor_mac_cannot_be_reused_as_event_hash(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "xproto")
    c = raw(p)
    evs = events(c, rid)
    m = json.loads(c.execute("SELECT manifest_json FROM runs WHERE run_id=?", (rid,)).fetchone()[0])
    evs[-1]["hash"] = m["mac"]
    rewrite(c, rid, evs)
    assert failed(verify(p, rid))


def test_genesis_is_bound_to_run_id(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "gen")
    first = events(raw(p), rid)[0]
    assert first["prev_hash"] == key_of(p).genesis(rid) != GENESIS_HASH


# ============================================================================ legacy / downgrade
def test_D_single_legacy_event_spliced_into_keyed_run(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "mix")
    c = raw(p)
    evs = events(c, rid)
    tail = [dict(e) for e in evs]
    to_legacy(tail)
    evs[-1] = tail[-1]
    rewrite(c, rid, evs)
    rep = verify(p, rid)
    assert failed(rep) and any("Mixed" in x for x in rep["problems"])


def test_D_downgrade_to_legacy_with_anchor_intact(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "down1")
    c = raw(p)
    evs = events(c, rid)
    evs[5]["summary"] = "forged"
    to_legacy(evs)
    rewrite(c, rid, evs)
    assert failed(verify(p, rid))


def test_downgrade_to_legacy_after_removing_runs_anchor_lines(base, tmp_path):
    """Was ND: ok=True legacy_unkeyed with HOLDs erased. Now the anchor log is detectably
    truncated (database records the anchor head) and legacy is never ok=True."""
    d, rid = base
    p = clone(d, tmp_path, "down2")
    c = raw(p)
    evs = events(c, rid)
    for e in evs:
        if e["event_type"] == "STATE_TRANSITION" and e["data"].get("to") == "HOLD":
            e["data"]["to"] = "READY"
            e["summary"] = "Station -> READY"
        if e["event_type"] == "RUN_ENDED":
            e["data"]["holds"] = 0
    to_legacy(evs)
    rewrite(c, rid, evs)
    c.execute("UPDATE runs SET manifest_json=NULL WHERE run_id=?", (rid,))
    set_summary(c, rid, holds=0)
    c.commit()
    write_anchor(p, [e for e in anchor_lines(p) if e.get("run_id") != rid])
    rep = verify(p, rid)
    assert failed(rep), rep
    assert any("truncated" in x for x in rep["problems"])
    assert integrity(p)["ok"] is False


def test_downgrade_to_legacy_after_deleting_anchor_file(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "down3")
    c = raw(p)
    evs = events(c, rid)
    to_legacy(evs)
    rewrite(c, rid, evs)
    c.execute("UPDATE runs SET manifest_json=NULL WHERE run_id=?", (rid,))
    c.commit()
    anchor_path(p).unlink()
    rep = verify(p, rid)
    assert failed(rep) and any("anchor log is missing" in x for x in rep["problems"]), rep


def test_legacy_unkeyed_is_never_ok_true(tmp_path):
    log = AuditLog("legacy", "cfg")
    for t in (1.0, 2.0):
        log.append(AuditEventType.SYSTEM_HEALTH, "x", timestamp=t, source=EvidenceSource.SYSTEM_HEALTH,
                   source_version="v")
    rep = chain_report([e.model_dump(mode="json") for e in log.events])
    assert rep["status"] == "legacy_unkeyed" and rep["ok"] is None


def test_legacy_run_after_keyed_era_fails(base, tmp_path):
    """A run with an unkeyed chain, inserted directly into a database that already holds keyed
    runs and started after them, is a downgrade even with no anchor record to contradict it."""
    d, rid = base
    p = clone(d, tmp_path, "legacy_late")
    db = Database(str(p))
    try:
        started = db.get_run(rid).started_at + 100.0
        summ = RunSummary(run_id="late", mode=RunMode.SIMULATOR, scenario_id="all_clear", started_at=started,
                          config_hash="c", source_version="v")
        with db._lock:  # direct insert: no run-start anchor (what a DB-only attacker can do)
            db._conn.execute(
                "INSERT INTO runs (run_id, mode, scenario_id, video_source, started_at, ended_at, config_hash,"
                " source_version, config_json, summary_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("late", "SIMULATOR", "all_clear", None, started, None, "c", "v", "{}", summ.model_dump_json()))
            db._conn.commit()
        log = AuditLog("late", "c", listeners=[db.append_event])
        log.append(AuditEventType.RUN_STARTED, "x", timestamp=started, source=EvidenceSource.SYSTEM_HEALTH,
                   source_version="v")
        rep = verify_run(db, "late")
        integ = integrity_report(db)
    finally:
        db.close()
    assert failed(rep) and any("after keyed" in x for x in rep["problems"]), rep
    assert any(x["kind"] == "legacy_after_keyed_era" for x in integ["discrepancies"])


# ============================================================================ anchor log truncation
def test_D_remove_manifest_anchor_line_only(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "rm_man")
    write_anchor(p, [e for e in anchor_lines(p) if not (e.get("run_id") == rid and e["kind"] == "manifest")])
    assert failed(verify(p, rid))


def test_truncate_ended_run_after_removing_manifest_line(base, tmp_path):
    """Was ND (status ok). Now: anchor tail truncation detected; never ok."""
    d, rid = base
    p = clone(d, tmp_path, "rm_man2")
    c = raw(p)
    evs = events(c, rid)
    cut = next(i for i, e in enumerate(evs) if e["event_type"] == "OPERATOR_ACTION")
    rewrite(c, rid, evs[:cut])
    c.execute("UPDATE runs SET manifest_json=NULL WHERE run_id=?", (rid,))
    set_summary(c, rid, ended_at=None)
    c.commit()
    write_anchor(p, [e for e in anchor_lines(p) if not (e.get("run_id") == rid and e["kind"] == "manifest")])
    rep = verify(p, rid)
    assert failed(rep), rep


def test_truncate_without_any_anchor_change_is_not_ok(base, tmp_path):
    """Anchor log untouched, DB rewritten to look like a crashed run: the valid manifest in the
    anchor log still pins the end of the chain."""
    d, rid = base
    p = clone(d, tmp_path, "rm_db_only")
    c = raw(p)
    evs = events(c, rid)[:-5]
    rewrite(c, rid, evs)
    c.execute("UPDATE runs SET manifest_json=NULL WHERE run_id=?", (rid,))
    set_summary(c, rid, ended_at=None)
    c.commit()
    assert failed(verify(p, rid))


def test_anchor_tail_truncation_detected(base, tmp_path):
    """Was HELD-partly: removing the last anchor line was not itself reported."""
    d, rid = base
    p = clone(d, tmp_path, "trunc_anchor")
    write_anchor(p, anchor_lines(p)[:-1])
    integ = integrity(p)
    assert integ["ok"] is False and any("truncated" in x for x in integ["anchor_problems"]), integ


def test_anchor_middle_line_removed_detected(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "mid_anchor")
    lines = anchor_lines(p)
    assert len(lines) >= 3
    write_anchor(p, lines[:1] + lines[2:])
    integ = integrity(p)
    assert any("seq" in x for x in integ["anchor_problems"]), integ
    assert failed(verify(p, rid))


def test_anchor_lines_are_chained(base):
    lines = anchor_lines(base[0] / DB_NAME)
    assert [x["seq"] for x in lines] == list(range(1, len(lines) + 1))
    assert all(b["prev_mac"] == a["mac"] for a, b in zip(lines, lines[1:], strict=False))


def test_missing_anchor_file_per_run_verify(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "no_anchor")
    anchor_path(p).unlink()
    assert failed(verify(p, rid))


def test_missing_anchor_file_and_db_manifest_cleared(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "no_anchor2")
    c = raw(p)
    rewrite(c, rid, events(c, rid)[:-3])
    c.execute("UPDATE runs SET manifest_json=NULL WHERE run_id=?", (rid,))
    set_summary(c, rid, ended_at=None)
    c.commit()
    anchor_path(p).unlink()
    assert failed(verify(p, rid))
    integ = integrity(p)
    assert integ["anchor_log_present"] is False and integ["ok"] is False


def test_missing_anchor_file_and_empty_db_integrity_fails(tmp_path):
    d = tmp_path / "e"
    d.mkdir()
    rid = make_run(d, seconds=1.0)
    p = d / DB_NAME
    c = raw(p)
    for t in ("events", "snapshots", "runs"):
        c.execute(f"DELETE FROM {t} WHERE run_id=?", (rid,))
    c.commit()
    anchor_path(p).unlink()
    integ = integrity(p)
    assert integ["ok"] is False and integ["anchor_log_present"] is False


# ============================================================================ manifest pre-emption
def test_db_only_preempt_manifest_then_truncate(tmp_path):
    """Was ND: pre-filling runs.manifest_json suppressed the anchored manifest."""
    db = Database(str(tmp_path / DB_NAME))
    mgr = manager(db)
    mgr.start_run(RunRequest(scenario_id="lap_bar_open", seed=7))
    rid = mgr.run.run_id
    for _ in range(80):
        mgr.run.clock.advance(0.1)
        mgr.tick()
    c = raw(tmp_path / DB_NAME)
    c.execute("UPDATE runs SET manifest_json='x' WHERE run_id=?", (rid,))  # attacker, during the run
    c.commit()
    mgr.stop_run("done")
    db.close()
    assert any(e.get("run_id") == rid and e["kind"] == "manifest" for e in anchor_lines(tmp_path / DB_NAME))
    evs = events(c, rid)[:-4]
    rewrite(c, rid, evs)
    c.execute("UPDATE runs SET manifest_json=NULL WHERE run_id=?", (rid,))
    holds, disp = counts(evs)
    set_summary(c, rid, ended_at=None, holds=holds, dispatches=disp)
    c.commit()
    assert failed(verify(tmp_path / DB_NAME, rid))


def test_manifest_written_once(tmp_path):
    rid = make_run(tmp_path, seconds=1.0)
    db = Database(str(tmp_path / DB_NAME))
    try:
        db.update_run(db.get_run(rid))  # a later update of the ended run must not add a second manifest
    finally:
        db.close()
    assert sum(1 for e in anchor_lines(tmp_path / DB_NAME) if e.get("run_id") == rid and e["kind"] == "manifest") == 1
    assert verify(tmp_path / DB_NAME, rid)["status"] == "ok"


# ============================================================================ crashed runs / checkpoints
def test_crashed_run_is_never_status_ok(crashed, tmp_path):
    d, rid = crashed
    rep = verify(clone(d, tmp_path, "crash_clean"), rid)
    assert rep["status"] == "unverified_tail" and rep["ok"] is None, rep


def test_crashed_run_truncation_not_ok(crashed, tmp_path):
    """Was ND (status ok)."""
    d, rid = crashed
    p = clone(d, tmp_path, "crash_trunc")
    c = raw(p)
    rewrite(c, rid, events(c, rid)[:5])
    rep = verify(p, rid)
    assert rep["ok"] is not True and rep["status"] != "ok", rep


def test_crashed_run_truncation_below_checkpoint_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(db_mod, "CHECKPOINT_EVERY_EVENTS", 10)
    rid = make_run(tmp_path, seconds=8.0, end=False)
    p = tmp_path / DB_NAME
    cps = [e for e in anchor_lines(p) if e.get("run_id") == rid and e["kind"] == "checkpoint"]
    assert cps, "expected signed checkpoints"
    c = raw(p)
    evs = events(c, rid)
    rep = verify(p, rid)
    assert rep["status"] == "unverified_tail" and rep["checkpoint_seq"] == cps[-1]["last_seq"], rep
    rewrite(c, rid, evs[: cps[-1]["last_seq"] - 2])
    rep = verify(p, rid)
    assert failed(rep) and any("checkpoint" in x for x in rep["problems"]), rep


def test_checkpoint_time_based(tmp_path, monkeypatch):
    monkeypatch.setattr(db_mod, "CHECKPOINT_INTERVAL_S", 0.0)
    rid = make_run(tmp_path, seconds=0.5, end=False)
    assert any(e.get("run_id") == rid and e["kind"] == "checkpoint" for e in anchor_lines(tmp_path / DB_NAME))


def test_crashed_run_events_replaced_by_other_runs_chain(tmp_path):
    """Was ND: a crashed run's log replaced by another run's genuine keyed chain verified ok."""
    d = tmp_path / "same"
    d.mkdir()
    rid_a = make_run(d, seconds=6.0)
    rid_b = make_run(d, seconds=3.0, end=False)
    p = d / DB_NAME
    c = raw(p)
    src = events(c, rid_a)[:-1]
    c.execute("DELETE FROM events WHERE run_id=?", (rid_b,))
    for e in src:
        put_event(c, e, run_id=rid_b)
    c.execute("UPDATE runs SET last_seq=?, last_hash=? WHERE run_id=?", (src[-1]["seq"], src[-1]["hash"], rid_b))
    holds, disp = counts(src)
    set_summary(c, rid_b, holds=holds, dispatches=disp)
    c.execute("DELETE FROM snapshots WHERE run_id=?", (rid_b,))
    c.execute("UPDATE snapshots SET run_id=? WHERE run_id=?", (rid_b, rid_a))
    c.commit()
    rep = verify(p, rid_b)
    assert failed(rep) and any("belongs to run" in x for x in rep["problems"]), rep


def test_run_id_rewritten_in_swapped_events_still_fails(tmp_path):
    """Rewriting run_id inside the swapped events breaks the MAC (run_id is hashed) and the genesis."""
    d = tmp_path / "same2"
    d.mkdir()
    rid_a = make_run(d, seconds=3.0)
    rid_b = make_run(d, seconds=3.0, end=False)
    p = d / DB_NAME
    c = raw(p)
    src = events(c, rid_a)[:-1]
    for e in src:
        e["run_id"] = rid_b
    rewrite(c, rid_b, src)
    assert failed(verify(p, rid_b))


# ============================================================================ forged anchor entries
def _forge(entry: dict) -> dict:
    return dict(entry, key_id="f" * 16, mac="0" * 64)


def test_forged_tombstone_unknown_key_id_rejected(base, tmp_path):
    """Was ND: integrity ok=True and /verify 'deleted ... signed tombstone'."""
    d, rid = base
    p = clone(d, tmp_path, "tomb")
    c = raw(p)
    for t in ("events", "snapshots", "runs"):
        c.execute(f"DELETE FROM {t} WHERE run_id=?", (rid,))
    c.commit()
    append_anchor(p, _forge({**next_link(p), "kind": "tombstone", "run_id": rid, "reason": "retention",
                             "last_seq": None, "last_hash": None, "event_count": 0, "holds": 0,
                             "written_at": 0}))
    integ = integrity(p)
    assert integ["ok"] is False and integ["anchor_problems"], integ
    assert any(x["kind"] == "missing_from_db" for x in integ["discrepancies"])
    rep = verify(p, rid)
    assert failed(rep) and rep["status"] != "deleted", rep


def test_forged_tombstone_with_real_key_id_bad_mac(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "tomb2")
    c = raw(p)
    for t in ("events", "snapshots", "runs"):
        c.execute(f"DELETE FROM {t} WHERE run_id=?", (rid,))
    c.commit()
    append_anchor(p, {**next_link(p), "kind": "tombstone", "run_id": rid, "reason": "retention",
                      "key_id": key_of(p).key_id, "mac": "0" * 64})
    integ = integrity(p)
    assert integ["ok"] is False and integ["anchor_problems"]
    assert failed(verify(p, rid))  # never falls back to a bad-MAC tombstone


def test_forged_manifest_unknown_key_id_fails(base, tmp_path):
    """Was ND: turned 'failed' into 'unverifiable', and deep integrity stayed ok."""
    d, rid = base
    p = clone(d, tmp_path, "fman")
    c = raw(p)
    evs = events(c, rid)[:-4]
    rewrite(c, rid, evs)
    real = next(e for e in anchor_lines(p) if e.get("run_id") == rid and e["kind"] == "manifest")
    holds, disp = counts(evs)
    set_summary(c, rid, ended_at=None, holds=holds, dispatches=disp)
    fake = _forge(dict(real, **next_link(p), last_seq=evs[-1]["seq"], last_hash=evs[-1]["hash"],
                       event_count=len(evs), summary=dict(real["summary"], ended_at=None, holds=holds,
                                                          dispatches=disp), ended_at=None))
    append_anchor(p, fake)
    c.execute("UPDATE runs SET manifest_json=? WHERE run_id=?", (json.dumps(fake), rid))
    c.commit()
    rep = verify(p, rid)
    assert failed(rep), rep
    integ = integrity(p, deep=True)
    assert integ["ok"] is False


def test_duplicate_valid_manifest_flagged(base, tmp_path):
    """Only a key holder can do this; the first valid manifest wins and the duplicate is flagged."""
    d, rid = base
    p = clone(d, tmp_path, "dupman")
    key = key_of(p)
    real = next(e for e in anchor_lines(p) if e.get("run_id") == rid and e["kind"] == "manifest")
    body = {k: v for k, v in real.items() if k not in ("mac", "key_id")}
    append_anchor(p, key.sign({**body, **next_link(p), "event_count": 1}))
    rep = verify(p, rid)
    assert failed(rep) and any("Duplicate signed manifest" in x for x in rep["problems"])
    assert any("Duplicate" in x for x in integrity(p)["anchor_problems"])


def test_HELD_tombstone_bound_to_run_id(tmp_path):
    d = tmp_path / "t3"
    d.mkdir()
    a = make_run(d, seconds=1.0)
    b = make_run(d, seconds=1.0)
    db = Database(str(d / DB_NAME))
    db.delete_run(a, "retention")
    db.close()
    p = d / DB_NAME
    tomb = next(e for e in anchor_lines(p) if e["kind"] == "tombstone")
    append_anchor(p, dict(tomb, run_id=b))
    c = raw(p)
    for t in ("events", "snapshots", "runs"):
        c.execute(f"DELETE FROM {t} WHERE run_id=?", (b,))
    c.commit()
    integ = integrity(p)
    assert integ["ok"] is False and integ["anchor_problems"]


def test_genuine_retention_tombstone_still_accepted(tmp_path):
    a = make_run(tmp_path, seconds=1.0)
    make_run(tmp_path, seconds=1.0)
    db = Database(str(tmp_path / DB_NAME))
    try:
        db.delete_run(a, "retention")
        rep = verify_run(db, a)
        integ = integrity_report(db)
    finally:
        db.close()
    assert rep["status"] == "deleted", rep
    assert integ["ok"] is True, integ


# ============================================================================ key deleted / replaced
def test_key_deleted_refuses_new_key(base, tmp_path, monkeypatch):
    """Was: a new key was silently created and old runs quietly became unverifiable."""
    d, rid = base
    p = clone(d, tmp_path, "keydel")
    old = key_of(p).key_id
    (p.parent / "keys" / "audit.key").unlink()
    db = Database(str(p))
    try:
        with pytest.raises(AuditKeyError) as ei:
            db.audit_key()
        assert "CTD_AUDIT_ALLOW_NEW_KEY" in ei.value.message
        mgr = manager(db)
        with pytest.raises(AuditKeyError):
            mgr.start_run(RunRequest(scenario_id="all_clear", seed=1))
    finally:
        db.close()
    monkeypatch.setenv("CTD_AUDIT_ALLOW_NEW_KEY", "1")  # documented, deliberate recovery
    db = Database(str(p))
    try:
        assert db.audit_key().key_id != old
    finally:
        db.close()
    rep = verify(p, rid)
    assert rep["status"] == "unverifiable" and rep["key_status"] == "mismatch" and rep["ok"] is None, rep
    integ = integrity(p, deep=True)
    assert integ["ok"] is False and integ["unverifiable_runs"] == 1
    monkeypatch.setenv("CTD_AUDIT_RETIRED_KEYS", old)
    integ = integrity(p)
    assert integ["unverifiable_runs"] == 0 and integ["retired_key_runs"] == 1
    assert verify(p, rid)["key_status"] == "retired"


def test_key_replaced_forged_tombstone_flagged(base, tmp_path):
    """Was ND: write access to the keys dir (replace audit.key with a known key) + DB write:
    a tombstone signed with the attacker's key made integrity ok=True."""
    d, rid = base
    p = clone(d, tmp_path, "keyrepl")
    mine = AuditKey(b"A" * 32)
    (p.parent / "keys" / "audit.key").write_bytes(mine.secret)
    c = raw(p)
    for t in ("events", "snapshots", "runs"):
        c.execute(f"DELETE FROM {t} WHERE run_id=?", (rid,))
    c.commit()
    append_anchor(p, mine.sign({**next_link(p), "kind": "tombstone", "run_id": rid, "reason": "retention",
                                "last_seq": None, "last_hash": None, "event_count": 0, "holds": 0}))
    integ = integrity(p)
    assert integ["ok"] is False and any("unknown key_id" in x for x in integ["anchor_problems"]), integ


def test_key_pinning(base, tmp_path, monkeypatch):
    d, _ = base
    p = clone(d, tmp_path, "pin")
    monkeypatch.setenv("CTD_AUDIT_KEY_ID", key_of(p).key_id)
    db = Database(str(p))
    try:
        assert db.audit_key().key_id == key_of(p).key_id
    finally:
        db.close()
    (p.parent / "keys" / "audit.key").write_bytes(b"B" * 32)
    db = Database(str(p))
    try:
        with pytest.raises(AuditKeyError):
            db.audit_key()
    finally:
        db.close()


def test_short_key_file_clear_error(tmp_path):
    """Was: FileExistsError from a corrupt/short key file."""
    k = tmp_path / "keys" / "audit.key"
    k.parent.mkdir()
    k.write_bytes(b"short")
    with pytest.raises(AuditKeyError) as ei:
        load_or_create_key(k)
    assert "5 bytes" in ei.value.message


def test_key_creation_atomic_and_concurrent(tmp_path):
    import threading

    path = tmp_path / "keys" / "audit.key"
    got: list[str] = []

    def worker():
        got.append(load_or_create_key(path).key_id)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(got)) == 1 and len(path.read_bytes()) == 32
    assert not [x for x in path.parent.iterdir() if x.name.endswith(".tmp")]


def test_in_process_key_deleted_writer_keeps_signing_verifier_says_missing(tmp_path):
    db = Database(str(tmp_path / DB_NAME))
    k1 = db.audit_key()
    (tmp_path / "keys" / "audit.key").unlink()
    assert db.audit_key() is k1  # documented: the running process keeps its loaded key
    assert db.verification_key() is None
    db.close()


# ============================================================================ offline verifier
def _cli(tmp_path, capsys, text: str | bytes, keyfile: Path, name: str = "b.json") -> tuple[int, str]:
    f = tmp_path / name
    f.write_bytes(text.encode() if isinstance(text, str) else text)
    rc = verify_main([str(f), "--key", str(keyfile)])
    cap = capsys.readouterr()
    return rc, cap.out + cap.err


def _keyfile(d: Path) -> Path:
    return d / "keys" / "audit.key"


@pytest.fixture(scope="module")
def bundle(base):
    d, rid = base
    return export(d / DB_NAME, rid)


def test_HELD_clean_export_exit0(base, bundle, tmp_path, capsys):
    rc, out = _cli(tmp_path, capsys, json.dumps(bundle), _keyfile(base[0]))
    assert rc == 0 and out.startswith("OK"), out
    assert bundle["run_id"] == bundle["run"]["run_id"]


def test_offline_truncate_strip_manifest_and_anchor_exit2(base, bundle, tmp_path, capsys):
    """Was ND: 'OK: Verified', exit 0."""
    b = copy.deepcopy(bundle)
    evs = b["events"]
    cut = max(i for i, e in enumerate(evs) if e["event_type"] == "STATE_TRANSITION" and e["data"].get("to") == "HOLD")
    b["events"] = evs[:cut]
    b["manifest"] = None
    b["run_started_anchor"] = None
    b["run"]["ended_at"] = None
    b["run"]["holds"], b["run"]["dispatches"] = counts(b["events"])
    rc, out = _cli(tmp_path, capsys, json.dumps(b), _keyfile(base[0]))
    assert rc == 2 and "run-start" in out, out


def test_offline_strip_manifest_only_exit2(base, bundle, tmp_path, capsys):
    b = copy.deepcopy(bundle)
    b["events"] = b["events"][:-3]
    b["manifest"] = None
    b["run"]["ended_at"] = None
    b["run"]["holds"], b["run"]["dispatches"] = counts(b["events"])
    rc, out = _cli(tmp_path, capsys, json.dumps(b), _keyfile(base[0]))
    assert rc == 2 and out.startswith("UNVERIFIED_TAIL"), out


def test_offline_forged_manifest_unknown_key_id_exit1(base, bundle, tmp_path, capsys):
    """Was ND: exit 2 ('not verifiable') for a tampered bundle."""
    b = copy.deepcopy(bundle)
    b["events"] = b["events"][:-3]
    m = b["manifest"]
    m.update(key_id="f" * 16, last_seq=b["events"][-1]["seq"], last_hash=b["events"][-1]["hash"],
             event_count=len(b["events"]))
    b["run"]["ended_at"] = None
    m["summary"]["ended_at"] = None
    rc, out = _cli(tmp_path, capsys, json.dumps(b), _keyfile(base[0]))
    assert rc == 1 and "key_id mismatch" in out, out


def test_offline_wrong_key_file_exit2(base, bundle, tmp_path, capsys):
    other = tmp_path / "other.key"
    other.write_bytes(b"C" * 32)
    rc, out = _cli(tmp_path, capsys, json.dumps(bundle), other)
    assert rc == 2, out


def test_offline_short_key_file_exit2(base, bundle, tmp_path, capsys):
    short = tmp_path / "short.key"
    short.write_bytes(b"x")
    rc, out = _cli(tmp_path, capsys, json.dumps(bundle), short)
    assert rc == 2 and "bytes" in out, out


def test_offline_downgrade_legacy_strip_anchors_not_ok(base, bundle, tmp_path, capsys):
    b = copy.deepcopy(bundle)
    to_legacy(b["events"])
    b["manifest"] = None
    b["run_started_anchor"] = None
    b["run"]["ended_at"] = None
    rc, out = _cli(tmp_path, capsys, json.dumps(b), _keyfile(base[0]))
    assert rc == 2 and "LEGACY_UNKEYED" in out, out


def test_D_offline_duplicate_key(base, bundle, tmp_path, capsys):
    t = json.dumps(bundle).replace('"disclaimer":', '"disclaimer": "x", "disclaimer":', 1)
    rc, _ = _cli(tmp_path, capsys, t, _keyfile(base[0]))
    assert rc == 1


def test_HELD_offline_nan_malformed(base, bundle, tmp_path, capsys):
    t = json.dumps(bundle).replace('"exported_at": ', '"exported_at": NaN, "x": ', 1)
    rc, _ = _cli(tmp_path, capsys, t, _keyfile(base[0]))
    assert rc == 3


def test_HELD_offline_1e400_becomes_inf(base, bundle, tmp_path, capsys):
    t = json.dumps(bundle)
    ts = repr(bundle["events"][3]["timestamp"])
    t = t.replace(f'"timestamp": {ts}', '"timestamp": 1e400', 1)
    rc, out = _cli(tmp_path, capsys, t, _keyfile(base[0]))
    assert rc == 1, out


CRAFTED = {
    "last_event_seq_string": ("events[-1].seq='x'", 3),
    "last_event_seq_null": ("events[-1].seq=None", 3),
    "last_event_seq_bool": ("events[-1].seq=True", 3),
    "first_event_seq_string_mixed": ("events[0].seq='x';events[0].key_id=None", 3),
    "manifest_last_seq_string": ("manifest.last_seq='x'", 3),
    "manifest_snapshots_int": ("manifest.snapshots=5", 3),
    "manifest_flags_int": ("manifest.unsafe_config_flags=5", 3),
    "event_data_snapshot_prune_int": ("events[2].data.snapshot_prune=5", 1),
    "events_seq_float": ("events[-1].seq=1.5", 3),
    "events_not_list": ("events={}", 3),
    "run_missing_run_id": ("run.run_id=None", 3),
}


def _apply(b, spec):
    for part in spec.split(";"):
        path, val = part.split("=", 1)
        v = eval(val)  # noqa: S307 - fixed test vectors above
        tgt = b
        toks = path.replace("]", "").replace("[", ".").split(".")
        for t in toks[:-1]:
            tgt = tgt[int(t)] if t.lstrip("-").isdigit() else tgt[t]
        last = toks[-1]
        if last.lstrip("-").isdigit():
            tgt[int(last)] = v
        else:
            tgt[last] = v
    return b


@pytest.mark.parametrize("name", list(CRAFTED))
def test_offline_crafted_inputs(base, bundle, tmp_path, capsys, name):
    spec, expected = CRAFTED[name]
    text = json.dumps(_apply(copy.deepcopy(bundle), spec))
    rc, out = _cli(tmp_path, capsys, text, _keyfile(base[0]), name=f"{name}.json")
    assert "Traceback" not in out
    assert rc == expected, out


def test_offline_deep_nesting_subprocess(base, tmp_path):
    f = tmp_path / "deep.json"
    f.write_text('{"events": ' + "[" * 200000 + "]" * 200000 + "}")
    r = subprocess.run([sys.executable, "-m", "app.audit.verify", str(f), "--key", str(_keyfile(base[0]))],
                       cwd=str(BACKEND), capture_output=True, text=True, timeout=120)
    assert r.returncode == 3 and "Traceback" not in r.stdout + r.stderr, r.stdout + r.stderr


def test_offline_size_cap(base, bundle, tmp_path, capsys, monkeypatch):
    from app.audit import verify as verify_mod

    monkeypatch.setattr(verify_mod, "MAX_BUNDLE_BYTES", 1000)
    rc, out = _cli(tmp_path, capsys, json.dumps(bundle), _keyfile(base[0]))
    assert rc == 3 and "limit" in out, out


# ============================================================================ snapshot pruning
def _run_with_hold_and_routine(tmp_path):
    db = Database(str(tmp_path / DB_NAME))
    mgr = manager(db)
    mgr.start_run(RunRequest(scenario_id="lap_bar_open", seed=7))
    run = mgr.run
    for _ in range(80):
        run.clock.advance(0.1)
        mgr.tick()
    for _ in range(12):
        run.record(AuditEventType.SYSTEM_HEALTH, "routine", run.clock.now(),
                   snapshot_id=run.store_evidence(run.clock.now()))
    return db, mgr, run


def _hold_snapshot(db, rid):
    return next(e for e in db.get_events(rid) if e.snapshot_id and e.event_type.value in
                ("STATE_TRANSITION", "DECISION_CHANGED") and (e.data or {}).get("to") == "HOLD")


def test_HELD_thinning_keeps_hold_evidence(tmp_path):
    db, mgr, run = _run_with_hold_and_routine(tmp_path)
    rid = run.run_id
    hold_snaps = {e.snapshot_id for e in db.get_events(rid) if e.snapshot_id and e.event_type.value in
                  ("STATE_TRANSITION", "DECISION_CHANGED") and (e.data or {}).get("to") == "HOLD"}
    assert hold_snaps
    pruned = thin_snapshots(run, cap=1, force=True)
    assert pruned and not (set(pruned) & hold_snaps)
    mgr.stop_run("x")
    assert verify_run(db, rid)["status"] == "ok"
    db.close()


def test_thinning_reads_only_the_pictures_it_deletes(tmp_path, monkeypatch):
    """It runs every few seconds in the live loop. Reading every kept picture there froze the screen for seconds
    once a run had some thousand of them."""
    db, mgr, run = _run_with_hold_and_routine(tmp_path)
    read: list[list[str] | None] = []
    real = db.snapshot_digests
    monkeypatch.setattr(db, "snapshot_digests", lambda rid, ids=None: read.append(ids) or real(rid, ids))
    stored = db.snapshot_ids(run.run_id)
    assert thin_snapshots(run, cap=len(stored) - 1, force=True) == [] and read == []  # kept ones do not count
    pruned = thin_snapshots(run, cap=5, force=True)
    assert pruned and read == [pruned]
    assert pruned == [s for s in stored if s in pruned], "the oldest go first"
    assert db.snapshot_ids(run.run_id) == [s for s in stored if s not in pruned]
    monkeypatch.undo()
    mgr.stop_run("x")
    assert verify_run(db, run.run_id)["status"] == "ok"
    db.close()


@pytest.mark.parametrize("event_type", [AuditEventType.CYCLE_EVENT, AuditEventType.SYSTEM_HEALTH])
def test_prune_record_cannot_cover_hold_evidence(tmp_path, event_type):
    """Was ND: any event carrying data.snapshot_prune licensed deleting HOLD evidence."""
    db, mgr, run = _run_with_hold_and_routine(tmp_path)
    rid = run.run_id
    hold = _hold_snapshot(db, rid)
    d = next(x for x in db.snapshot_digests(rid) if x["snapshot_id"] == hold.snapshot_id)
    run.record(event_type, "prune", run.clock.now(), data={"snapshot_prune": [d]})
    db.delete_snapshots(rid, [hold.snapshot_id])
    mgr.stop_run("x")
    rep = verify_run(db, rid)
    db.close()
    assert failed(rep), rep


def test_prune_record_does_not_cover_later_citations(tmp_path):
    db, mgr, run = _run_with_hold_and_routine(tmp_path)
    rid = run.run_id
    sid = run.store_evidence(run.clock.now())  # stored, not yet cited
    d = next(x for x in db.snapshot_digests(rid) if x["snapshot_id"] == sid)
    run.record(AuditEventType.SYSTEM_HEALTH, "prune", run.clock.now(), data={"snapshot_prune": [d]})
    run.record(AuditEventType.SYSTEM_HEALTH, "routine", run.clock.now(), snapshot_id=sid)  # cited after
    db.delete_snapshots(rid, [sid])
    mgr.stop_run("x")
    rep = verify_run(db, rid)
    db.close()
    assert failed(rep) and any("missing" in x for x in rep["problems"]), rep


# ============================================================================ report escaping
def test_HELD_report_escapes_new_fields(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "xss")
    c = raw(p)
    evil = '<img src=x onerror=alert(1)>"‮'
    sid = c.execute("SELECT snapshot_id FROM snapshots WHERE run_id=? LIMIT 1", (rid,)).fetchone()[0]
    c.execute("UPDATE snapshots SET snapshot_id=? WHERE snapshot_id=?", (evil, sid))
    set_summary(c, rid, scenario_id=evil, video_source=evil)
    c.commit()
    exp = export(p, rid)
    exp["unsafe_config_flags"] = [evil]
    exp["chain_verification"]["warnings"].append(evil)
    exp["chain_verification"]["algorithm"] = evil
    exp["chain_verification"]["last_hash"] = evil
    html = render_html_report(exp)
    assert "<img" not in html and "‮" not in html
    assert exp["chain_verification"]["status"] == "failed"


# ============================================================================ robustness / performance
def test_bad_summary_row_isolated(base, tmp_path):
    """Was CRASH: an invalid enum in one summary_json made /verify and deep /integrity raise."""
    d, rid = base
    p = clone(d, tmp_path, "badsum")
    db = Database(str(p))
    try:
        mgr = manager(db)
        mgr.start_run(RunRequest(scenario_id="all_clear", seed=1))
        other = mgr.run.run_id
        mgr.run.clock.advance(0.1)
        mgr.tick()
        mgr.stop_run("done")
    finally:
        db.close()
    c = raw(p)
    set_summary(c, rid, final_state="NOPE")
    c.commit()
    rep = verify(p, rid)
    assert failed(rep) and rep.get("reason") == "unparsable", rep
    integ = integrity(p, deep=True)
    by_id = {r["run_id"]: r for r in integ["runs"]}
    assert by_id[rid]["status"] == "failed" and by_id[other]["status"] == "ok", integ
    assert integ["ok"] is False


def test_integrity_parses_anchor_log_once_and_paginates(tmp_path, monkeypatch):
    for _ in range(4):
        make_run(tmp_path, seconds=0.5)
    calls = []
    real = export_mod.build_index
    monkeypatch.setattr(export_mod, "build_index", lambda *a, **k: calls.append(1) or real(*a, **k))
    first = integrity(tmp_path / DB_NAME, deep=True, limit=3)
    assert len(calls) == 1
    assert first["ok"] is True, first
    assert len(first["runs"]) == 3 and first["runs_total"] == 4 and first["next_offset"] == 3
    second = integrity(tmp_path / DB_NAME, deep=True, limit=3, offset=3)
    assert len(second["runs"]) == 1 and second["next_offset"] is None


def test_integrity_route_runs_in_worker_thread(tmp_path, monkeypatch):
    import threading

    from fastapi.testclient import TestClient

    from app.api import routes_audit
    from app.main import AppSettings, create_app
    from tests.api.fakes import FakeFactory

    seen = {}
    real = routes_audit.integrity_report

    def spy(*a, **k):
        seen["thread"] = threading.current_thread().name
        return real(*a, **k)

    monkeypatch.setattr(routes_audit, "integrity_report", spy)
    settings = AppSettings(db_path=":memory:", autostart=False, loop_enabled=False, factory=FakeFactory(),
                           upload_dir=tmp_path / "uploads", frontend_dist=tmp_path / "nodist")
    with TestClient(create_app(settings), base_url="http://localhost") as client:
        r = client.get("/api/audit/integrity", params={"deep": True, "limit": 5})
    assert r.status_code == 200, r.text
    assert seen["thread"] != threading.main_thread().name
    assert "unverifiable_runs" in r.json()
