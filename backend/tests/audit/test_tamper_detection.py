"""Audit tamper detection (ported from the audit review; expectations flipped).

Every case the review found NOT DETECTED is now DETECTED, for an attacker who has write access
to the SQLite database (or the export file) but not the audit key file. Attacks by someone who
also holds the key are out of scope (see docs/SAFETY_AND_LIMITATIONS.md); the last section shows
what still holds in that case (the anchor log) and what does not.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from app.audit.events import AuditLog, check_chain, compute_hash, compute_keyed_hash, verify_chain
from app.audit.export import build_export, chain_report, integrity_report, verify_run
from app.audit.keys import AuditKey, read_key
from app.audit.report import render_html_report
from app.audit.retention import thin_snapshots
from app.audit.verify import main as verify_main
from app.audit.verify import verify_export
from app.config import load_ride_config
from app.domain.models import AuditEventType, EvidenceSource, OperatorAction, OperatorActionType
from app.runtime.clock import ManualClock
from app.runtime.factories import DefaultRunFactory
from app.runtime.run_manager import RunManager, RunRequest
from app.storage.db import Database

DB_NAME = "base.sqlite3"


# ----------------------------------------------------------------------------- helpers
def _manager(db: Database) -> RunManager:
    return RunManager(load_ride_config(), db, factory=DefaultRunFactory(),
                      clock_factory=lambda s: ManualClock(start=1000.0, speed=s), loop_enabled=False)


def make_run(d: Path, scenario: str = "lap_bar_open", seconds: float = 15.0, end: bool = True) -> str:
    db = Database(str(d / DB_NAME))
    mgr = _manager(db)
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
    """Copy the database and its keys dir (key + anchor log) into a fresh directory."""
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


def events(c: sqlite3.Connection, run_id: str) -> list[dict]:
    return [json.loads(r["json"]) for r in c.execute("SELECT json FROM events WHERE run_id=? ORDER BY seq",
                                                      (run_id,))]


def put_event(c: sqlite3.Connection, ev: dict) -> None:
    c.execute("INSERT OR REPLACE INTO events (run_id, seq, timestamp, event_type, json) VALUES (?,?,?,?,?)",
              (ev["run_id"], ev["seq"], ev["timestamp"], ev["event_type"], json.dumps(ev)))


def rehash_from(evs: list[dict], start: int, key: AuditKey | None = None) -> None:
    """What an attacker without the real key can do: recompute links with sha256 or a guessed key."""
    prev = evs[start - 1]["hash"] if start > 0 else "0" * 64
    for ev in evs[start:]:
        ev["prev_hash"] = prev
        ev["hash"] = compute_keyed_hash(key, prev, ev) if key else compute_hash(prev, ev)
        prev = ev["hash"]


def set_summary(c: sqlite3.Connection, run_id: str, **upd) -> None:
    s = json.loads(c.execute("SELECT summary_json FROM runs WHERE run_id=?", (run_id,)).fetchone()[0])
    s.update(upd)
    c.execute("UPDATE runs SET summary_json=? WHERE run_id=?", (json.dumps(s), run_id))


def rewrite(c: sqlite3.Connection, run_id: str, evs: list[dict]) -> None:
    """Replace the whole stored chain and fix every DB-side anchor (tail, summary count)."""
    c.execute("DELETE FROM events WHERE run_id=?", (run_id,))
    for e in evs:
        put_event(c, e)
    c.execute("UPDATE runs SET last_seq=?, last_hash=? WHERE run_id=?", (evs[-1]["seq"], evs[-1]["hash"], run_id))
    set_summary(c, run_id, events=len(evs))
    c.commit()


def verify(path: Path, run_id: str) -> dict | None:
    db = Database(str(path))
    try:
        return verify_run(db, run_id)
    finally:
        db.close()


def detected(path: Path, run_id: str) -> bool:
    rep = verify(path, run_id)
    assert rep is not None
    return rep["ok"] is False and rep["status"] == "failed"


def export(path: Path, run_id: str) -> dict:
    db = Database(str(path))
    try:
        return json.loads(json.dumps(build_export(db, run_id)))
    finally:
        db.close()


def key_of(path: Path) -> AuditKey:
    key = read_key(path.parent / "keys" / "audit.key")
    assert key is not None
    return key


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("audit_base")
    rid = make_run(d)
    rep = verify(d / DB_NAME, rid)
    assert rep["ok"] is True and rep["status"] == "ok", rep
    assert rep["manifest_status"] == "valid" and rep["chain_format"] == "keyed"
    return d, rid


# ----------------------------------------------------------------------- baseline
def test_clean_run_verifies_and_is_keyed(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "clean")
    evs = events(raw(p), rid)
    assert all(e["key_id"] == key_of(p).key_id for e in evs)
    cfg_ev = next(e for e in evs if e["event_type"] == "CONFIG_LOADED")
    assert len(cfg_ev["data"]["config_json_sha256"]) == 64
    cited = [e for e in evs if e["snapshot_id"]]
    assert cited and all(e["snapshot_sha256"] for e in cited)
    assert (d / "keys" / "audit-anchors.jsonl").exists()


# ------------------------------------------------------------- event edits / rehash
def test_edit_event_field_no_rehash(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "edit")
    c = raw(p)
    e = next(x for x in events(c, rid) if x["event_type"] == "OPERATOR_ACTION")
    e["data"]["action"]["reason"] = "forged reason"
    put_event(c, e)
    c.commit()
    assert detected(p, rid)


@pytest.mark.parametrize("attacker_key", [None, AuditKey(b"\x01" * 32)], ids=["sha256", "wrong-key"])
def test_edit_event_with_full_rehash_and_tail_update(base, tmp_path, attacker_key):
    d, rid = base
    p = clone(d, tmp_path, "edit_rehash")
    c = raw(p)
    evs = events(c, rid)
    i = next(k for k, x in enumerate(evs) if x["event_type"] == "OPERATOR_ACTION")
    evs[i]["data"]["action"]["reason"] = "forged reason"
    rehash_from(evs, i, attacker_key)
    rewrite(c, rid, evs)
    assert detected(p, rid)


def test_downgrade_to_legacy_unkeyed_chain(base, tmp_path):
    """Strip key_id and recompute a 'legacy' sha256 chain: the signed run-start record says keyed."""
    d, rid = base
    p = clone(d, tmp_path, "downgrade")
    c = raw(p)
    evs = events(c, rid)
    for e in evs:
        e.pop("key_id")
    evs[5]["summary"] = "forged"
    rehash_from(evs, 0)
    rewrite(c, rid, evs)
    rep = verify(p, rid)
    assert rep["ok"] is False and any("downgraded" in x for x in rep["problems"])


def test_delete_middle_event(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "del_mid")
    c = raw(p)
    c.execute("DELETE FROM events WHERE run_id=? AND seq=50", (rid,))
    c.commit()
    assert detected(p, rid)


def test_delete_middle_event_renumber_rehash(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "del_mid_rehash")
    c = raw(p)
    evs = events(c, rid)
    del evs[49]
    for k, e in enumerate(evs, 1):
        e["seq"] = k
    rehash_from(evs, 49)
    rewrite(c, rid, evs)
    assert detected(p, rid)


def test_truncate_tail_and_update_tail_columns(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "trunc")
    c = raw(p)
    kept = events(c, rid)[:-5]
    c.execute("DELETE FROM events WHERE run_id=? AND seq>?", (rid, kept[-1]["seq"]))
    c.execute("UPDATE runs SET last_seq=?, last_hash=? WHERE run_id=?", (kept[-1]["seq"], kept[-1]["hash"], rid))
    c.commit()
    assert detected(p, rid)


def test_truncate_tail_forge_run_ended(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "trunc_forge")
    c = raw(p)
    evs = events(c, rid)
    end = evs[-1]
    cut = next(k for k, x in enumerate(evs) if x["event_type"] == "STATE_TRANSITION"
               and x["data"].get("to") == "HOLD" and k > len(evs) // 2)
    kept = evs[:cut]
    end["seq"] = kept[-1]["seq"] + 1
    kept.append(end)
    rehash_from(kept, len(kept) - 1)
    rewrite(c, rid, kept)
    assert detected(p, rid)


def test_reorder_swap_two_events(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "reorder")
    c = raw(p)
    evs = events(c, rid)
    a, b = evs[20], evs[21]
    a["seq"], b["seq"] = b["seq"], a["seq"]
    put_event(c, a)
    put_event(c, b)
    c.commit()
    assert detected(p, rid)


def test_reorder_with_rehash(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "reorder_rehash")
    c = raw(p)
    evs = events(c, rid)
    evs[20], evs[21] = evs[21], evs[20]
    for k, e in enumerate(evs, 1):
        e["seq"] = k
    rehash_from(evs, 20)
    rewrite(c, rid, evs)
    assert detected(p, rid)


@pytest.mark.parametrize("fix_tail", [False, True])
def test_insert_event_with_recomputed_hashes(base, tmp_path, fix_tail):
    d, rid = base
    p = clone(d, tmp_path, f"insert_{fix_tail}")
    c = raw(p)
    evs = events(c, rid)
    fake = dict(evs[-2])
    fake["data"] = {}
    fake["summary"] = "OPERATOR override approved"
    evs.insert(len(evs) - 1, fake)
    for k, e in enumerate(evs, 1):
        e["seq"] = k
    rehash_from(evs, len(evs) - 2)
    if fix_tail:
        rewrite(c, rid, evs)
    else:
        c.execute("DELETE FROM events WHERE run_id=?", (rid,))
        for e in evs:
            put_event(c, e)
        c.commit()
    assert detected(p, rid)


def test_erase_all_holds_with_rehash(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "erase_holds")
    c = raw(p)
    evs = [e for e in events(c, rid)
           if not (e["event_type"] in ("STATE_TRANSITION", "DECISION_CHANGED") and e["data"].get("to") == "HOLD")]
    for k, e in enumerate(evs, 1):
        e["seq"] = k
    rehash_from(evs, 0)
    rewrite(c, rid, evs)
    set_summary(c, rid, holds=0)
    c.commit()
    assert detected(p, rid)


# ---------------------------------------------------- run row: summary, config, times
def test_summary_counters_bound(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "summary")
    c = raw(p)
    set_summary(c, rid, holds=0, dispatches=7, final_state="READY")
    c.commit()
    rep = verify(p, rid)
    assert rep["ok"] is False
    assert any("manifest" in x for x in rep["problems"]) and any("audit events record" in x for x in rep["problems"])


def test_config_hash_chain_false_does_not_downgrade(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "cfg_downgrade")
    c = raw(p)
    cfg = json.loads(c.execute("SELECT config_json FROM runs WHERE run_id=?", (rid,)).fetchone()[0])
    cfg["audit"]["hash_chain"] = False
    c.execute("UPDATE runs SET config_json=? WHERE run_id=?", (json.dumps(cfg, sort_keys=True), rid))
    c.execute("UPDATE events SET json=json_set(json,'$.summary','forged') WHERE run_id=? AND seq=5", (rid,))
    c.commit()
    rep = verify(p, rid)
    assert rep["status"] == "failed" and rep["ok"] is False


def test_config_json_edit_detected(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "cfg_edit")
    c = raw(p)
    cfg = json.loads(c.execute("SELECT config_json FROM runs WHERE run_id=?", (rid,)).fetchone()[0])
    cfg["station_policy"]["operator_confirmation_required"] = False
    c.execute("UPDATE runs SET config_json=? WHERE run_id=?", (json.dumps(cfg, sort_keys=True), rid))
    c.commit()
    rep = verify(p, rid)
    assert rep["ok"] is False and any("config" in x.lower() for x in rep["problems"])


def test_run_window_shift_detected(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "window")
    c = raw(p)
    started, ended = c.execute("SELECT started_at, ended_at FROM runs WHERE run_id=?", (rid,)).fetchone()
    c.execute("UPDATE runs SET started_at=?, ended_at=? WHERE run_id=?", (started + 86400, ended + 86400, rid))
    s = json.loads(c.execute("SELECT summary_json FROM runs WHERE run_id=?", (rid,)).fetchone()[0])
    set_summary(c, rid, started_at=s["started_at"] + 86400, ended_at=s["ended_at"] + 86400)
    c.commit()
    assert detected(p, rid)


def test_event_index_columns_cross_checked(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "cols")
    c = raw(p)
    c.execute("UPDATE events SET timestamp=0, event_type='DISPATCH' WHERE run_id=? AND seq=10", (rid,))
    c.commit()
    assert detected(p, rid)


def test_db_manifest_edit_detected(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "db_manifest")
    c = raw(p)
    m = json.loads(c.execute("SELECT manifest_json FROM runs WHERE run_id=?", (rid,)).fetchone()[0])
    m["summary"]["holds"] = 0
    c.execute("UPDATE runs SET manifest_json=? WHERE run_id=?", (json.dumps(m), rid))
    c.commit()
    assert detected(p, rid)


# ---------------------------------------------------------------------- deletion
def test_delete_whole_run_reported(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "delete_run")
    c = raw(p)
    for t in ("events", "snapshots", "runs"):
        c.execute(f"DELETE FROM {t} WHERE run_id=?", (rid,))
    c.commit()
    rep = verify(p, rid)
    assert rep is not None and rep["ok"] is False and "missing from the database" in rep["problems"][0]
    db = Database(str(p))
    try:
        integ = integrity_report(db)
    finally:
        db.close()
    assert integ["ok"] is False
    assert {"run_id": rid, "kind": "missing_from_db"}.items() <= next(
        x for x in integ["discrepancies"] if x["run_id"] == rid).items()


def test_retention_prune_writes_tombstones(tmp_path):
    ids = []
    for _ in range(3):
        ids.append(make_run(tmp_path, seconds=3.0))
    db = Database(str(tmp_path / DB_NAME))
    try:
        doomed = db.apply_retention(keep=1)
        assert doomed and set(doomed) < set(ids)
        integ = integrity_report(db)
        assert not [x for x in integ["discrepancies"] if x["kind"] == "missing_from_db"], integ
        for rid in doomed:
            rep = verify_run(db, rid)
            assert rep["status"] == "deleted" and rep["tombstone"]["reason"] == "retention"
            assert "holds" in rep["tombstone"] and rep["tombstone"]["event_count"] > 0
    finally:
        db.close()
    lines = (tmp_path / "keys" / "audit-anchors.jsonl").read_text().splitlines()
    assert sum('"kind":"tombstone"' in ln for ln in lines) == len(doomed)


# ---------------------------------------------------------------------- snapshots
def _first_snapshot(c: sqlite3.Connection, rid: str):
    return c.execute("SELECT snapshot_id, json FROM snapshots WHERE run_id=? ORDER BY created_at LIMIT 1",
                     (rid,)).fetchone()


def test_alter_snapshot_json(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "snap_json")
    c = raw(p)
    row = _first_snapshot(c, rid)
    s = json.loads(row["json"])
    s["decision"] = "CLEAR"
    c.execute("UPDATE snapshots SET json=? WHERE snapshot_id=?", (json.dumps(s), row["snapshot_id"]))
    c.commit()
    assert detected(p, rid)


def test_add_or_alter_snapshot_jpeg(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "snap_jpeg")
    c = raw(p)
    row = _first_snapshot(c, rid)
    c.execute("UPDATE snapshots SET jpeg=? WHERE snapshot_id=?", (b"\xff\xd8forged\xff\xd9", row["snapshot_id"]))
    c.commit()
    assert detected(p, rid)


def test_delete_snapshot_rows(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "snap_del")
    c = raw(p)
    c.execute("DELETE FROM snapshots WHERE run_id=?", (rid,))
    c.commit()
    rep = verify(p, rid)
    assert rep["ok"] is False and any("missing" in x for x in rep["problems"])


# -------------------------------------------------------------- canonicalization
def test_duplicate_keys_in_stored_json(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "dupkey")
    c = raw(p)
    row = c.execute("SELECT json FROM events WHERE run_id=? AND seq=3", (rid,)).fetchone()[0]
    c.execute("UPDATE events SET json=? WHERE run_id=? AND seq=3",
              ('{"summary":"FORGED (first-wins readers see this)",' + row[1:], rid))
    c.commit()
    rep = verify(p, rid)
    assert rep["ok"] is False and any("duplicate key" in x for x in rep["problems"])


def test_backdate_with_rehash_detected(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "backdate")
    c = raw(p)
    evs = events(c, rid)
    evs[30]["timestamp"] -= 3600
    rehash_from(evs, 30)
    rewrite(c, rid, evs)
    assert detected(p, rid)


def test_non_monotonic_timestamps():
    key = AuditKey(b"\x02" * 32)
    log = AuditLog("r", "c", key=key)
    for t in (100.0, 50.0, 10_000.0, 1.0):
        log.append(AuditEventType.SYSTEM_HEALTH, "t", timestamp=t, source=EvidenceSource.SYSTEM_HEALTH,
                   source_version="v")
    evs = [e.model_dump(mode="json") for e in log.events]
    assert [e["timestamp"] for e in evs] == [100.0, 100.0, 10_000.0, 10_000.0]  # clamped at append
    assert evs[1]["data"]["timestamp_clamped_from"] == 50.0
    assert verify_chain(evs, key) == (True, None)
    evs[1]["timestamp"] = 50.0  # a stored chain that goes backwards fails, whatever the MACs say
    evs[1]["hash"] = compute_keyed_hash(key, evs[0]["hash"], evs[1])
    rehash_from(evs, 2, key)
    assert check_chain(evs, key).problems


# ---------------------------------------------------------------------- key handling
def test_missing_key_is_unverifiable_not_ok(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "nokey")
    (p.parent / "keys" / "audit.key").unlink()
    rep = verify(p, rid)
    assert rep["status"] == "unverifiable" and rep["ok"] is None
    assert rep["message"] == "unverifiable (key missing)"


def test_legacy_unkeyed_run_is_labelled(tmp_path):
    db = Database(str(tmp_path / "legacy.sqlite3"))
    try:
        log = AuditLog("legacy", "cfg", listeners=[db.append_event])
        for t in (1.0, 2.0):
            log.append(AuditEventType.SYSTEM_HEALTH, "x", timestamp=t, source=EvidenceSource.SYSTEM_HEALTH,
                       source_version="v")
        rep = integrity_report(db)
        legacy = chain_report(db.get_event_dicts("legacy"))
    finally:
        db.close()
    assert legacy["status"] == "legacy_unkeyed" and "unkeyed" in legacy["algorithm"]
    assert rep["key_status"] in ("present", "missing")


# ---------------------------------------------------------------------- crashed runs
def test_crashed_run_reports_no_manifest(tmp_path):
    rid = make_run(tmp_path, seconds=2.0, end=False)
    rep = verify(tmp_path / DB_NAME, rid)
    assert any("No manifest" in w for w in rep["warnings"])
    db = Database(str(tmp_path / DB_NAME))
    try:
        integ = integrity_report(db)
    finally:
        db.close()
    assert any(x["kind"] == "no_manifest" and x["run_id"] == rid for x in integ["discrepancies"])


# ---------------------------------------------------------------------- export / offline
def test_offline_verifier_clean_export(base, tmp_path, capsys):
    d, rid = base
    p = clone(d, tmp_path, "exp_clean")
    exp = export(p, rid)
    assert exp["manifest"]["mac"] and "Informational only" in exp["chain_verification"]["note"]
    f = tmp_path / "export.json"
    f.write_text(json.dumps(exp))
    assert verify_main([str(f), "--key", str(p.parent / "keys" / "audit.key")]) == 0
    assert "OK" in capsys.readouterr().out
    assert verify_main([str(f), "--key", str(tmp_path / "nope.key")]) == 2  # key missing: never ok


def test_offline_export_edit_rehash_and_self_report(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "exp_rehash")
    exp = export(p, rid)
    i = next(k for k, x in enumerate(exp["events"]) if x["event_type"] == "OPERATOR_ACTION")
    exp["events"][i]["data"]["action"]["reason"] = "forged"
    rehash_from(exp["events"], i)
    exp["chain_verification"]["last_hash"] = exp["events"][-1]["hash"]
    assert verify_export(exp, key_of(p))["ok"] is False


@pytest.mark.parametrize("field", ["holds", "config", "snapshots", "chain_verification"])
def test_offline_unchained_fields_bound(base, tmp_path, field):
    d, rid = base
    p = clone(d, tmp_path, f"exp_{field}")
    exp = export(p, rid)
    exp["events"][5]["summary"] = "forged" if field == "chain_verification" else exp["events"][5]["summary"]
    if field == "holds":
        exp["run"]["holds"] = 0
    elif field == "config":
        exp["config"]["station_policy"]["operator_confirmation_required"] = True
        exp["config"]["audit"]["retention_runs"] = 1
    elif field == "snapshots":
        exp["snapshots"] = []
    else:
        assert exp["chain_verification"]["ok"] is True  # the embedded block still says ok ...
    assert verify_export(exp, key_of(p))["ok"] is False  # ... but the verifier recomputes


def test_offline_duplicate_key_in_export_file(base, tmp_path):
    d, rid = base
    p = clone(d, tmp_path, "exp_dup")
    f = tmp_path / "dup.json"
    f.write_text('{"events": [], ' + json.dumps(export(p, rid))[1:])
    assert verify_main([str(f), "--key", str(p.parent / "keys" / "audit.key")]) == 1


# ---------------------------------------------------------------------- report.html
def test_report_neutralises_bidi_and_keeps_newlines(base, tmp_path):
    d, rid = base
    exp = export(clone(d, tmp_path, "report"), rid)
    ev = next(e for e in exp["events"] if e["event_type"] == "OPERATOR_ACTION")
    ev["summary"] = "Hold reviewed: ‮DEVORPPA hctaw‬"
    ev["data"]["action"]["reason"] = "fine\n\nsecond line a⁦b​c؜d﻿e"
    html = render_html_report(exp)
    for ch in "‮‬⁦​؜﻿":
        assert ch not in html
    assert "⟨U+202E⟩" in html and "⟨U+2066⟩" in html
    assert "fine\n\nsecond line" in html and "white-space:pre-wrap" in html
    assert "operator id (client-asserted, unauthenticated)" in html


def test_report_flags_summary_mismatch(base, tmp_path):
    d, rid = base
    exp = export(clone(d, tmp_path, "report_mm"), rid)
    exp["run"]["holds"] = 0
    assert "MISMATCH: run summary says 0" in render_html_report(exp)


# ---------------------------------------------------------------------- memory / retention
def test_in_memory_events_capped():
    key = AuditKey(b"\x03" * 32)
    log = AuditLog("r", "c", key=key, max_in_memory=5)
    for t in range(20):
        log.append(AuditEventType.SYSTEM_HEALTH, "x", timestamp=float(t), source=EvidenceSource.SYSTEM_HEALTH,
                   source_version="v")
    assert len(log) == 20 and len(log.events) == 5 and log.last_seq == 20
    assert log.events[0].seq == 16 and log.verify()


def test_snapshot_thinning_is_recorded_and_verifiable(tmp_path):
    db = Database(str(tmp_path / DB_NAME))
    try:
        mgr = _manager(db)
        mgr.start_run(RunRequest(scenario_id="lap_bar_open", seed=7))
        run = mgr.run
        for _ in range(60):
            run.clock.advance(0.1)
            mgr.tick()
        for _ in range(12):  # routine (non-HOLD) evidence snapshots
            run.record(AuditEventType.SYSTEM_HEALTH, "routine", run.clock.now(),
                       snapshot_id=run.store_evidence(run.clock.now()))
        before = db.snapshot_count(run.run_id)
        pruned = thin_snapshots(run, cap=3, force=True)
        assert pruned and db.snapshot_count(run.run_id) == before - len(pruned)
        rid = run.run_id
        mgr.stop_run("done")
        rep = verify_run(db, rid)
        assert rep["ok"] is True, rep
        # Deleting a kept (unrecorded) snapshot is still detected.
        kept = db.list_snapshots(rid)[0]["snapshot_id"]
        with db._lock:
            db._conn.execute("DELETE FROM snapshots WHERE snapshot_id=?", (kept,))
            db._conn.commit()
        assert verify_run(db, rid)["ok"] is False
    finally:
        db.close()


# ---------------------------------------------------------------------- out of scope
def test_attacker_with_key_still_caught_by_anchor_log(base, tmp_path):
    """With the key an attacker can re-sign the chain and the DB manifest; the anchor log copy of the
    manifest (if kept append-only elsewhere) still disagrees. If they can also rewrite the anchor
    log, nothing here can detect it (documented as out of scope)."""
    d, rid = base
    p = clone(d, tmp_path, "insider")
    key = key_of(p)
    c = raw(p)
    evs = events(c, rid)
    evs[10]["summary"] = "forged by an insider"
    rehash_from(evs, 10, key)
    rewrite(c, rid, evs)
    m = json.loads(c.execute("SELECT manifest_json FROM runs WHERE run_id=?", (rid,)).fetchone()[0])
    m["last_hash"] = evs[-1]["hash"]
    c.execute("UPDATE runs SET manifest_json=? WHERE run_id=?", (json.dumps(key.sign(m)), rid))
    c.commit()
    rep = verify(p, rid)
    assert rep["ok"] is False and any("anchor log" in x or "Manifest" in x for x in rep["problems"])
