from __future__ import annotations

import hashlib
import json

from app.audit.events import GENESIS_HASH, AuditLog, canonical_json, compute_hash, verify_chain
from app.audit.export import DISCLAIMER, build_export
from app.audit.report import render_html_report
from app.domain.models import AuditEventType, EvidenceSource, RunMode, RunSummary

SYS = EvidenceSource.SYSTEM_HEALTH


def _log(n: int = 5, listeners=()) -> AuditLog:
    log = AuditLog("run-test", "cfghash", listeners=listeners)
    for i in range(n):
        log.append(
            AuditEventType.CHECK_TRANSITION,
            f"event {i}",
            timestamp=100.0 + i * 0.1,
            source=SYS,
            source_version="v1",
            frame_id=i,
            data={"i": i, "confidence": 0.5, "nested": {"b": 1, "a": [1, 2]}},
        )
    return log


def test_first_event_uses_genesis_and_spec_formula():
    log = _log(1)
    ev = log.events[0]
    assert ev.prev_hash == GENESIS_HASH == "0" * 64
    body = ev.model_dump(mode="json")
    body.pop("hash")
    for k in ("key_id", "snapshot_sha256", "jpeg_sha256"):  # legacy format: null integrity fields omitted
        assert body.pop(k) is None
    expected = hashlib.sha256(
        (GENESIS_HASH + json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)).encode()
    ).hexdigest()
    assert ev.hash == expected


def test_chain_links_and_seq_monotonic():
    events = _log(6).events
    assert [e.seq for e in events] == [1, 2, 3, 4, 5, 6]
    for prev, cur in zip(events, events[1:], strict=False):
        assert cur.prev_hash == prev.hash
    assert verify_chain(events) == (True, None)


def test_verify_accepts_dicts_from_json_roundtrip():
    events = [json.loads(e.model_dump_json()) for e in _log(4).events]
    assert verify_chain(events) == (True, None)


def test_tamper_detected_at_edited_seq():
    events = [e.model_dump(mode="json") for e in _log(6).events]
    events[3]["summary"] = "nothing to see here"
    assert verify_chain(events) == (False, 4)


def test_tamper_data_field_detected():
    events = [e.model_dump(mode="json") for e in _log(5).events]
    events[1]["data"]["confidence"] = 0.99
    assert verify_chain(events) == (False, 2)


def test_deleted_event_detected():
    events = [e.model_dump(mode="json") for e in _log(5).events]
    del events[2]
    ok, bad = verify_chain(events)
    assert not ok and bad == 4


def test_recomputed_hash_still_breaks_next_link():
    events = [e.model_dump(mode="json") for e in _log(5).events]
    events[1]["summary"] = "forged"
    body = {k: v for k, v in events[1].items() if k != "hash"}
    events[1]["hash"] = compute_hash(events[1]["prev_hash"], body)
    assert verify_chain(events) == (False, 3)


def test_canonical_json_is_order_independent():
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1}) == '{"a":2,"b":1}'


def test_failing_listener_does_not_break_chain():
    seen = []

    def bad(_):
        raise RuntimeError("boom")

    log = _log(3, listeners=[bad, seen.append])
    assert len(seen) == 3 and verify_chain(log.events)[0]


def _stored_run(db, n_events: int = 6) -> RunSummary:
    summary = RunSummary(run_id="run-test", mode=RunMode.SIMULATOR, scenario_id="all_clear", started_at=100.0,
                         config_hash="cfghash", source_version="v1")
    db.insert_run(summary, {"config_version": "demo-1", "policy_version": "p1"})
    # The evidence snapshot is stored before the event citing it, so its hashes are bound.
    db.insert_snapshot("snap-1", "run-test", 3, 101.0, '{"x":1}', b"\xff\xd8jpeg")
    log = AuditLog("run-test", "cfghash", listeners=[db.append_event], key=db.audit_key(),
                   snapshot_hashes=db.snapshot_hashes)
    log.append(AuditEventType.RUN_STARTED, "Run started", timestamp=100.0, source=SYS, source_version="v1")
    log.append(AuditEventType.DECISION_CHANGED, "Decision CLEAR → HOLD: Gate G1 open", timestamp=101.0,
               source=EvidenceSource.SIMULATED_GROUND_TRUTH, source_version="v1",
               data={"to": "HOLD", "reasons": ["Gate G1 open"], "blocking": ["station.gate.G1"], "confidence": 0.91},
               snapshot_id="snap-1")
    log.append(AuditEventType.OPERATOR_ACTION, 'OVERRIDE on seat.C1-R1-S1.belt — reason: "checked by hand"',
               timestamp=102.0, source=EvidenceSource.OPERATOR_CONFIRMED, source_version="v1",
               data={"action": {"action_type": "OVERRIDE", "operator_id": "op", "target_id": "x",
                                "reason": "checked by hand <b>"}, "message": "ok", "override": True})
    log.append(AuditEventType.ARTICLE_TRANSITION, "Article trk-1: — → HOLD — phone in hand", timestamp=103.0,
               source=EvidenceSource.MODEL_INFERENCE, source_version="v1", data={"confidence": 0.8})
    log.append(AuditEventType.SYSTEM_HEALTH, "Camera OK", timestamp=104.0, source=SYS, source_version="v1")
    return summary


def test_export_json_structure(db):
    _stored_run(db)
    export = build_export(db, "run-test")
    assert export is not None
    for key in ("disclaimer", "run", "config_hash", "config", "events", "snapshots", "chain_verification",
                "limitations", "schema_version"):
        assert key in export
    assert export["disclaimer"] == DISCLAIMER
    assert export["config"]["config_version"] == "demo-1"
    # The run never ended (no signed manifest): intact chain, but never reported "ok" (DECISIONS #30).
    assert export["chain_verification"]["status"] == "unverified_tail"
    assert export["chain_verification"]["ok"] is None and not export["chain_verification"]["problems"]
    assert export["chain_verification"]["event_count"] == 5
    assert export["run"]["chain_valid"] is None
    assert export["snapshots"][0]["jpeg_url"].endswith("snap-1.jpg")
    json.dumps(export)  # serialisable


def test_export_unknown_run_returns_none(db):
    assert build_export(db, "nope") is None


def test_html_report_contents(db):
    _stored_run(db)
    html = render_html_report(build_export(db, "run-test"))
    assert html.startswith("<!DOCTYPE html>")
    assert DISCLAIMER in html
    for label in ("SIMULATED_GROUND_TRUTH", "OPERATOR_CONFIRMED", "MODEL_INFERENCE", "SYSTEM_HEALTH"):
        assert label in html
    assert 'class="override"' in html
    assert "VERIFIED" in html
    assert "Gate G1 open" in html
    assert "&lt;b&gt;" in html and "<b>" not in html  # escaped operator input
    assert "http://" not in html and "https://" not in html and "<script" not in html  # self-contained
    for section in ("Run summary", "Decision timeline", "Holds", "Operator actions", "Loose-article history",
                    "System health", "Audit chain verification", "Limitations"):
        assert section in html


def test_html_report_shows_failed_chain(db):
    _stored_run(db)
    ev = db.get_event_dicts("run-test")[2]
    ev["summary"] = "tampered"
    db._tamper_event_json("run-test", 3, json.dumps(ev))
    export = build_export(db, "run-test")
    assert export["chain_verification"] == {**export["chain_verification"], "ok": False, "first_bad_seq": 3}
    assert "FAILED" in render_html_report(export)
