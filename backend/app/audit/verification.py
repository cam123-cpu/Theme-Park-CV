"""Audit verification core, shared by the server (``export.verify_run``) and the offline
verifier (``python -m app.audit.verify``).

Nothing here trusts stored configuration: the chain format is decided by what the events
carry (``key_id`` / ``hash``) and by the signed run-start anchor, never by
``audit.hash_chain`` in ``config_json``.

Statuses: ``ok`` (keyed chain, MACs checked, everything consistent), ``failed``,
``unverifiable`` (keyed chain but the key is missing or different: "unverifiable (key
missing)"), ``legacy_unkeyed`` (pre-key chain: internally consistent, but anyone with
database write access could have recomputed it), ``disabled`` (no hashes were written,
``audit.hash_chain: false``, confirmed by the signed run-start record).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .events import KEYED_ALGORITHM, LEGACY_ALGORITHM, DuplicateKeyError, check_chain, loads_strict
from .keys import AuditKey
from .manifest import SUMMARY_FIELDS

CANONICAL_FORM = (
    "Python json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False) over the "
    "event in JSON mode without 'hash'; key_id/snapshot_sha256/jpeg_sha256 omitted when null. "
    "Floats use Python repr (e.g. 1.0, 1e+16, -0.0). RFC 8785 (JCS) is future work."
)
SNAPSHOT_PRUNE_KEY = "snapshot_prune"


def gaps(events: list[dict[str, Any]], cap: int = 50) -> list[int]:
    missing: list[int] = []
    expected = 1
    for ev in events:
        try:
            seq = int(ev.get("seq", -1))
        except (TypeError, ValueError):
            continue
        while expected < seq and len(missing) < cap:
            missing.append(expected)
            expected += 1
        expected = max(expected, seq + 1)
    return missing


def parse_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[tuple[int, str]]]:
    """Strictly parse stored rows; cross-check the seq/timestamp/event_type columns."""
    events: list[dict[str, Any]] = []
    problems: list[tuple[int, str]] = []
    for r in rows:
        seq = int(r["seq"])
        try:
            ev = loads_strict(r["json"])
        except DuplicateKeyError as e:
            problems.append((seq, f"Event seq {seq}: stored JSON has a {e} (ambiguous content)."))
            ev = None
        except ValueError as e:
            problems.append((seq, f"Event seq {seq}: stored JSON is invalid ({e})."))
            ev = None
        if not isinstance(ev, dict):
            if ev is not None:
                problems.append((seq, f"Event seq {seq}: stored JSON is not an object."))
            events.append({"seq": seq, "hash": None, "prev_hash": None, "timestamp": r["timestamp"],
                           "event_type": r["event_type"], "_unparsable": True})
            continue
        if ev.get("seq") != seq or ev.get("event_type") != r["event_type"] or ev.get("timestamp") != r["timestamp"]:
            problems.append((seq, f"Event seq {seq}: indexed columns (seq/timestamp/event_type) differ from its JSON."))
        events.append(ev)
    return events, problems


def derive_facts(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Holds, dispatches and final state as recorded by the (chained) events."""
    holds = 0
    dispatches = 0
    final_state: str | None = None
    run_ended: dict[str, Any] | None = None
    for e in events:
        t = e.get("event_type")
        d = e.get("data") if isinstance(e.get("data"), dict) else {}
        if t == "STATE_TRANSITION":
            to = d.get("to")
            if isinstance(to, str):
                final_state = to
            if to == "HOLD":
                holds += 1
        elif t == "DISPATCH":
            dispatches += 1
        elif t == "RUN_ENDED":
            run_ended = d
    return {"holds": holds, "dispatches": dispatches, "final_state": final_state, "run_ended": run_ended}


def _pruned_snapshots(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for e in events:
        d = e.get("data") if isinstance(e.get("data"), dict) else {}
        for item in d.get(SNAPSHOT_PRUNE_KEY) or []:
            if isinstance(item, dict) and item.get("snapshot_id"):
                out[str(item["snapshot_id"])] = item
    return out


def _num_eq(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)
    return a == b


@dataclass
class Inputs:
    events: list[dict[str, Any]]
    key: AuditKey | None
    parse_problems: list[tuple[int, str]]
    summary: Mapping[str, Any] | None = None  # the stored run summary (unbound unless the manifest binds it)
    config_sha256: str | None = None  # recomputed from the stored/exported config
    manifest: Mapping[str, Any] | None = None  # authoritative copy (anchor log / export)
    manifest_mac_ok: bool | None = None
    db_manifest: Mapping[str, Any] | None = None  # copy stored in the runs table, if any
    run_started: Mapping[str, Any] | None = None
    run_started_mac_ok: bool | None = None
    snapshots: list[dict[str, Any]] | None = None  # recomputed digests; None = content unavailable
    snapshot_index: list[dict[str, Any]] | None = None  # export index (offline: hashes, no content)
    ended: bool = False
    live: bool = False
    expected_last_seq: int | None = None
    expected_last_hash: str | None = None
    in_anchor_log: bool | None = None  # None = anchor log not consulted


def verify(inp: Inputs) -> dict[str, Any]:
    events = inp.events
    problems: list[str] = []
    warnings: list[str] = []
    first_bad: int | None = None

    def bad(seq: int | None, msg: str) -> None:
        nonlocal first_bad
        problems.append(msg)
        if first_bad is None and seq is not None:
            first_bad = seq

    for seq, msg in inp.parse_problems:
        bad(seq, msg)
    chain = check_chain([e for e in events if not e.get("_unparsable")] if inp.parse_problems else events, inp.key)
    for msg in chain.problems:
        bad(chain.first_bad_seq, msg)
    fmt = chain.fmt
    last_seq = int(events[-1].get("seq", 0)) if events else 0
    last_hash = events[-1].get("hash") if events else None

    # -- signed run-start record: format downgrade / key substitution / config binding -------
    rs = inp.run_started
    if rs is not None:
        if inp.run_started_mac_ok is False:
            bad(None, "Run-start anchor record has an invalid MAC.")
        expected_fmt = "keyed" if rs.get("hash_chain", True) else "disabled"
        if fmt not in ("empty", expected_fmt):
            bad(1, f"Chain format is {fmt!r} but the signed run-start record says {expected_fmt!r} "
                   "(downgraded or rewritten chain).")
        if fmt == "keyed" and chain.key_id != rs.get("key_id"):
            bad(1, "Events carry a different key_id than the signed run-start record.")
        if inp.config_sha256 is not None and rs.get("config_sha256") != inp.config_sha256:
            bad(None, "Stored config does not match the config hash in the signed run-start record.")
        if inp.summary is not None and not _num_eq(rs.get("started_at"), inp.summary.get("started_at")):
            bad(None, "Run start time differs from the signed run-start record.")
    elif inp.in_anchor_log is False:
        warnings.append("Run is not recorded in the audit anchor log.")

    # -- tail anchor / truncation -----------------------------------------------------------
    if inp.expected_last_seq is not None:
        if last_seq < inp.expected_last_seq:
            bad(last_seq + 1, f"Events missing from the end: stored log stops at seq {last_seq}, "
                              f"the run recorded seq {inp.expected_last_seq}.")
        else:
            anchor = next((e for e in events if e.get("seq") == inp.expected_last_seq), None)
            if inp.expected_last_hash and anchor is not None and anchor.get("hash") != inp.expected_last_hash:
                bad(inp.expected_last_seq, f"Event seq {inp.expected_last_seq} does not match the recorded tail hash.")
            if not inp.live and last_seq > inp.expected_last_seq:
                bad(inp.expected_last_seq + 1, f"Events after the recorded end of the run (seq > {inp.expected_last_seq}).")
    if inp.ended and (not events or events[-1].get("event_type") != "RUN_ENDED"):
        bad(last_seq + 1, "Run has ended but the stored log does not end with RUN_ENDED.")
    if inp.ended and inp.summary is not None and inp.summary.get("events") is not None \
            and inp.summary.get("events") != len(events):
        bad(last_seq + 1, f"Run summary recorded {inp.summary.get('events')} events; {len(events)} are stored.")
    g = gaps(events)
    if g and not any("broken" in p for p in problems):
        bad(g[0], f"Missing seqs: {g}")

    # -- config binding (CONFIG_LOADED carries sha256 of the exact stored config text) ------
    cfg_ev = next((e for e in events if e.get("event_type") == "CONFIG_LOADED"), None)
    cfg_bound = cfg_ev is not None and isinstance(cfg_ev.get("data"), dict) and "config_json_sha256" in cfg_ev["data"]
    if cfg_bound and inp.config_sha256 is not None and cfg_ev["data"]["config_json_sha256"] != inp.config_sha256:  # type: ignore[index]
        bad(cfg_ev.get("seq"), "Stored config does not match the config hash recorded in CONFIG_LOADED.")  # type: ignore[union-attr]
    if not cfg_bound and fmt == "keyed" and inp.manifest is None and rs is None:
        warnings.append("Config is not bound to this run (no CONFIG_LOADED config hash, manifest or anchor).")

    # -- manifest -----------------------------------------------------------------------------
    man = inp.manifest
    manifest_status = "absent"
    if man is not None:
        manifest_status = "present"
        if inp.manifest_mac_ok is False:
            bad(None, "Run manifest has an invalid MAC.")
            manifest_status = "invalid"
        elif inp.manifest_mac_ok is None:
            manifest_status = "unchecked (key unavailable)"
        else:
            manifest_status = "valid"
        if man.get("run_id") not in (None, (inp.summary or {}).get("run_id", man.get("run_id"))):
            bad(None, "Manifest belongs to a different run.")
        if man.get("event_count") != len(events):
            bad(last_seq + 1, f"Manifest records {man.get('event_count')} events; {len(events)} are present.")
        if man.get("last_seq") != last_seq or (man.get("last_hash") or None) != (last_hash or None):
            bad(min(last_seq, int(man.get("last_seq") or 0)) + 1 if man.get("last_seq") != last_seq else last_seq,
                f"Manifest end of chain (seq {man.get('last_seq')}) does not match the stored chain (seq {last_seq}).")
        if inp.config_sha256 is not None and man.get("config_sha256") != inp.config_sha256:
            bad(None, "Stored config does not match the config hash in the run manifest.")
        if inp.summary is not None:
            bound = man.get("summary") if isinstance(man.get("summary"), dict) else {}
            diffs = [k for k in SUMMARY_FIELDS if k in bound and not _num_eq(bound.get(k), inp.summary.get(k))]
            if diffs:
                bad(None, f"Run summary differs from the signed manifest: {', '.join(diffs)}.")
        man_snaps = {str(s.get("snapshot_id")): s for s in man.get("snapshots") or [] if isinstance(s, dict)}
        if inp.snapshots is not None:
            actual = {str(s["snapshot_id"]): s for s in inp.snapshots}
            for sid in sorted(set(man_snaps) - set(actual)):
                bad(None, f"Snapshot {sid} listed in the manifest is missing.")
            for sid in sorted(set(actual) - set(man_snaps)):
                bad(None, f"Snapshot {sid} is not listed in the manifest (added after the run ended).")
            for sid in sorted(set(actual) & set(man_snaps)):
                a, m = actual[sid], man_snaps[sid]
                if a.get("sha256") != m.get("sha256") or a.get("jpeg_sha256") != m.get("jpeg_sha256"):
                    bad(None, f"Snapshot {sid} content differs from the manifest.")
        if inp.snapshot_index is not None:
            idx = {str(s.get("snapshot_id")): s for s in inp.snapshot_index if isinstance(s, dict)}
            if set(idx) != set(man_snaps):
                bad(None, "Snapshot index does not match the manifest's snapshot list.")
            for sid in set(idx) & set(man_snaps):
                if "sha256" in idx[sid] and (idx[sid].get("sha256") != man_snaps[sid].get("sha256")
                                             or idx[sid].get("jpeg_sha256") != man_snaps[sid].get("jpeg_sha256")):
                    bad(None, f"Snapshot index hash for {sid} differs from the manifest.")
        flags = man.get("unsafe_config_flags")
        if flags:
            warnings.append(f"Unsafe configuration flags at run end: {', '.join(str(f) for f in flags)}.")
    if inp.db_manifest is not None and man is not None:
        a = {k: v for k, v in inp.db_manifest.items() if not str(k).startswith("_")}
        b = {k: v for k, v in man.items() if not str(k).startswith("_")}
        if a != b:
            bad(None, "Manifest stored in the database differs from the anchor log copy.")
    if inp.db_manifest is not None and man is None and inp.in_anchor_log is not None:
        bad(None, "Database holds a run manifest that is missing from the anchor log.")
    if man is None and fmt in ("keyed", "disabled") and not inp.live:
        if inp.ended:
            bad(None, "Run has ended but no signed manifest exists.")
        elif rs is not None or fmt == "keyed":
            warnings.append("No manifest — run did not end cleanly (crashed, or still running elsewhere); "
                            "truncation of its newest events cannot be ruled out.")

    # -- snapshots cited by events -----------------------------------------------------------
    pruned = _pruned_snapshots(events)
    actual_map = {str(s["snapshot_id"]): s for s in inp.snapshots} if inp.snapshots is not None else None
    idx_map = ({str(s.get("snapshot_id")): s for s in inp.snapshot_index if isinstance(s, dict)}
               if inp.snapshot_index is not None else None)
    unbound = 0
    for e in events:
        sid = e.get("snapshot_id")
        if not sid:
            continue
        seq = e.get("seq")
        have = actual_map if actual_map is not None else idx_map
        if have is None:
            continue
        cur = have.get(str(sid))
        if cur is None:
            p = pruned.get(str(sid))
            if p is None:
                bad(seq, f"Snapshot {sid} cited at seq {seq} is missing.")
            elif e.get("snapshot_sha256") and p.get("sha256") != e.get("snapshot_sha256"):
                bad(seq, f"Snapshot {sid} was pruned with a different hash than the one cited at seq {seq}.")
            continue
        if e.get("snapshot_sha256") is None:
            unbound += 1
            continue
        if "sha256" in cur and cur.get("sha256") != e.get("snapshot_sha256"):
            bad(seq, f"Snapshot {sid} cited at seq {seq} has been changed (JSON hash mismatch).")
        if "jpeg_sha256" in cur and cur.get("jpeg_sha256") != e.get("jpeg_sha256"):
            bad(seq, f"Snapshot {sid} cited at seq {seq} has a changed, added or removed JPEG.")
    if unbound and fmt == "keyed":
        warnings.append(f"{unbound} snapshot citation(s) carry no content hash (snapshot stored after the event).")

    # -- summary vs events --------------------------------------------------------------------
    facts = derive_facts(events)
    if inp.summary is not None and events:
        s = inp.summary
        for k in ("holds", "dispatches"):
            if s.get(k) is not None and s.get(k) != facts[k]:
                bad(None, f"Run summary says {k}={s.get(k)} but the audit events record {facts[k]}.")
        if facts["final_state"] is not None and s.get("final_state") not in (None, facts["final_state"]):
            if inp.ended:
                warnings.append(f"Run summary final state {s.get('final_state')} differs from the last audited "
                                f"transition ({facts['final_state']}).")
        ended_data = facts["run_ended"]
        if ended_data:
            for k in ("frames", "dispatches", "holds"):
                if k in ended_data and s.get(k) is not None and ended_data[k] != s.get(k):
                    bad(None, f"Run summary {k}={s.get(k)} differs from the RUN_ENDED event ({ended_data[k]}).")

    # -- status -------------------------------------------------------------------------------
    if problems:
        status, ok = "failed", False
        message = f"FAILED: {problems[0]}"
    elif fmt == "disabled":
        status, ok = "disabled", None
        message = "Not verified: hash chaining was disabled for this run (audit.hash_chain = false)."
        problems_out = ["Hash chaining is disabled in this configuration (audit.hash_chain = false)."]
    elif fmt == "keyed" and chain.key_status != "ok":
        status, ok = "unverifiable", None
        message = f"unverifiable (key {chain.key_status})"
    elif fmt == "keyed" and man is not None and inp.manifest_mac_ok is None:
        status, ok = "unverifiable", None
        message = "unverifiable (manifest key unavailable)"
    elif fmt == "legacy_unkeyed":
        status, ok = "legacy_unkeyed", True
        message = ("Legacy unkeyed chain: internally consistent, but anyone with database write access could "
                   "have recomputed it.")
        warnings.append(message)
    else:
        status, ok = "ok", True
        message = f"Verified: {len(events)} events, keyed hash chain intact" + (
            ", manifest valid." if man is not None else ".")
    if status != "disabled":
        problems_out = problems
    return {
        "ok": ok,
        "status": status,
        "message": message,
        "first_bad_seq": first_bad if problems else None,
        "problems": problems_out,
        "warnings": warnings,
        "event_count": len(events),
        "algorithm": LEGACY_ALGORITHM if fmt == "legacy_unkeyed" else KEYED_ALGORITHM,
        "canonical_form": CANONICAL_FORM,
        "chain_format": fmt,
        "key_id": chain.key_id,
        "key_status": chain.key_status,
        "manifest_status": manifest_status,
        "last_hash": last_hash,
        "expected_last_seq": inp.expected_last_seq,
        "gaps": g,
        "derived": {k: v for k, v in facts.items() if k != "run_ended"},
    }
