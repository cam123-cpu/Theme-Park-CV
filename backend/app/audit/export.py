"""Audit export: JSON bundle for a run (events, config, snapshot index, signed manifest).

``chain_verification`` in the bundle is informational; ``python -m app.audit.verify``
recomputes everything from the events, manifest and key, and ignores it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from app.domain.models import SCHEMA_VERSION, RunSummary
from app.storage.db import Database

from . import verification
from .events import KEYED_ALGORITHM, loads_strict
from .keys import AuditKey, keyring_lookup, parse_anchor_lines, sha256_hex, strip_private
from .manifest import unsafe_flags

DISCLAIMER = "Decision-support prototype. Simulated interlock. Not a certified safety system."

ALGORITHM = KEYED_ALGORITHM
CHAIN_VERIFICATION_NOTE = (
    "Informational only, recomputed by verifier: the server computed this block when the file was "
    "exported. Do not trust it; run `python -m app.audit.verify <export.json> --key <audit.key>`."
)
OPERATOR_ID_LABEL = "operator id (client-asserted, unauthenticated)"

CONFIRMATION_REQUIRED_LINE = "A human operator stays in control and must confirm every dispatch."
CONFIRMATION_DISABLED_LINE = (
    "Operator confirmation was DISABLED in this configuration "
    "(station_policy.operator_confirmation_required = false): a CLEAR decision could reach READY "
    "without an operator confirming it."
)

_COMMON_LIMITATIONS = [
    "The dispatch interlock is simulated; this software never controls a real ride.",
    "Simulator evidence (SIMULATED_GROUND_TRUTH) is generated, not observed by a camera.",
    "Video mode has no trained restraint classifier: restraint checks report UNKNOWN and the station "
    "normally holds.",
    "Model confidences are not calibrated against real station footage.",
    "No real-world detection or decision accuracy has been measured.",
    "No facial recognition is performed. Faces are obscured by a head-region heuristic on detected persons "
    "when privacy.face_blur is enabled; faces of people the detector misses may not be obscured.",
    "Operator overrides replace vision evidence with a human assertion and are listed in the "
    "operator-actions section.",
    "Operator ids are client-asserted and unauthenticated (there is no login); they record what the "
    "client claimed, not who acted.",
    "The keyed hash chain and signed manifest detect edits by someone without the audit key; anyone who "
    "holds the key file can forge them. They do not prove the clock or source were honest.",
]

# Backwards-compatible default (confirmation required).
LIMITATIONS = [_COMMON_LIMITATIONS[0], CONFIRMATION_REQUIRED_LINE, *_COMMON_LIMITATIONS[1:]]


def confirmation_required(config: dict[str, Any] | None) -> bool:
    policy = (config or {}).get("station_policy") or {}
    return bool(policy.get("operator_confirmation_required", True))


def limitations_for(config: dict[str, Any] | None) -> list[str]:
    """Limitations text for one run; the confirmation statement follows the run's config."""
    if confirmation_required(config):
        return list(LIMITATIONS)
    # Prominent: first line of the list.
    return [CONFIRMATION_DISABLED_LINE, *_COMMON_LIMITATIONS]


def hash_chain_enabled(config: dict[str, Any] | None) -> bool:
    """What the stored config *claims*. Informational only: verification never uses it."""
    audit = (config or {}).get("audit") or {}
    return bool(audit.get("hash_chain", True))


@dataclass
class LiveTail:
    """The in-memory tail of an active run (authoritative over the stored DB anchor)."""

    last_seq: int
    last_hash: str


def chain_report(
    events: list[dict[str, Any]],
    *,
    hash_chain: bool = True,  # ignored: verification is decided by the events, never by config
    expected_last_seq: int | None = None,
    expected_last_hash: str | None = None,
    ended: bool = False,
    expected_count: int | None = None,
    live: bool = False,
) -> dict[str, Any]:
    """Verify an event list without database context (links, MACs, tail, run-end marker).

    Keyed chains use the process keyring. Prefer ``verify_run`` (stored runs) or
    ``app.audit.verify`` (exports), which also check the manifest and anchor log.
    """
    del hash_chain
    key = keyring_lookup(next((e.get("key_id") for e in events if e.get("key_id")), None))
    return verification.verify(verification.Inputs(
        events=events, key=key, parse_problems=[], ended=ended, live=live,
        summary={"events": expected_count} if expected_count is not None else None,
        expected_last_seq=expected_last_seq, expected_last_hash=expected_last_hash,
    ))


def _anchor_records(
    entries: list[dict[str, Any]], run_id: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    """(run_started, manifest, tombstone) for one run; entries with a valid MAC preferred."""

    def pick(kind: str, first: bool) -> dict[str, Any] | None:
        cands = [e for e in entries if e.get("run_id") == run_id and e.get("kind") == kind]
        good = [e for e in cands if e.get("_mac_ok") is not False] or cands
        if not good:
            return None
        return good[0] if first else good[-1]

    return pick("run_started", True), pick("manifest", False), pick("tombstone", False)


def _load_anchors(db: Database) -> tuple[AuditKey | None, list[dict[str, Any]], list[str]]:
    key = db.verification_key()
    entries, problems = parse_anchor_lines(db.anchor_log.lines(), key)
    return key, entries, problems


def _missing_run_report(run_id: str, tombstone: dict[str, Any] | None) -> dict[str, Any]:
    base: dict[str, Any] = {"event_count": 0, "first_bad_seq": None, "gaps": [], "warnings": []}
    if tombstone is not None:
        return {**base, "ok": None, "status": "deleted", "problems": [],
                "message": f"Run {run_id} was deleted ({tombstone.get('reason')}); a signed tombstone records it.",
                "tombstone": strip_private(tombstone)}
    msg = f"Run {run_id} is recorded in the audit anchor log but missing from the database (no tombstone)."
    return {**base, "ok": False, "status": "failed", "problems": [msg], "message": f"FAILED: {msg}"}


def verify_run(
    db: Database, run_id: str, summary: RunSummary | None = None, live: LiveTail | None = None
) -> dict[str, Any] | None:
    """Verify a stored run against its chain, the external audit key and the anchor log.

    Returns None only for a run that neither the database nor the anchor log knows.
    """
    key, entries, _ = _load_anchors(db)
    run_started, manifest, tombstone = _anchor_records(entries, run_id)
    summary = summary or db.get_run(run_id)
    if summary is None:
        if run_started is None and manifest is None and tombstone is None:
            return None
        return _missing_run_report(run_id, tombstone)
    events, parse_problems = verification.parse_rows(db.get_event_rows(run_id))
    cfg_text = db.get_config_json_text(run_id)
    db_manifest: dict[str, Any] | None = None
    raw_manifest = db.get_manifest(run_id)
    if raw_manifest:
        try:
            db_manifest = loads_strict(raw_manifest)
        except ValueError as e:
            parse_problems.append((0, f"Stored run manifest is not valid JSON ({e})."))
    if live is not None:
        exp_seq, exp_hash = live.last_seq, live.last_hash
    else:
        exp_seq, exp_hash = db.get_run_tail(run_id)
    report = verification.verify(verification.Inputs(
        events=events,
        key=key,
        parse_problems=parse_problems,
        summary=summary.model_dump(mode="json"),
        config_sha256=sha256_hex(cfg_text) if cfg_text is not None else None,
        manifest=strip_private(manifest),
        manifest_mac_ok=manifest.get("_mac_ok") if manifest else None,
        db_manifest=db_manifest,
        run_started=strip_private(run_started),
        run_started_mac_ok=run_started.get("_mac_ok") if run_started else None,
        snapshots=db.snapshot_digests(run_id),
        ended=summary.ended_at is not None and live is None,
        live=live is not None,
        expected_last_seq=exp_seq,
        expected_last_hash=exp_hash or None,
        in_anchor_log=run_started is not None or manifest is not None,
    ))
    if tombstone is not None:
        report["warnings"].append("A tombstone for this run exists in the anchor log, but the run is still stored.")
    return report


def integrity_report(db: Database, active_run_id: str | None = None, deep: bool = False) -> dict[str, Any]:
    """Anchor log vs database: runs deleted without a tombstone, runs without a manifest, runs
    the anchor log has never seen, anchor lines with bad MACs. ``deep`` also verifies each run."""
    key, entries, anchor_problems = _load_anchors(db)
    anchored: dict[str, dict[str, Any]] = {}
    for e in entries:
        rid = e.get("run_id")
        if isinstance(rid, str):
            anchored.setdefault(rid, {})[str(e.get("kind"))] = e
    db_ids = db.list_run_ids()
    db_set = set(db_ids)
    discrepancies: list[dict[str, Any]] = []
    for rid, kinds in anchored.items():
        if rid not in db_set:
            if "tombstone" not in kinds:
                discrepancies.append({"run_id": rid, "kind": "missing_from_db",
                                      "message": "Run is in the anchor log but missing from the database, "
                                                 "and no tombstone records its deletion."})
            continue
        if "tombstone" in kinds:
            discrepancies.append({"run_id": rid, "kind": "tombstoned_but_present",
                                  "message": "A tombstone exists but the run is still stored."})
        if "manifest" not in kinds and rid != active_run_id:
            discrepancies.append({"run_id": rid, "kind": "no_manifest",
                                  "message": "No manifest — run did not end cleanly."})
    for rid in db_ids:
        if rid not in anchored:
            discrepancies.append({"run_id": rid, "kind": "not_in_anchor_log",
                                  "message": "Run is not recorded in the anchor log (legacy run, or inserted "
                                             "directly into the database)."})
    runs: list[dict[str, Any]] = []
    if deep:
        for rid in db_ids:
            if rid == active_run_id:
                continue
            rep = verify_run(db, rid) or {}
            runs.append({"run_id": rid, "ok": rep.get("ok"), "status": rep.get("status"),
                         "problems": rep.get("problems", [])})
            if rep.get("ok") is False:
                discrepancies.append({"run_id": rid, "kind": "verification_failed",
                                      "message": "; ".join(rep.get("problems", [])[:3])})
    return {
        "ok": not discrepancies and not anchor_problems,
        "key_status": "present" if key is not None else "missing",
        "key_id": key.key_id if key is not None else None,
        "anchor_log_present": db.anchor_log.exists(),
        "anchor_entries": len(entries),
        "anchor_problems": anchor_problems,
        "discrepancies": discrepancies,
        "runs": runs,
        "note": "The anchor log detects deleted runs only while it is itself kept append-only; anyone who "
                "holds the audit key can forge records.",
    }


def build_export(
    db: Database, run_id: str, summary: RunSummary | None = None, live: LiveTail | None = None
) -> dict[str, Any] | None:
    summary = summary or db.get_run(run_id)
    if summary is None:
        return None
    events = db.get_event_dicts(run_id)
    config = db.get_run_config(run_id)
    chain = verify_run(db, run_id, summary, live) or chain_report(events)
    summary = summary.model_copy(update={"events": len(events), "chain_valid": chain["ok"]})
    digests = {d["snapshot_id"]: d for d in db.snapshot_digests(run_id)}
    snapshots = [
        {
            **s,
            "sha256": digests.get(s["snapshot_id"], {}).get("sha256"),
            "jpeg_sha256": digests.get(s["snapshot_id"], {}).get("jpeg_sha256"),
            "url": f"/api/runs/{run_id}/snapshots/{s['snapshot_id']}",
            "jpeg_url": f"/api/runs/{run_id}/snapshots/{s['snapshot_id']}.jpg" if s["has_jpeg"] else None,
        }
        for s in db.list_snapshots(run_id)
    ]
    key, entries, _ = _load_anchors(db)
    run_started, manifest, _tomb = _anchor_records(entries, run_id)
    if manifest is None:
        raw = db.get_manifest(run_id)
        if raw:
            try:
                manifest = loads_strict(raw)
            except ValueError:
                manifest = None
    flags = (manifest or {}).get("unsafe_config_flags")
    if flags is None:
        flags = unsafe_flags(config)
    return {
        "disclaimer": DISCLAIMER,
        "schema_version": SCHEMA_VERSION,
        "exported_at": time.time(),
        "run": summary.model_dump(mode="json"),
        "config_hash": summary.config_hash,
        "config": config,
        "operator_confirmation_required": confirmation_required(config),
        "unsafe_config_flags": flags,
        "field_notes": {"operator_id": OPERATOR_ID_LABEL},
        "events": events,
        "snapshots": snapshots,
        "manifest": strip_private(manifest),
        "run_started_anchor": strip_private(run_started),
        "integrity": {
            "algorithm": ALGORITHM,
            "canonical_form": verification.CANONICAL_FORM,
            "key_id": next((e.get("key_id") for e in events if e.get("key_id")), None),
            "verify_with": "python -m app.audit.verify <export.json> --key <path to audit.key>  (from backend/)",
        },
        "chain_verification": {**chain, "note": CHAIN_VERIFICATION_NOTE},
        "limitations": limitations_for(config),
    }
