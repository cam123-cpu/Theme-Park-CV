"""Audit export: JSON bundle for a run (events, config, snapshot index, signed manifest).

``chain_verification`` in the bundle is informational; ``../.venv/bin/python -m app.audit.verify``
recomputes everything from the events, manifest and key, and ignores it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from app.domain.models import SCHEMA_VERSION, RunSummary
from app.storage.db import Database

from . import verification
from .anchors import AnchorIndex, build_index
from .events import KEYED_ALGORITHM, loads_strict
from .keys import AuditKey, keyring_lookup, retired_key_ids, sha256_hex, strip_private
from .manifest import unsafe_flags

log = logging.getLogger(__name__)
DEEP_DEFAULT_LIMIT = 50
DEEP_MAX_LIMIT = 500

DISCLAIMER = "Decision-support prototype. Simulated interlock. Not a certified safety system."

ALGORITHM = KEYED_ALGORITHM
CHAIN_VERIFICATION_NOTE = (
    "Informational only, recomputed by verifier: the server computed this block when the file was "
    "exported. Do not trust it; run `../.venv/bin/python -m app.audit.verify <export.json> --key <audit.key>`."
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


@dataclass
class VerifyContext:
    """Parsed once per request and shared by every run checked in it (``integrity_report``)."""

    key: AuditKey | None
    index: AnchorIndex
    keyed_era_start: float | None


def verify_context(db: Database) -> VerifyContext:
    key = db.verification_key()
    # The number before the log: the live loop adds a line every few seconds. The other way round, a line added in
    # between looked as if somebody had cut the end of the log off.
    head = db.anchor_head()
    index = build_index(
        db.anchor_log.lines(), key, db_head=head, file_present=db.anchor_log.exists(),
        anchor_required=db.anchor_required(),
    )
    era = db.keyed_era_start()
    for ra in index.runs.values():  # a valid keyed run-start record also opens the keyed era
        rs = ra.run_started
        if rs is not None and rs.get("hash_chain", True) and isinstance(rs.get("started_at"), (int, float)):
            t = float(rs["started_at"])
            era = t if era is None else min(era, t)
    return VerifyContext(key=key, index=index, keyed_era_start=era)


def _anchor_records(
    index: AnchorIndex, run_id: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    """(run_started, manifest, tombstone) for one run: MAC-verified records only."""
    ra = index.run(run_id)
    return ra.run_started, ra.manifest, ra.tombstone


def _failed(msg: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "status": "failed", "message": f"FAILED: {msg}", "problems": [msg], "warnings": [],
            "event_count": extra.pop("event_count", 0), "first_bad_seq": None, "gaps": [], **extra}


def _missing_run_report(run_id: str, tombstone: dict[str, Any] | None, problems: list[str]) -> dict[str, Any]:
    base: dict[str, Any] = {"event_count": 0, "first_bad_seq": None, "gaps": [], "warnings": []}
    if tombstone is not None and not problems:
        return {**base, "ok": None, "status": "deleted", "problems": [],
                "message": f"Run {run_id} was deleted ({tombstone.get('reason')}); a signed tombstone records it.",
                "tombstone": strip_private(tombstone)}
    msg = (f"Run {run_id} is recorded in the audit anchor log but missing from the database "
           "(no valid signed tombstone)." if tombstone is None else
           f"Run {run_id} has a signed tombstone, but its anchor records are inconsistent.")
    return {**base, "ok": False, "status": "failed", "problems": [msg, *problems], "message": f"FAILED: {msg}"}


def verify_run(
    db: Database,
    run_id: str,
    summary: RunSummary | None = None,
    live: LiveTail | None = None,
    ctx: VerifyContext | None = None,
) -> dict[str, Any] | None:
    """Verify a stored run against its chain, the external audit key and the anchor log.

    Returns None only for a run that neither the database nor the anchor log knows. Never
    raises: an unreadable row makes this run ``failed`` (``unparsable``), nothing else.
    """
    try:
        # The log before the database: a line of the log may only speak of events that this look can see.
        ctx = ctx or verify_context(db)
        with db.one_moment() as now:
            return _verify_run(now, run_id, summary, live, ctx)
    except Exception as e:  # per-run isolation: one bad row must not break the endpoint
        log.exception("verification of run %s failed", run_id)
        return _failed(f"Run {run_id} could not be verified ({type(e).__name__}: {str(e)[:200]}).",
                       reason="unparsable")


def _verify_run(
    db: Database, run_id: str, summary: RunSummary | None, live: LiveTail | None, ctx: VerifyContext
) -> dict[str, Any] | None:
    key, index = ctx.key, ctx.index
    ra = index.run(run_id)
    if summary is None:
        try:
            summary = db.get_run(run_id)
        except Exception as e:
            return _failed(f"Run {run_id}: the stored run summary is unparsable ({type(e).__name__}).",
                           reason="unparsable")
    if summary is None:
        if not ra.anchored and ra.tombstone is None and not ra.problems and not ra.foreign:
            return None
        return _missing_run_report(run_id, ra.tombstone, [*index.problems, *ra.problems_for(None, None)])
    events, parse_problems = verification.parse_rows(db.get_event_rows(run_id))
    chain_key_id = next((e.get("key_id") for e in events if isinstance(e.get("key_id"), str)), None)
    cfg_text = db.get_config_json_text(run_id)
    db_manifest: dict[str, Any] | None = None
    raw_manifest = db.get_manifest(run_id)
    if raw_manifest:
        try:
            parsed = loads_strict(raw_manifest)
            db_manifest = parsed if isinstance(parsed, dict) else None
            if db_manifest is None:
                parse_problems.append((0, "Stored run manifest is not a JSON object."))
        except (ValueError, RecursionError) as e:
            parse_problems.append((0, f"Stored run manifest is not valid JSON ({e})."))
    if live is not None:
        exp_seq, exp_hash = live.last_seq, live.last_hash
    else:
        exp_seq, exp_hash = db.get_run_tail(run_id)
    anchor_problems = [*index.problems, *ra.problems_for(chain_key_id, key.key_id if key else None)]
    report = verification.verify(verification.Inputs(
        events=events,
        key=key,
        parse_problems=parse_problems,
        summary=summary.model_dump(mode="json"),
        config_sha256=sha256_hex(cfg_text) if cfg_text is not None else None,
        manifest=strip_private(ra.manifest),
        manifest_mac_ok=True if ra.manifest is not None else None,
        db_manifest=db_manifest,
        run_started=strip_private(ra.run_started),
        run_started_mac_ok=True if ra.run_started is not None else None,
        snapshots=db.snapshot_digests(run_id),
        ended=summary.ended_at is not None and live is None,
        live=live is not None,
        expected_last_seq=exp_seq,
        expected_last_hash=exp_hash or None,
        in_anchor_log=ra.anchored if key is not None else None,
        run_id=run_id,
        checkpoint=strip_private(ra.checkpoint),
        anchor_problems=anchor_problems,
        anchor_warnings=list(ra.warnings),
        legacy_forbidden=ctx.keyed_era_start is not None and float(summary.started_at) >= ctx.keyed_era_start,
    ))
    if ra.tombstone is not None:
        report["warnings"].append("A tombstone for this run exists in the anchor log, but the run is still stored.")
    return report


def integrity_report(
    db: Database,
    active_run_id: str | None = None,
    deep: bool = False,
    limit: int = DEEP_DEFAULT_LIMIT,
    offset: int = 0,
) -> dict[str, Any]:
    """Anchor log vs database: runs deleted without a valid tombstone, runs without a manifest,
    runs the anchor log has never seen, forged/unverifiable anchor lines, a missing or truncated
    anchor log, runs that cannot be verified with the current key. ``deep`` also verifies the
    stored runs, ``limit`` at a time starting at ``offset`` (oldest first)."""
    ctx = verify_context(db)
    key, index = ctx.key, ctx.index
    anchor_problems = index.all_problems
    if key is None and (index.entries or db.anchor_required()):
        anchor_problems.append("The audit key is missing: no anchor record or keyed run can be verified.")
    db_ids = db.list_run_ids()
    db_set = set(db_ids)
    discrepancies: list[dict[str, Any]] = []
    for rid, ra in index.runs.items():
        if not (ra.anchored or ra.tombstone is not None):
            continue  # only forged/unverifiable lines name this run: already in anchor_problems
        if rid not in db_set:
            if ra.tombstone is None:
                discrepancies.append({"run_id": rid, "kind": "missing_from_db",
                                      "message": "Run is in the anchor log but missing from the database, "
                                                 "and no valid signed tombstone records its deletion."})
            continue
        if ra.tombstone is not None:
            discrepancies.append({"run_id": rid, "kind": "tombstoned_but_present",
                                  "message": "A tombstone exists but the run is still stored."})
        if ra.manifest is None and rid != active_run_id:
            discrepancies.append({"run_id": rid, "kind": "no_manifest",
                                  "message": "No valid signed manifest — run did not end cleanly."})
    kinds = db.run_chain_kinds()
    starts = db.run_start_times()
    unverifiable: list[str] = []
    retired_runs = 0
    legacy_runs = 0
    retired = retired_key_ids()
    for rid in db_ids:
        ra = index.run(rid)
        kid, hashed = kinds.get(rid, (None, False))
        if kid is not None and (key is None or kid != key.key_id):
            if kid in retired:
                retired_runs += 1
            else:
                unverifiable.append(rid)
            continue
        if kid is None and hashed:
            if ctx.keyed_era_start is not None and starts.get(rid, 0.0) >= ctx.keyed_era_start:
                discrepancies.append({"run_id": rid, "kind": "legacy_after_keyed_era",
                                      "message": "Unkeyed chain in a run that started after keyed chains were in "
                                                 "use (downgraded)."})
            else:
                legacy_runs += 1
        if not (ra.anchored or ra.tombstone is not None) and key is not None:
            discrepancies.append({"run_id": rid, "kind": "not_in_anchor_log",
                                  "message": "Run is not recorded in the anchor log (legacy run, or inserted "
                                             "directly into the database)."})
    runs: list[dict[str, Any]] = []
    candidates = [rid for rid in db_ids if rid != active_run_id]
    limit = max(1, min(int(limit), DEEP_MAX_LIMIT))
    offset = max(0, int(offset))
    page = candidates[offset:offset + limit] if deep else []
    for rid in page:
        rep = verify_run(db, rid, ctx=ctx) or {}
        runs.append({"run_id": rid, "ok": rep.get("ok"), "status": rep.get("status"),
                     "problems": rep.get("problems", [])})
        if rep.get("ok") is False:
            discrepancies.append({"run_id": rid, "kind": "verification_failed",
                                  "message": "; ".join(rep.get("problems", [])[:3])})
    return {
        "ok": not discrepancies and not anchor_problems and not unverifiable,
        "key_status": "present" if key is not None else "missing",
        "key_id": key.key_id if key is not None else None,
        "anchor_log_present": db.anchor_log.exists(),
        "anchor_entries": len(index.entries),
        "anchor_valid_entries": index.valid_entries,
        "anchor_head_seq": index.head_seq,
        "anchor_problems": anchor_problems,
        "discrepancies": discrepancies,
        "unverifiable_runs": len(unverifiable),
        "unverifiable_run_ids": unverifiable[:50],
        "retired_key_runs": retired_runs,
        "legacy_runs": legacy_runs,
        "runs": runs,
        "runs_total": len(candidates) if deep else None,
        "next_offset": (offset + limit if deep and offset + limit < len(candidates) else None),
        "note": "The anchor log detects deleted runs only while it is itself kept append-only; anyone who "
                "holds the audit key can forge records.",
    }


def build_export(
    db: Database, run_id: str, summary: RunSummary | None = None, live: LiveTail | None = None
) -> dict[str, Any] | None:
    ctx = verify_context(db)  # before the database, as in verify_run
    with db.one_moment() as now:  # so the events, the pictures and the verdict in the file belong together
        return _build_export(now, run_id, summary, live, ctx)


def _build_export(
    db: Database, run_id: str, summary: RunSummary | None, live: LiveTail | None, ctx: VerifyContext
) -> dict[str, Any] | None:
    summary = summary or db.get_run(run_id)
    if summary is None:
        return None
    events = db.get_event_dicts(run_id)
    config = db.get_run_config(run_id)
    chain = verify_run(db, run_id, summary, live, ctx=ctx) or chain_report(events)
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
    run_started, manifest, _tomb = _anchor_records(ctx.index, run_id)
    if manifest is None:  # not in the anchor log: export the DB copy; the offline verifier checks its MAC
        raw = db.get_manifest(run_id)
        if raw:
            try:
                manifest = loads_strict(raw)
            except (ValueError, RecursionError):
                manifest = None
            if not isinstance(manifest, dict):
                manifest = None
    flags = (manifest or {}).get("unsafe_config_flags")
    if flags is None:
        flags = unsafe_flags(config)
    return {
        "disclaimer": DISCLAIMER,
        "schema_version": SCHEMA_VERSION,
        "exported_at": time.time(),
        "run_id": run_id,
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
            "verify_with": "../.venv/bin/python -m app.audit.verify <export.json> --key <path to audit.key>  (from backend/); "
                           "exit 0 verified, 1 tampered, 2 not verifiable, 3 malformed input",
        },
        "chain_verification": {**chain, "note": CHAIN_VERIFICATION_NOTE},
        "limitations": limitations_for(config),
    }
