"""Audit export: JSON bundle for a run (events, config, snapshot index, chain verification)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from app.domain.models import SCHEMA_VERSION, RunSummary
from app.storage.db import Database

from .events import verify_chain

DISCLAIMER = "Decision-support prototype. Simulated interlock. Not a certified safety system."

ALGORITHM = "sha256(prev_hash + canonical_json(event_without_hash)), genesis prev_hash = 64 x '0'"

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
    "The hash chain detects edits to stored events; it does not prove the clock or source were honest.",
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
    audit = (config or {}).get("audit") or {}
    return bool(audit.get("hash_chain", True))


@dataclass
class LiveTail:
    """The in-memory tail of an active run (authoritative over the periodic DB anchor)."""

    last_seq: int
    last_hash: str


def _gaps(events: list[dict[str, Any]], cap: int = 50) -> list[int]:
    missing: list[int] = []
    expected = 1
    for ev in events:
        seq = int(ev.get("seq", -1))
        while expected < seq and len(missing) < cap:
            missing.append(expected)
            expected += 1
        expected = max(expected, seq + 1)
    return missing


def chain_report(
    events: list[dict[str, Any]],
    *,
    hash_chain: bool = True,
    expected_last_seq: int | None = None,
    expected_last_hash: str | None = None,
    ended: bool = False,
    expected_count: int | None = None,
    live: bool = False,
) -> dict[str, Any]:
    """Verify links/hashes plus the tail anchor (truncation) and run-end marker.

    ``status`` is ``ok``, ``failed`` or ``disabled`` (audit.hash_chain = false: hashes were
    never computed, so there is nothing to verify; ``ok`` is then ``None``).
    """
    base: dict[str, Any] = {
        "event_count": len(events),
        "algorithm": ALGORITHM,
        "last_hash": events[-1]["hash"] if events else None,
        "expected_last_seq": expected_last_seq,
        "gaps": _gaps(events),
    }
    if not hash_chain:
        return {
            **base,
            "ok": None,
            "status": "disabled",
            "first_bad_seq": None,
            "problems": ["Hash chaining is disabled in this configuration (audit.hash_chain = false)."],
        }
    ok, bad = verify_chain(events)
    problems: list[str] = []
    if not ok:
        problems.append(f"Hash chain broken at seq {bad}.")
    last_seq = int(events[-1]["seq"]) if events else 0
    if expected_last_seq is not None:
        if last_seq < expected_last_seq:
            problems.append(
                f"Events missing from the end: stored log stops at seq {last_seq}, "
                f"the run recorded seq {expected_last_seq}."
            )
            bad = bad if bad is not None else last_seq + 1
        else:
            anchor = next((e for e in events if int(e.get("seq", -1)) == expected_last_seq), None)
            if expected_last_hash and anchor is not None and anchor.get("hash") != expected_last_hash:
                problems.append(f"Event seq {expected_last_seq} does not match the recorded tail hash.")
                bad = bad if bad is not None else expected_last_seq
            if not live and last_seq > expected_last_seq:
                problems.append(f"Events after the recorded end of the run (seq > {expected_last_seq}).")
                bad = bad if bad is not None else expected_last_seq + 1
    if ended:
        if not events or events[-1].get("event_type") != "RUN_ENDED":
            problems.append("Run has ended but the stored log does not end with RUN_ENDED.")
            bad = bad if bad is not None else last_seq + 1
        if expected_count is not None and expected_count != len(events):
            problems.append(f"Run summary recorded {expected_count} events; {len(events)} are stored.")
            bad = bad if bad is not None else last_seq + 1
    if base["gaps"] and not any("broken" in p for p in problems):
        problems.append(f"Missing seqs: {base['gaps']}")
    good = not problems
    return {**base, "ok": good, "status": "ok" if good else "failed", "first_bad_seq": None if good else bad,
            "problems": problems}


def verify_run(
    db: Database, run_id: str, summary: RunSummary | None = None, live: LiveTail | None = None
) -> dict[str, Any] | None:
    summary = summary or db.get_run(run_id)
    if summary is None:
        return None
    events = db.get_event_dicts(run_id)
    config = db.get_run_config(run_id)
    if live is not None:
        exp_seq, exp_hash = live.last_seq, live.last_hash
    else:
        exp_seq, exp_hash = db.get_run_tail(run_id)
    ended = summary.ended_at is not None and live is None
    return chain_report(
        events,
        hash_chain=hash_chain_enabled(config),
        expected_last_seq=exp_seq,
        expected_last_hash=exp_hash or None,
        ended=ended,
        expected_count=summary.events if ended else None,
        live=live is not None,
    )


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
    snapshots = [
        {
            **s,
            "url": f"/api/runs/{run_id}/snapshots/{s['snapshot_id']}",
            "jpeg_url": f"/api/runs/{run_id}/snapshots/{s['snapshot_id']}.jpg" if s["has_jpeg"] else None,
        }
        for s in db.list_snapshots(run_id)
    ]
    return {
        "disclaimer": DISCLAIMER,
        "schema_version": SCHEMA_VERSION,
        "exported_at": time.time(),
        "run": summary.model_dump(mode="json"),
        "config_hash": summary.config_hash,
        "config": config,
        "operator_confirmation_required": confirmation_required(config),
        "events": events,
        "snapshots": snapshots,
        "chain_verification": chain,
        "limitations": limitations_for(config),
    }
