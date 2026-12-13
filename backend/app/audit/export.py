"""Audit export: JSON bundle for a run (events, config, snapshot index, chain verification)."""

from __future__ import annotations

import time
from typing import Any

from app.domain.models import SCHEMA_VERSION, RunSummary
from app.storage.db import Database

from .events import verify_chain

DISCLAIMER = "Decision-support prototype. Simulated interlock. Not a certified safety system."

LIMITATIONS = [
    "The dispatch interlock is simulated; this software never controls a real ride.",
    "A human operator stays in control and must confirm every dispatch.",
    "Simulator evidence (SIMULATED_GROUND_TRUTH) is generated, not observed by a camera.",
    "Video mode has no trained restraint classifier: restraint checks report UNKNOWN and the station "
    "normally holds.",
    "Model confidences are not calibrated against real station footage.",
    "No facial recognition is performed; faces are blurred in video mode.",
    "The hash chain detects edits to stored events; it does not prove the clock or source were honest.",
]


def chain_report(events: list[dict[str, Any]]) -> dict[str, Any]:
    ok, bad = verify_chain(events)
    return {
        "ok": ok,
        "first_bad_seq": bad,
        "event_count": len(events),
        "algorithm": "sha256(prev_hash + canonical_json(event_without_hash)), genesis prev_hash = 64 x '0'",
        "last_hash": events[-1]["hash"] if events else None,
    }


def build_export(db: Database, run_id: str, summary: RunSummary | None = None) -> dict[str, Any] | None:
    summary = summary or db.get_run(run_id)
    if summary is None:
        return None
    events = db.get_event_dicts(run_id)
    chain = chain_report(events)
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
        "config": db.get_run_config(run_id),
        "events": events,
        "snapshots": snapshots,
        "chain_verification": chain,
        "limitations": LIMITATIONS,
    }
