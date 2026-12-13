"""Signed anchor records: run start, periodic checkpoint, run manifest (at RUN_ENDED) and
retention tombstone.

All are HMAC-signed with the audit key and appended to the chained anchor log
(``AnchorLog.append_signed`` adds ``v``, ``seq``, ``prev_mac``, ``key_id`` and ``mac``); the
manifest is also stored in ``runs.manifest_json`` and included in exports.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from typing import Any

from .keys import ANCHOR_VERSION, sha256_hex

# Run-summary fields bound by the manifest (``events`` is bound as ``event_count``; the
# computed ``chain_valid`` is not bound).
SUMMARY_FIELDS = (
    "run_id",
    "mode",
    "scenario_id",
    "video_source",
    "started_at",
    "ended_at",
    "frames",
    "dispatches",
    "holds",
    "final_state",
    "config_hash",
    "source_version",
)


def config_json_text(config: Mapping[str, Any] | None) -> str:
    """The exact text stored in ``runs.config_json`` (and hashed as ``config_sha256``)."""
    return json.dumps(config, sort_keys=True)


def config_sha256(config: Mapping[str, Any] | None) -> str:
    return sha256_hex(config_json_text(config))


def unsafe_flags(config: Mapping[str, Any] | None) -> list[str] | None:
    """``app.config.loader.unsafe_config_flags`` for this config, if the loader provides it.

    Returns None when the helper is unavailable or fails (accepts a dict or a RideConfig).
    """
    try:
        from app.config import loader
    except Exception:  # pragma: no cover - import problems are reported elsewhere
        return None
    fn = getattr(loader, "unsafe_config_flags", None)
    if fn is None or config is None:
        return None
    for arg_factory in (lambda: config, lambda: loader.RideConfig.model_validate(config)):
        try:
            flags = fn(arg_factory())
        except Exception:
            continue
        if flags is None:
            return []
        if isinstance(flags, Mapping):
            return sorted(str(k) for k, v in flags.items() if v)
        return [str(f) for f in flags]
    return None


def bound_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {k: summary.get(k) for k in SUMMARY_FIELDS}


def run_started_record(
    run_id: str, started_at: float | None, config_sha: str, hash_chain: bool
) -> dict[str, Any]:
    return {
        "v": ANCHOR_VERSION,
        "kind": "run_started",
        "run_id": run_id,
        "started_at": started_at,
        "config_sha256": config_sha,
        "hash_chain": bool(hash_chain),
        "written_at": time.time(),
    }


def checkpoint_record(run_id: str, *, last_seq: int, last_hash: str) -> dict[str, Any]:
    """Pins (last_seq, last_hash) of a running chain: bounds undetectable truncation of a run
    that never writes a manifest (crash) to the events after the newest checkpoint."""
    return {
        "v": ANCHOR_VERSION,
        "kind": "checkpoint",
        "run_id": run_id,
        "last_seq": last_seq,
        "last_hash": last_hash,
        "written_at": time.time(),
    }


def manifest_record(
    summary: Mapping[str, Any],
    *,
    last_seq: int | None,
    last_hash: str | None,
    event_count: int,
    stored_event_count: int,
    config_sha: str,
    snapshots: list[dict[str, Any]],
    unsafe_config_flags: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "unsafe_config_flags": unsafe_config_flags,
        "v": ANCHOR_VERSION,
        "kind": "manifest",
        "run_id": summary.get("run_id"),
        "last_seq": last_seq,
        "last_hash": last_hash,
        "event_count": event_count,
        "stored_event_count": stored_event_count,
        "started_at": summary.get("started_at"),
        "ended_at": summary.get("ended_at"),
        "summary": bound_summary(summary),
        "config_sha256": config_sha,
        "snapshots": sorted(snapshots, key=lambda s: str(s.get("snapshot_id"))),
        "written_at": time.time(),
    }


def tombstone_record(
    run_id: str,
    *,
    reason: str,
    last_seq: int | None,
    last_hash: str | None,
    event_count: int,
    holds: int | None,
) -> dict[str, Any]:
    return {
        "v": ANCHOR_VERSION,
        "kind": "tombstone",
        "run_id": run_id,
        "reason": reason,
        "last_seq": last_seq,
        "last_hash": last_hash,
        "event_count": event_count,
        "holds": holds,
        "written_at": time.time(),
    }
