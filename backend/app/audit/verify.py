"""Offline verifier for an exported audit bundle.

Usage (from ``backend/``)::

    python -m app.audit.verify <run-audit.json> [--key PATH] [--json]

Recomputes the keyed hash chain, the signed run manifest and run-start record, the config
hash, snapshot index hashes, and the summary-vs-events consistency. The bundle's own
``chain_verification`` block is ignored. The key defaults to ``CTD_AUDIT_KEY_PATH`` or
``<repo>/data/keys/audit.key``; it is never created. Without the key a keyed bundle is
reported "unverifiable (key missing)", never ok.

Exit codes: 0 verified, 1 failed, 2 not verifiable (key missing, legacy unkeyed, hashing
disabled), 3 unreadable input.

What this cannot do: prove anything against someone who holds the key, or check snapshot
*content* (the bundle carries snapshot hashes, not the snapshots themselves).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import verification
from .events import DuplicateKeyError, loads_strict
from .keys import AuditKey, default_key_path, read_key
from .manifest import config_sha256


def default_key() -> Path | None:
    from app.storage.db import default_db_path

    return default_key_path(default_db_path())


def verify_export(bundle: dict[str, Any], key: AuditKey | None) -> dict[str, Any]:
    """Verify a parsed export bundle. Ignores ``bundle['chain_verification']``."""
    events = bundle.get("events")
    if not isinstance(events, list) or not all(isinstance(e, dict) for e in events):
        return {"ok": False, "status": "failed", "message": "FAILED: bundle has no event list.",
                "problems": ["Bundle has no event list."], "warnings": []}
    run = bundle.get("run") if isinstance(bundle.get("run"), dict) else {}
    manifest = bundle.get("manifest") if isinstance(bundle.get("manifest"), dict) else None
    run_started = bundle.get("run_started_anchor") if isinstance(bundle.get("run_started_anchor"), dict) else None

    def mac_ok(entry: dict[str, Any] | None) -> bool | None:
        if entry is None or key is None or entry.get("key_id") != key.key_id:
            return None
        return key.check(entry)

    summary = dict(run)
    summary["events"] = None  # rewritten at export time; bound via manifest.event_count instead
    snapshots = bundle.get("snapshots") if isinstance(bundle.get("snapshots"), list) else None
    report = verification.verify(verification.Inputs(
        events=events,
        key=key,
        parse_problems=[],
        summary=summary,
        config_sha256=config_sha256(bundle.get("config")) if "config" in bundle else None,
        manifest=manifest,
        manifest_mac_ok=mac_ok(manifest),
        run_started=run_started,
        run_started_mac_ok=mac_ok(run_started),
        snapshot_index=snapshots,
        ended=run.get("ended_at") is not None,
        live=False,
        expected_last_seq=manifest.get("last_seq") if manifest else None,
        expected_last_hash=manifest.get("last_hash") if manifest else None,
    ))
    if bundle.get("chain_verification") is not None:
        report["warnings"].append("Embedded chain_verification block ignored (informational only).")
    if manifest is not None and manifest.get("key_id") and key is None:
        report["warnings"].append("Manifest MAC not checked: key missing.")
    return report


def _exit_code(report: dict[str, Any]) -> int:
    if report.get("ok") is True and report.get("status") == "ok":
        return 0
    if report.get("ok") is False:
        return 1
    return 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.audit.verify", description=__doc__.split("\n\n")[0])
    ap.add_argument("export", type=Path, help="exported <run>-audit.json")
    ap.add_argument("--key", type=Path, default=None, help="audit key file (default: CTD_AUDIT_KEY_PATH or "
                                                           "data/keys/audit.key)")
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = ap.parse_args(argv)
    try:
        bundle = loads_strict(args.export.read_bytes())
    except DuplicateKeyError as e:
        print(f"FAILED: export file has a {e} (ambiguous content).")
        return 1
    except (OSError, ValueError) as e:
        print(f"Cannot read {args.export}: {e}", file=sys.stderr)
        return 3
    if not isinstance(bundle, dict):
        print("FAILED: export file is not a JSON object.")
        return 1
    key_path = args.key if args.key is not None else default_key()
    key = read_key(key_path)
    report = verify_export(bundle, key)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=True))
    else:
        print(f"{report['status'].upper()}: {report.get('message', '')}")
        print(f"  events: {report.get('event_count')}  chain: {report.get('chain_format')}  "
              f"key: {report.get('key_status')}  manifest: {report.get('manifest_status')}")
        for p in report.get("problems", []):
            print(f"  problem: {p}")
        for w in report.get("warnings", []):
            print(f"  warning: {w}")
    return _exit_code(report)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
