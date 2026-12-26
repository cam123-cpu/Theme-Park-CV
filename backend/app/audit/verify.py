"""Offline verifier for an exported audit bundle.

Usage (from ``backend/``)::

    ../.venv/bin/python -m app.audit.verify <run-audit.json> [--key PATH] [--json]

Recomputes the keyed hash chain (including the run-bound genesis), the signed run manifest
and run-start record, the config hash, snapshot index hashes, and the summary-vs-events
consistency. The bundle's own ``chain_verification`` block is ignored. The key defaults to
``CTD_AUDIT_KEY_PATH`` or ``<repo>/data/keys/audit.key``; it is never created.

Exit codes:

* 0 verified: keyed chain with valid MACs, every event belongs to the bundle's run, a
  MAC-valid run-start record and a MAC-valid manifest whose last_seq/last_hash match the
  end of the chain, consistent key_ids.
* 1 failed: something was changed, removed or forged (including a manifest or run-start
  record signed with a different key_id than the events).
* 2 not verifiable: key missing or different, no signed manifest (run crashed / never
  ended, or the manifest was stripped), no signed run-start record, legacy unkeyed chain,
  hashing disabled.
* 3 malformed input: unreadable, not JSON, too large (> 200 MB), too deeply nested, or not
  the expected bundle shape (for example a non-integer ``seq``).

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
from .keys import AuditKey, AuditKeyError, default_key_path, read_key_strict
from .manifest import config_sha256

MAX_BUNDLE_BYTES = 200 * 1024 * 1024
EXIT_OK, EXIT_FAILED, EXIT_UNVERIFIABLE, EXIT_MALFORMED = 0, 1, 2, 3


class MalformedBundle(ValueError):
    pass


def default_key() -> Path | None:
    from app.storage.db import default_db_path

    return default_key_path(default_db_path())


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _opt(v: Any, *types: type) -> bool:
    return v is None or isinstance(v, types)


def validate_bundle(bundle: Any) -> None:
    """Explicit shape checks; raises ``MalformedBundle`` naming the first offending field."""

    def need(cond: bool, what: str) -> None:
        if not cond:
            raise MalformedBundle(what)

    need(isinstance(bundle, dict), "bundle is not a JSON object")
    events = bundle.get("events")
    need(isinstance(events, list), "'events' is not a list")
    for i, e in enumerate(events):
        need(isinstance(e, dict), f"events[{i}] is not an object")
        need(_is_int(e.get("seq")), f"events[{i}].seq is not an integer")
        need(_is_num(e.get("timestamp")), f"events[{i}].timestamp is not a number")
        need(isinstance(e.get("run_id"), str), f"events[{i}].run_id is not a string")
        need(isinstance(e.get("event_type"), str), f"events[{i}].event_type is not a string")
        for k in ("hash", "prev_hash", "key_id", "snapshot_id", "snapshot_sha256", "jpeg_sha256", "summary"):
            need(_opt(e.get(k), str), f"events[{i}].{k} is not a string")
        need(_opt(e.get("data"), dict), f"events[{i}].data is not an object")
    run = bundle.get("run")
    need(isinstance(run, dict), "'run' is not an object")
    need(isinstance(run.get("run_id"), str), "run.run_id is not a string")
    for k in ("holds", "dispatches", "frames", "events"):
        need(_opt(run.get(k), int) and not isinstance(run.get(k), bool), f"run.{k} is not an integer")
    for k in ("started_at", "ended_at"):
        need(run.get(k) is None or _is_num(run.get(k)), f"run.{k} is not a number")
    need(_opt(bundle.get("config"), dict), "'config' is not an object")
    snaps = bundle.get("snapshots")
    need(_opt(snaps, list), "'snapshots' is not a list")
    for i, s in enumerate(snaps or []):
        need(isinstance(s, dict) and isinstance(s.get("snapshot_id"), str), f"snapshots[{i}] is malformed")
    man = bundle.get("manifest")
    need(_opt(man, dict), "'manifest' is not an object")
    if man is not None:
        need(_is_int(man.get("last_seq")), "manifest.last_seq is not an integer")
        need(_is_int(man.get("event_count")), "manifest.event_count is not an integer")
        need(_opt(man.get("last_hash"), str), "manifest.last_hash is not a string")
        need(isinstance(man.get("key_id"), str) and isinstance(man.get("mac"), str), "manifest is not signed")
        need(isinstance(man.get("run_id"), str), "manifest.run_id is not a string")
        need(isinstance(man.get("summary"), dict), "manifest.summary is not an object")
        need(isinstance(man.get("snapshots"), list) and all(isinstance(s, dict) for s in man["snapshots"]),
             "manifest.snapshots is not a list of objects")
        need(_opt(man.get("unsafe_config_flags"), list), "manifest.unsafe_config_flags is not a list")
    rs = bundle.get("run_started_anchor")
    need(_opt(rs, dict), "'run_started_anchor' is not an object")
    if rs is not None:
        need(isinstance(rs.get("key_id"), str) and isinstance(rs.get("mac"), str), "run_started_anchor is not signed")
        need(isinstance(rs.get("run_id"), str), "run_started_anchor.run_id is not a string")


def verify_export(bundle: dict[str, Any], key: AuditKey | None) -> dict[str, Any]:
    """Verify a parsed export bundle. Ignores ``bundle['chain_verification']``.

    Raises ``MalformedBundle`` for a bundle of the wrong shape.
    """
    validate_bundle(bundle)
    events: list[dict[str, Any]] = bundle["events"]
    run: dict[str, Any] = bundle["run"]
    run_id: str = run["run_id"]
    manifest = bundle.get("manifest")
    run_started = bundle.get("run_started_anchor")
    problems: list[str] = []
    if isinstance(bundle.get("run_id"), str) and bundle["run_id"] != run_id:
        problems.append("Bundle run_id differs from run.run_id.")
    chain_kid = next((e.get("key_id") for e in events if e.get("key_id")), None)
    for name, entry in (("Manifest", manifest), ("Run-start record", run_started)):
        if entry is not None and chain_kid is not None and entry.get("key_id") != chain_kid:
            problems.append(f"{name} is signed with key_id {entry.get('key_id')!r} but the events carry "
                            f"{chain_kid!r} (key_id mismatch).")

    def mac_ok(entry: dict[str, Any] | None) -> bool | None:
        if entry is None or key is None or entry.get("key_id") != key.key_id:
            return None
        return key.check(entry)

    m_ok, rs_ok = mac_ok(manifest), mac_ok(run_started)
    summary = dict(run)
    summary["events"] = None  # rewritten at export time; bound via manifest.event_count instead
    report = verification.verify(verification.Inputs(
        events=events,
        key=key,
        parse_problems=[],
        summary=summary,
        config_sha256=config_sha256(bundle.get("config")) if "config" in bundle else None,
        manifest=manifest,
        manifest_mac_ok=m_ok,
        run_started=run_started,
        run_started_mac_ok=rs_ok,
        snapshot_index=bundle.get("snapshots"),
        ended=run.get("ended_at") is not None,
        live=False,
        expected_last_seq=manifest.get("last_seq") if manifest else None,
        expected_last_hash=manifest.get("last_hash") if manifest else None,
        run_id=run_id,
        anchor_problems=problems,
        require_anchors=True,
    ))
    if bundle.get("chain_verification") is not None:
        report["warnings"].append("Embedded chain_verification block ignored (informational only).")
    if manifest is not None and key is None:
        report["warnings"].append("Manifest MAC not checked: key missing.")
    return report


def _exit_code(report: dict[str, Any]) -> int:
    if report.get("ok") is True and report.get("status") == "ok":
        return EXIT_OK
    if report.get("ok") is False:
        return EXIT_FAILED
    return EXIT_UNVERIFIABLE


def _load(path: Path) -> Any:
    size = path.stat().st_size
    if size > MAX_BUNDLE_BYTES:
        raise MalformedBundle(f"file is {size} bytes, above the {MAX_BUNDLE_BYTES} byte limit")
    return loads_strict(path.read_bytes())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="../.venv/bin/python -m app.audit.verify", description=__doc__.split("\n\n")[0])
    ap.add_argument("export", type=Path, help="exported <run>-audit.json")
    ap.add_argument("--key", type=Path, default=None, help="audit key file (default: CTD_AUDIT_KEY_PATH or "
                                                           "data/keys/audit.key)")
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = ap.parse_args(argv)
    try:
        bundle = _load(args.export)
    except DuplicateKeyError as e:
        print(f"FAILED: export file has a {e} (ambiguous content).")
        return EXIT_FAILED
    except (OSError, ValueError, RecursionError, MemoryError, UnicodeDecodeError) as e:
        print(f"MALFORMED: cannot read {args.export}: {type(e).__name__}: {str(e)[:300]}", file=sys.stderr)
        return EXIT_MALFORMED
    key_path = args.key if args.key is not None else default_key()
    try:
        key = read_key_strict(key_path)
    except AuditKeyError as e:
        print(f"UNVERIFIABLE: {e.message}")
        return EXIT_UNVERIFIABLE
    try:
        report = verify_export(bundle, key)
    except MalformedBundle as e:
        print(f"MALFORMED: {e}.")
        return EXIT_MALFORMED
    except (RecursionError, MemoryError, TypeError, ValueError, AttributeError, KeyError) as e:
        print(f"MALFORMED: the bundle could not be processed ({type(e).__name__}: {str(e)[:300]}).")
        return EXIT_MALFORMED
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
