"""Keyed hash-chained audit log (ARCHITECTURE §9).

Keyed format (current): ``hash = HMAC-SHA256(key, prev_hash + canonical_json(body))`` where
``body`` is the event without ``hash`` and the event records ``key_id`` (first 16 hex of
``sha256(key)``). The key lives in a file outside the database (``app.audit.keys``).

Legacy format (read-only, labelled "legacy unkeyed"): ``hash = sha256(prev_hash +
canonical_json(body))`` for events without ``key_id``. Verification also accepts the older
``ensure_ascii=False`` encoding for legacy events only.

The first keyed event of a run links to ``prev_hash = HMAC(key, "genesis|" + run_id)`` (binds
the chain to its run); legacy chains start at ``prev_hash = "0" * 64``. Every event must carry
the ``run_id`` of the run being verified. Canonical JSON is Python's
``json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`` over
the event in JSON mode (enums as their string values). The optional integrity fields
``key_id``, ``snapshot_sha256`` and ``jpeg_sha256`` are left out of the body when ``None`` so
legacy events hash exactly as they were written.

Event bodies are sanitized *before* hashing and storing, identically: non-finite floats
become ``null`` and lone UTF-16 surrogates are replaced. Stored event JSON is parsed with
duplicate-key rejection (``loads_strict``); a row with a duplicate key fails verification.
Timestamps must be non-decreasing along the chain (``AuditLog.append`` clamps a
backwards clock and records the original value in ``data.timestamp_clamped_from``).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from app.domain.models import AuditEvent, AuditEventType, EvidenceSource

from .keys import AuditKey, keyring_lookup
from .keys import canonical_json as canonical_json

GENESIS_HASH = "0" * 64
OPTIONAL_FIELDS = ("key_id", "snapshot_sha256", "jpeg_sha256")
KEYED_ALGORITHM = (
    "HMAC-SHA256(key, prev_hash + canonical_json(event_without_hash)); key_id = sha256(key)[:16 hex]; "
    "genesis prev_hash = HMAC-SHA256(key, 'genesis|' + run_id)"
)
LEGACY_ALGORITHM = "legacy unkeyed: sha256(prev_hash + canonical_json(event_without_hash)), genesis prev_hash = 64 x '0'"
DEFAULT_MAX_IN_MEMORY = 10_000

log = logging.getLogger(__name__)

AuditListener = Callable[[AuditEvent], None]
SnapshotHasher = Callable[[str], "tuple[str | None, str | None] | None"]

_USE_KEYRING: Any = object()


class DuplicateKeyError(ValueError):
    pass


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise DuplicateKeyError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def loads_strict(text: str | bytes) -> Any:
    """``json.loads`` that rejects duplicate object keys and NaN/Infinity literals."""
    return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)


def _legacy_canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _clean_str(s: str) -> str:
    try:
        s.encode("utf-8")
        return s
    except UnicodeEncodeError:  # lone surrogates cannot be stored as UTF-8
        return s.encode("utf-8", "replace").decode("utf-8")


def sanitize(value: Any) -> Any:
    """Make a JSON-mode value hash/store-stable: non-finite floats -> None, surrogates replaced."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return _clean_str(value)
    if isinstance(value, dict):
        return {_clean_str(str(k)): sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    return value


def _event_dict(event: AuditEvent | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(event, AuditEvent):
        return event.model_dump(mode="json")
    return dict(event)


def hash_body(event: Mapping[str, Any]) -> dict[str, Any]:
    """The hashed body: everything but ``hash``; optional integrity fields omitted when None."""
    return {k: v for k, v in event.items() if k != "hash" and not (k in OPTIONAL_FIELDS and v is None)}


def compute_hash(prev_hash: str, event_without_hash: Mapping[str, Any]) -> str:
    """Legacy unkeyed hash (kept for reading old runs and for tests)."""
    return hashlib.sha256((prev_hash + canonical_json(hash_body(event_without_hash))).encode("utf-8")).hexdigest()


def compute_keyed_hash(key: AuditKey, prev_hash: str, event_without_hash: Mapping[str, Any]) -> str:
    return key.mac(prev_hash + canonical_json(hash_body(event_without_hash)))


def _legacy_matches(prev_hash: str, ev: Mapping[str, Any]) -> bool:
    expected = ev.get("hash")
    try:
        if compute_hash(prev_hash, ev) == expected:
            return True
        legacy = hashlib.sha256((prev_hash + _legacy_canonical_json(hash_body(ev))).encode("utf-8")).hexdigest()
        return legacy == expected
    except (ValueError, TypeError):  # NaN/Infinity or non-JSON content can never match
        return False


def _keyed_matches(key: AuditKey, prev_hash: str, ev: Mapping[str, Any]) -> bool:
    expected = ev.get("hash")
    if not isinstance(expected, str):
        return False
    try:
        return hmac.compare_digest(compute_keyed_hash(key, prev_hash, ev), expected)
    except (ValueError, TypeError):
        return False


@dataclass
class ChainCheck:
    """Result of checking one ordered event list.

    ``fmt``: ``keyed`` | ``legacy_unkeyed`` | ``disabled`` (no hashes at all) | ``mixed`` | ``empty``.
    ``key_status``: ``ok`` | ``missing`` | ``mismatch`` | ``n/a``.
    ``macs_checked`` is False when keyed MACs could not be checked (key missing/mismatch).
    """

    fmt: str = "empty"
    key_id: str | None = None
    key_status: str = "n/a"
    problems: list[str] = field(default_factory=list)
    first_bad_seq: int | None = None
    macs_checked: bool = True

    def bad(self, seq: int | None, msg: str) -> None:
        self.problems.append(msg)
        if self.first_bad_seq is None:
            self.first_bad_seq = seq

    @property
    def structurally_ok(self) -> bool:
        return not self.problems


def _int_seq(ev: Mapping[str, Any]) -> int | None:
    seq = ev.get("seq")
    return seq if isinstance(seq, int) and not isinstance(seq, bool) else None


def check_chain(
    events: Iterable[AuditEvent | Mapping[str, Any]],
    key: AuditKey | None | Any = _USE_KEYRING,
    run_id: str | None = None,
) -> ChainCheck:
    """Check links, seq continuity, timestamps, run_id and hashes/MACs. Never consults run config.

    ``run_id``: the run being verified (default: the first event's run_id). Every event must
    carry it, and a keyed chain must start at ``key.genesis(run_id)``.
    """
    evs = [_event_dict(e) for e in events]
    res = ChainCheck()
    if not evs:
        return res
    if run_id is None:
        first = evs[0].get("run_id")
        run_id = first if isinstance(first, str) else None
    key_ids = {e.get("key_id") for e in evs}
    hashed = [bool(e.get("hash")) for e in evs]
    if key_ids == {None}:
        res.fmt = "legacy_unkeyed" if all(hashed) else ("disabled" if not any(hashed) else "mixed")
    elif None in key_ids or len(key_ids) > 1:
        res.fmt = "mixed"
    else:
        res.fmt = "keyed"
        res.key_id = next(iter(key_ids))
        if key is _USE_KEYRING:
            key = keyring_lookup(res.key_id)
        if key is None:
            res.key_status, res.macs_checked = "missing", False
        elif key.key_id != res.key_id:
            res.key_status, res.macs_checked = "mismatch", False
        else:
            res.key_status = "ok"
    if res.fmt == "mixed":
        res.bad(_int_seq(evs[0]), "Mixed chain formats (keyed/unkeyed/unhashed events in one run).")
    foreign = next((e for e in evs if e.get("run_id") != run_id), None)
    if foreign is not None:
        res.bad(_int_seq(foreign), f"Event seq {foreign.get('seq')!r} belongs to run {foreign.get('run_id')!r}, "
                                   f"not {run_id!r} (events moved between runs).")
    if res.fmt == "keyed":
        if res.macs_checked and isinstance(run_id, str):
            prev_hash = key.genesis(run_id)  # type: ignore[union-attr]
        else:
            prev_hash = str(evs[0].get("prev_hash"))  # cannot recompute without the key / run id
    else:
        prev_hash = GENESIS_HASH
    prev_seq: int | None = None
    prev_ts: float | None = None
    for ev in evs:
        seq_or_none = _int_seq(ev)
        if seq_or_none is None:
            res.bad(None, f"Event has a non-integer seq ({ev.get('seq')!r}).")
            break
        seq = seq_or_none
        if prev_seq is None and seq != 1:
            res.bad(seq, f"Chain starts at seq {seq}, not 1 (events missing from the start).")
            break
        if prev_seq is not None and seq != prev_seq + 1:
            res.bad(seq, f"Hash chain broken at seq {seq} (sequence jumps from {prev_seq}).")
            break
        ts = ev.get("timestamp")
        if not isinstance(ts, (int, float)) or isinstance(ts, bool) or not math.isfinite(float(ts)):
            res.bad(seq, f"Event seq {seq} has an invalid timestamp.")
            break
        if prev_ts is not None and float(ts) < prev_ts:
            res.bad(seq, f"Timestamp goes backwards at seq {seq} ({ts} < {prev_ts}).")
            break
        if res.fmt != "disabled":
            if ev.get("prev_hash") != prev_hash:
                if prev_seq is None and res.fmt == "keyed" and ev.get("prev_hash") == GENESIS_HASH:
                    res.bad(seq, "Keyed chain starts at the unbound all-zero genesis instead of "
                                 "HMAC(key, 'genesis|' + run_id) (rewritten, or written before genesis binding).")
                else:
                    res.bad(seq, f"Hash chain broken at seq {seq} (prev_hash does not link).")
                break
            if res.fmt == "keyed":
                if res.macs_checked and not _keyed_matches(key, prev_hash, ev):  # type: ignore[arg-type]
                    res.bad(seq, f"Hash chain broken at seq {seq} (HMAC mismatch).")
                    break
            elif res.fmt == "legacy_unkeyed" and not _legacy_matches(prev_hash, ev):
                res.bad(seq, f"Hash chain broken at seq {seq}.")
                break
            prev_hash = str(ev.get("hash"))
        prev_seq = seq
        prev_ts = float(ts)
    return res


def verify_chain(
    events: Iterable[AuditEvent | Mapping[str, Any]],
    key: AuditKey | None | Any = _USE_KEYRING,
    run_id: str | None = None,
) -> tuple[bool, int | None]:
    """Verify an ordered event list. Returns (ok, first_bad_seq).

    Keyed chains need the key (explicit, or from the process keyring when omitted); a keyed
    chain whose key is unavailable is never reported ok.
    """
    evs = [_event_dict(e) for e in events]
    res = check_chain(evs, key, run_id)
    if res.problems:
        return False, res.first_bad_seq
    if res.fmt == "keyed" and not res.macs_checked:
        return False, _int_seq(evs[0])
    if res.fmt == "disabled":
        return False, _int_seq(evs[0])
    return True, None


def _jsonable(value: Any) -> Any:
    """Round-trip through JSON so stored data hashes identically after reload."""
    return sanitize(json.loads(json.dumps(sanitize(value), default=_default)))


def _default(o: Any) -> Any:
    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json")
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)


class AuditLog:
    """Append-only, hash-chained event log for one run.

    ``key``: the audit key (keyed HMAC chain). ``None`` writes the legacy unkeyed format
    (library/tests only; the runtime always passes a key).
    ``snapshot_hashes``: resolves a cited ``snapshot_id`` to (sha256 of snapshot JSON,
    sha256 of JPEG) so evidence is content-bound into the event.

    Only the newest ``max_in_memory`` events are kept in memory (``events``); ``len()``,
    ``last_seq`` and ``last_hash`` cover the whole run. Verification of a stored run reads
    the database.

    Listeners are called synchronously after each append (persistence, websocket fan-out).
    A failing listener never breaks the chain; errors are swallowed after the event is built.
    """

    def __init__(
        self,
        run_id: str,
        config_hash: str,
        listeners: Iterable[AuditListener] = (),
        hash_chain: bool = True,
        key: AuditKey | None = None,
        snapshot_hashes: SnapshotHasher | None = None,
        max_in_memory: int = DEFAULT_MAX_IN_MEMORY,
    ) -> None:
        self.run_id = run_id
        self.config_hash = config_hash
        self.hash_chain = hash_chain
        self.key = key
        self._snapshot_hashes = snapshot_hashes
        self._events: deque[AuditEvent] = deque(maxlen=max(1, max_in_memory))
        self._count = 0
        self._last_seq = 0
        genesis = key.genesis(run_id) if (key is not None and hash_chain) else GENESIS_HASH
        self._last_hash = genesis
        self._last_ts: float | None = None
        # prev_hash of the oldest retained event (window start for ``verify``).
        self._window_prev_hash = genesis
        self._listeners: list[AuditListener] = list(listeners)

    @property
    def events(self) -> list[AuditEvent]:
        """The newest retained events (all of them unless the run exceeded ``max_in_memory``)."""
        return list(self._events)

    @property
    def last_seq(self) -> int:
        return self._last_seq

    @property
    def last_hash(self) -> str:
        return self._last_hash

    def add_listener(self, listener: AuditListener) -> None:
        self._listeners.append(listener)

    def __len__(self) -> int:
        return self._count

    def verify(self) -> bool:
        """Re-verify the retained in-memory window, starting from its recorded prev_hash."""
        if not self.hash_chain:
            return False
        prev_hash, prev_seq, prev_ts = self._window_prev_hash, None, None
        for e in self._events:
            ev = e.model_dump(mode="json")
            if prev_seq is not None and ev["seq"] != prev_seq + 1:
                return False
            if prev_ts is not None and ev["timestamp"] < prev_ts:
                return False
            if ev["prev_hash"] != prev_hash:
                return False
            if self.key is not None:
                if not _keyed_matches(self.key, prev_hash, ev):
                    return False
            elif not _legacy_matches(prev_hash, ev):
                return False
            prev_hash, prev_seq, prev_ts = ev["hash"], ev["seq"], ev["timestamp"]
        return True

    def append(
        self,
        event_type: AuditEventType,
        summary: str,
        *,
        timestamp: float,
        source: EvidenceSource,
        source_version: str,
        frame_id: int | None = None,
        data: Mapping[str, Any] | None = None,
        snapshot_id: str | None = None,
    ) -> AuditEvent:
        prev_hash = self.last_hash
        ts = float(timestamp)
        if not math.isfinite(ts):
            raise ValueError("audit event timestamp must be finite")
        payload = dict(data or {})
        if self._last_ts is not None and ts < self._last_ts:
            payload["timestamp_clamped_from"] = ts  # clock went backwards: keep the chain monotonic
            ts = self._last_ts
        snap_sha: str | None = None
        jpeg_sha: str | None = None
        if snapshot_id and self._snapshot_hashes is not None:
            try:
                hashes = self._snapshot_hashes(snapshot_id)
            except Exception:  # never let evidence lookup break the audit chain
                log.exception("snapshot hash lookup failed for %s", snapshot_id)
                hashes = None
            if hashes:
                snap_sha, jpeg_sha = hashes
        keyed = self.hash_chain and self.key is not None
        body: dict[str, Any] = {
            "seq": self.last_seq + 1,
            "run_id": self.run_id,
            "timestamp": ts,
            "frame_id": frame_id,
            "event_type": event_type.value,
            "source": source.value,
            "summary": summary,
            "data": _jsonable(payload),
            "source_version": source_version,
            "config_hash": self.config_hash,
            "snapshot_id": snapshot_id,
            "prev_hash": prev_hash,
            "key_id": self.key.key_id if keyed else None,  # type: ignore[union-attr]
            "snapshot_sha256": snap_sha,
            "jpeg_sha256": jpeg_sha,
        }
        body = sanitize(body)
        if not self.hash_chain:
            digest = ""
        elif self.key is not None:
            digest = compute_keyed_hash(self.key, prev_hash, body)
        else:
            digest = compute_hash(prev_hash, body)
        event = AuditEvent.model_validate({**body, "hash": digest})
        if len(self._events) == self._events.maxlen:
            self._window_prev_hash = self._events[0].hash  # the evicted event's hash links the next one
        self._events.append(event)
        self._count += 1
        self._last_seq = event.seq
        self._last_hash = event.hash
        self._last_ts = ts
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception:  # listeners must not break the audit chain
                log.exception("audit listener failed for seq %s", event.seq)
        return event
