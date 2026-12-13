"""Hash-chained audit log (ARCHITECTURE §9).

``hash = sha256(prev_hash + canonical_json(event_without_hash))`` with
``prev_hash = "0" * 64`` for the first event of a run. Canonical JSON uses
``sort_keys=True``, ``separators=(",", ":")``, ``ensure_ascii=True`` and
``allow_nan=False`` over the event dict in JSON mode (enums as their string values),
excluding the ``hash`` key.

Event bodies are sanitized *before* hashing and storing, identically: non-finite
floats (NaN, +/-Infinity) become ``null`` and lone UTF-16 surrogates in strings are
replaced, so what is hashed is exactly what is persisted and re-verified.
Verification also accepts the legacy ``ensure_ascii=False`` encoding so chains
written before this change still verify.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from app.domain.models import AuditEvent, AuditEventType, EvidenceSource

GENESIS_HASH = "0" * 64

log = logging.getLogger(__name__)

AuditListener = Callable[[AuditEvent], None]


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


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


def compute_hash(prev_hash: str, event_without_hash: Mapping[str, Any]) -> str:
    body = {k: v for k, v in event_without_hash.items() if k != "hash"}
    return hashlib.sha256((prev_hash + canonical_json(body)).encode("utf-8")).hexdigest()


def _hash_matches(prev_hash: str, ev: Mapping[str, Any]) -> bool:
    expected = ev.get("hash")
    try:
        if compute_hash(prev_hash, ev) == expected:
            return True
        body = {k: v for k, v in ev.items() if k != "hash"}
        legacy = hashlib.sha256((prev_hash + _legacy_canonical_json(body)).encode("utf-8")).hexdigest()
        return legacy == expected
    except (ValueError, TypeError):  # NaN/Infinity or non-JSON content can never match
        return False


def verify_chain(events: Iterable[AuditEvent | Mapping[str, Any]]) -> tuple[bool, int | None]:
    """Verify an ordered event list. Returns (ok, first_bad_seq)."""
    prev_hash = GENESIS_HASH
    prev_seq: int | None = None
    for raw in events:
        ev = _event_dict(raw)
        seq = int(ev.get("seq", -1))
        if prev_seq is not None and seq != prev_seq + 1:
            return False, seq
        if ev.get("prev_hash") != prev_hash:
            return False, seq
        if not _hash_matches(prev_hash, ev):
            return False, seq
        prev_hash = str(ev["hash"])
        prev_seq = seq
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

    Listeners are called synchronously after each append (persistence, websocket fan-out).
    A failing listener never breaks the chain; errors are swallowed after the event is built.
    """

    def __init__(
        self,
        run_id: str,
        config_hash: str,
        listeners: Iterable[AuditListener] = (),
        hash_chain: bool = True,
    ) -> None:
        self.run_id = run_id
        self.config_hash = config_hash
        self.hash_chain = hash_chain
        self._events: list[AuditEvent] = []
        self._listeners: list[AuditListener] = list(listeners)

    @property
    def events(self) -> list[AuditEvent]:
        return list(self._events)

    @property
    def last_seq(self) -> int:
        return self._events[-1].seq if self._events else 0

    @property
    def last_hash(self) -> str:
        return self._events[-1].hash if self._events else GENESIS_HASH

    def add_listener(self, listener: AuditListener) -> None:
        self._listeners.append(listener)

    def __len__(self) -> int:
        return len(self._events)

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
        body: dict[str, Any] = {
            "seq": self.last_seq + 1,
            "run_id": self.run_id,
            "timestamp": float(timestamp),
            "frame_id": frame_id,
            "event_type": event_type.value,
            "source": source.value,
            "summary": summary,
            "data": _jsonable(dict(data or {})),
            "source_version": source_version,
            "config_hash": self.config_hash,
            "snapshot_id": snapshot_id,
            "prev_hash": prev_hash,
        }
        body = sanitize(body)
        if not math.isfinite(body["timestamp"] if body["timestamp"] is not None else math.nan):
            raise ValueError("audit event timestamp must be finite")
        digest = compute_hash(prev_hash, body) if self.hash_chain else ""
        event = AuditEvent.model_validate({**body, "hash": digest})
        self._events.append(event)
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception:  # listeners must not break the audit chain
                log.exception("audit listener failed for seq %s", event.seq)
        return event
