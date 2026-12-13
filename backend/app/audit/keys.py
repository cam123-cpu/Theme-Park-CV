"""Audit key and external anchor log (ARCHITECTURE §9, DECISIONS #22).

The audit chain is keyed: ``hash = HMAC-SHA256(key, prev_hash + canonical_json(body))``.
The key lives in a file *outside* the SQLite database:

* ``CTD_AUDIT_KEY_PATH`` if set, else ``<db parent>/keys/audit.key`` (created on first use
  with 32 random bytes, best-effort owner-only permissions). An in-memory database
  (``:memory:``, tests) gets an ephemeral per-process key unless the env var is set.
* ``key_id`` = first 16 hex characters of ``sha256(key)``; every keyed event records it.

Signed run manifests, run-start records and retention tombstones are appended, one JSON
line each, to the anchor log: ``CTD_AUDIT_ANCHOR_PATH`` if set, else
``<keys dir>/audit-anchors.jsonl``. Each line carries ``mac`` = HMAC-SHA256 over the
canonical JSON of the line without ``mac``.

Threat model (be honest): someone with write access to the database but *not* to the key
file cannot edit, insert, reorder or truncate events, or edit the run summary, config or
snapshots of an ended run, without verification failing. Someone who can also read the key
file can forge everything; the anchor log then still detects deletion only if it is kept on
storage the attacker cannot rewrite (for example an append-only or remote log).
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import secrets
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

KEY_BYTES = 32
KEY_FILE_NAME = "audit.key"
ANCHOR_FILE_NAME = "audit-anchors.jsonl"
KEYS_DIR_NAME = "keys"
ANCHOR_VERSION = 1


def canonical_json(obj: Any) -> str:
    """The single canonical form used for every audit hash/MAC (see ARCHITECTURE §9)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class AuditKey:
    secret: bytes

    @property
    def key_id(self) -> str:
        return hashlib.sha256(self.secret).hexdigest()[:16]

    def mac(self, message: str) -> str:
        return hmac.new(self.secret, message.encode("utf-8"), hashlib.sha256).hexdigest()

    def sign(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        body = {k: v for k, v in entry.items() if k != "mac"}
        body["key_id"] = self.key_id
        return {**body, "mac": self.mac(canonical_json(body))}

    def check(self, entry: Mapping[str, Any]) -> bool:
        body = {k: v for k, v in entry.items() if k != "mac"}
        mac = entry.get("mac")
        if not isinstance(mac, str):
            return False
        try:
            return hmac.compare_digest(self.mac(canonical_json(body)), mac)
        except (TypeError, ValueError):
            return False

    def __repr__(self) -> str:  # never print the secret
        return f"AuditKey(key_id={self.key_id!r})"


# Process keyring: keys loaded/created in this process, by key_id. ``verify_chain`` uses it when
# no key is passed explicitly (the runtime verifying its own in-memory chain). Verification of
# stored runs always passes the key explicitly, so a deleted key file is reported as missing.
_KEYRING: dict[str, AuditKey] = {}


def register_key(key: AuditKey) -> AuditKey:
    _KEYRING[key.key_id] = key
    return key


def keyring_lookup(key_id: str | None) -> AuditKey | None:
    return _KEYRING.get(key_id) if key_id else None


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name)
    return Path(raw) if raw and raw.strip() else None


def default_key_path(db_path: str | None) -> Path | None:
    env = _env_path("CTD_AUDIT_KEY_PATH")
    if env is not None:
        return env
    if not db_path or db_path == ":memory:":
        return None
    return Path(db_path).resolve().parent / KEYS_DIR_NAME / KEY_FILE_NAME


def default_anchor_path(db_path: str | None) -> Path | None:
    env = _env_path("CTD_AUDIT_ANCHOR_PATH")
    if env is not None:
        return env
    key_path = default_key_path(db_path)
    if key_path is None:
        return None
    return key_path.parent / ANCHOR_FILE_NAME


def _restrict(path: Path, mode: int) -> None:
    """Best-effort owner-only permissions (POSIX modes; on Windows only read-only is honoured)."""
    with contextlib.suppress(OSError):
        os.chmod(path, mode)


def read_key(path: Path | None) -> AuditKey | None:
    """Load a key without creating one (verification). ``None`` if missing or unreadable."""
    if path is None:
        return None
    try:
        secret = path.read_bytes()
    except OSError:
        return None
    if len(secret) < KEY_BYTES:
        return None
    return register_key(AuditKey(secret))


def load_or_create_key(path: Path | None) -> AuditKey:
    """Load the key at ``path`` or create it (32 random bytes). ``None`` path -> ephemeral key."""
    if path is None:
        return register_key(AuditKey(secrets.token_bytes(KEY_BYTES)))
    existing = read_key(path)
    if existing is not None:
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    _restrict(path.parent, 0o700)
    secret = secrets.token_bytes(KEY_BYTES)
    try:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    except FileExistsError:  # created concurrently
        key = read_key(path)
        if key is None:
            raise
        return key
    with os.fdopen(fd, "wb") as fh:
        fh.write(secret)
        fh.flush()
        os.fsync(fh.fileno())
    _restrict(path, 0o600)
    return register_key(AuditKey(secret))


class AnchorLog:
    """Append-only JSONL file (or an in-memory list when ``path`` is None)."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lines: list[str] = []
        self._lock = threading.Lock()

    def append(self, entry: Mapping[str, Any]) -> None:
        line = canonical_json(dict(entry))
        with self._lock:
            if self.path is None:
                self._lines.append(line)
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")
                fh.flush()
                with contextlib.suppress(OSError):
                    os.fsync(fh.fileno())

    def lines(self) -> list[str]:
        with self._lock:
            if self.path is None:
                return list(self._lines)
            try:
                text = self.path.read_text(encoding="utf-8")
            except FileNotFoundError:
                return []
        return [ln for ln in text.splitlines() if ln.strip()]

    def exists(self) -> bool:
        return self.path is None or self.path.exists()


def parse_anchor_lines(lines: list[str], key: AuditKey | None) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse anchor lines strictly. Returns (entries, problems); each entry gets ``_mac_ok``.

    ``_mac_ok`` is True/False when the key is available and matches the entry's key_id,
    else None (cannot be checked).
    """
    from .events import DuplicateKeyError, loads_strict

    entries: list[dict[str, Any]] = []
    problems: list[str] = []
    for n, line in enumerate(lines, 1):
        try:
            obj = loads_strict(line)
        except (ValueError, DuplicateKeyError) as e:
            problems.append(f"Anchor log line {n} is not valid JSON ({e}).")
            continue
        if not isinstance(obj, dict):
            problems.append(f"Anchor log line {n} is not a JSON object.")
            continue
        mac_ok: bool | None = None
        if key is not None and obj.get("key_id") == key.key_id:
            mac_ok = key.check(obj)
            if not mac_ok:
                problems.append(f"Anchor log line {n} ({obj.get('kind')} {obj.get('run_id')}) has an invalid MAC.")
        entries.append({**obj, "_line": n, "_mac_ok": mac_ok})
    return entries, problems


def strip_private(entry: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if entry is None:
        return None
    return {k: v for k, v in entry.items() if not k.startswith("_")}
