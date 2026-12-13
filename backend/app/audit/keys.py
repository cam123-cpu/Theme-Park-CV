"""Audit key and external anchor log (ARCHITECTURE §9, DECISIONS #22 and the round-2 decision).

The audit chain is keyed: ``hash = HMAC-SHA256(key, prev_hash + canonical_json(body))``; the
first event of a run links to ``prev_hash = HMAC(key, "genesis|" + run_id)``.
The key lives in a file *outside* the SQLite database:

* ``CTD_AUDIT_KEY_PATH`` if set, else ``<db parent>/keys/audit.key``. It is created on first
  use (32 random bytes, written to a temp file and linked into place atomically, owner-only
  permissions best effort: ``chmod 600`` on POSIX, an ``icacls`` owner-only ACL on Windows).
  An in-memory database (``:memory:``, tests) gets an ephemeral per-process key unless the
  env var is set.
* ``key_id`` = first 16 hex characters of ``sha256(key)``; every keyed event records it.
* A missing key is never silently replaced once the database holds keyed runs or the anchor
  log holds records (``AuditKeyError``; recovery in docs/SAFETY_AND_LIMITATIONS.md).
  ``CTD_AUDIT_KEY_ID`` pins the expected key_id; ``CTD_AUDIT_RETIRED_KEYS`` lists key_ids of
  deliberately retired keys whose records are tolerated (not trusted).

Signed run-start records, periodic checkpoints, run manifests and retention tombstones are
appended, one JSON line each, to the anchor log: ``CTD_AUDIT_ANCHOR_PATH`` if set, else
``<keys dir>/audit-anchors.jsonl``. Each line (format v2) carries ``seq`` (1, 2, ...),
``prev_mac`` (the previous line's ``mac``; 64 x '0' for the first line), ``key_id`` and
``mac`` = HMAC-SHA256 over the canonical JSON of the line without ``mac``. Removing or
reordering lines breaks the seq/prev_mac chain; the database records the newest seq it
appended, so truncating the end of the log is detected by someone who cannot also rewrite
the database.

Threat model (be honest): someone with write access to the database but *not* to the key
file cannot edit, insert, reorder or truncate events, or edit the run summary, config or
snapshots of an ended run, without verification failing. Someone who can also read the key
file can forge everything; the anchor log then still detects deletion only if it is kept on
storage the attacker cannot rewrite (for example an append-only or remote log).
"""

from __future__ import annotations

import contextlib
import getpass
import hashlib
import hmac
import json
import logging
import os
import secrets
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.runtime.errors import RuntimeApiError

KEY_BYTES = 32
KEY_FILE_NAME = "audit.key"
ANCHOR_FILE_NAME = "audit-anchors.jsonl"
KEYS_DIR_NAME = "keys"
ANCHOR_VERSION = 2
ANCHOR_GENESIS = "0" * 64
KEY_READ_RETRIES = 5

log = logging.getLogger(__name__)


class AuditKeyError(RuntimeApiError):
    """The audit key cannot be used safely (short file, replaced key, pin mismatch)."""

    def __init__(self, message: str) -> None:
        super().__init__(503, "AUDIT_KEY_ERROR", message)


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

    def genesis(self, run_id: str) -> str:
        """``prev_hash`` of the first keyed event of ``run_id`` (binds the chain to its run)."""
        return self.mac("genesis|" + run_id)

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
        except (TypeError, ValueError, RecursionError):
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
    return _KEYRING.get(key_id) if isinstance(key_id, str) and key_id else None


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name)
    return Path(raw) if raw and raw.strip() else None


def retired_key_ids() -> frozenset[str]:
    """``CTD_AUDIT_RETIRED_KEYS``: comma/space separated key_ids of deliberately retired keys."""
    raw = os.environ.get("CTD_AUDIT_RETIRED_KEYS") or ""
    return frozenset(t.strip() for t in raw.replace(",", " ").split() if t.strip())


def pinned_key_id() -> str | None:
    raw = (os.environ.get("CTD_AUDIT_KEY_ID") or "").strip()
    return raw or None


def check_pin(key: AuditKey) -> AuditKey:
    pin = pinned_key_id()
    if pin is not None and key.key_id != pin:
        raise AuditKeyError(
            f"Audit key {key.key_id} does not match the pinned key_id CTD_AUDIT_KEY_ID={pin}: the key file "
            "was replaced. Restore the original key file, or update the pin if the change was deliberate."
        )
    return key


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
    """Best-effort owner-only permissions: POSIX mode bits; on Windows an icacls owner-only ACL."""
    with contextlib.suppress(OSError):
        os.chmod(path, mode)
    if sys.platform != "win32" or not path.is_file():
        return
    try:
        user = os.environ.get("USERNAME") or getpass.getuser()
        res = subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:F"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if res.returncode != 0:
            log.warning("could not restrict the audit key ACL (icacls exit %s): %s", res.returncode,
                        (res.stdout + res.stderr).strip()[:200])
    except (OSError, subprocess.SubprocessError, KeyError) as e:
        log.warning("could not restrict the audit key ACL: %s", e)


def read_key_strict(path: Path | None) -> AuditKey | None:
    """Load a key without creating one. ``None`` if the file does not exist.

    A file shorter than 32 bytes is retried briefly (a concurrent creator may still be
    writing) and then raises ``AuditKeyError``.
    """
    if path is None:
        return None
    secret = b""
    for attempt in range(KEY_READ_RETRIES):
        try:
            secret = path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as e:
            raise AuditKeyError(f"Audit key file {path} cannot be read: {e}") from e
        if len(secret) >= KEY_BYTES:
            return register_key(AuditKey(secret))
        if attempt + 1 < KEY_READ_RETRIES:
            time.sleep(0.02 * (attempt + 1))
    raise AuditKeyError(
        f"Audit key file {path} is {len(secret)} bytes; expected at least {KEY_BYTES}. It is corrupt or "
        "truncated: restore it from a backup (do not delete it, or every keyed run becomes unverifiable)."
    )


def read_key(path: Path | None) -> AuditKey | None:
    """Like ``read_key_strict`` but returns ``None`` (logged) for an unusable key file."""
    try:
        return read_key_strict(path)
    except AuditKeyError as e:
        log.error("%s", e.message)
        return None


def load_or_create_key(path: Path | None) -> AuditKey:
    """Load the key at ``path`` or create it (32 random bytes). ``None`` path -> ephemeral key.

    Creation is atomic: the secret is written and fsynced to a temp file in the same
    directory, then hard-linked into place (fails if another process created the key first,
    whose key is then used). A short/corrupt existing key raises ``AuditKeyError``.
    """
    if path is None:
        return check_pin(register_key(AuditKey(secrets.token_bytes(KEY_BYTES))))
    existing = read_key_strict(path)
    if existing is not None:
        return check_pin(existing)
    path.parent.mkdir(parents=True, exist_ok=True)
    _restrict(path.parent, 0o700)
    secret = secrets.token_bytes(KEY_BYTES)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(secret)
            fh.flush()
            os.fsync(fh.fileno())
        _restrict(tmp, 0o600)
        try:
            os.link(tmp, path)  # atomic create-if-absent with the full 32 bytes already on disk
        except FileExistsError:
            key = read_key_strict(path)
            if key is None:
                raise AuditKeyError(f"Audit key file {path} vanished while it was being created.") from None
            return check_pin(key)
        except OSError:  # filesystem without hard links: rename (Windows: never overwrites)
            if sys.platform == "win32":
                try:
                    os.rename(tmp, path)
                except FileExistsError:
                    key = read_key_strict(path)
                    if key is None:
                        raise AuditKeyError(f"Audit key file {path} vanished while it was being created.") from None
                    return check_pin(key)
            else:
                raise
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()
    log.warning("created a new audit key %s (key_id %s); back it up: without it no keyed run can be verified",
                path, AuditKey(secret).key_id)
    return check_pin(register_key(AuditKey(secret)))


# Anchor files appended to by this process: one lock per resolved path, so two Database
# objects sharing an anchor file never interleave seq numbers.
_PATH_LOCKS: dict[str, threading.Lock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _path_lock(path: Path | None) -> threading.Lock:
    if path is None:
        return threading.Lock()
    k = str(path.resolve())
    with _PATH_LOCKS_GUARD:
        return _PATH_LOCKS.setdefault(k, threading.Lock())


def _chain_head(lines: list[str]) -> tuple[int, str]:
    """(seq, mac) of the newest chained (v2) line, or (0, genesis)."""
    for line in reversed(lines):
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("seq"), int) and not isinstance(obj.get("seq"), bool):
            mac = obj.get("mac")
            return obj["seq"], mac if isinstance(mac, str) else ANCHOR_GENESIS
    return 0, ANCHOR_GENESIS


class AnchorLog:
    """Append-only, seq/prev_mac chained JSONL file (or an in-memory list when ``path`` is None)."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lines: list[str] = []
        self._lock = _path_lock(path)
        self._head: tuple[int, str] | None = None
        self._size: int | None = None

    def append(self, entry: Mapping[str, Any]) -> None:
        """Append a pre-built line verbatim (tests / tooling). Runtime code uses ``append_signed``."""
        with self._lock:
            self._write(canonical_json(dict(entry)))
            self._head = None

    def append_signed(self, key: AuditKey, record: Mapping[str, Any]) -> dict[str, Any]:
        """Chain (seq, prev_mac), sign and append ``record``. Returns the signed line."""
        with self._lock:
            seq, prev_mac = self._current_head()
            signed = key.sign({**dict(record), "v": ANCHOR_VERSION, "seq": seq + 1, "prev_mac": prev_mac})
            self._write(canonical_json(signed))
            self._head = (seq + 1, signed["mac"])
            return signed

    def _current_head(self) -> tuple[int, str]:
        size = self._file_size()
        if self._head is None or size != self._size:  # someone else appended: re-read the tail
            self._head = _chain_head(self._read_lines())
        return self._head

    def _file_size(self) -> int | None:
        if self.path is None:
            return len(self._lines)
        try:
            return self.path.stat().st_size
        except OSError:
            return None

    def _write(self, line: str) -> None:
        if self.path is None:
            self._lines.append(line)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")
                fh.flush()
                with contextlib.suppress(OSError):
                    os.fsync(fh.fileno())
        self._size = self._file_size()

    def _read_lines(self) -> list[str]:
        if self.path is None:
            return list(self._lines)
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        return [ln for ln in text.splitlines() if ln.strip()]

    def lines(self) -> list[str]:
        with self._lock:
            return self._read_lines()

    def exists(self) -> bool:
        return self.path is None or self.path.exists()


def parse_anchor_lines(lines: list[str], key: AuditKey | None) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse anchor lines strictly. Returns (entries, problems); each entry gets ``_mac_ok``.

    ``_mac_ok`` is True/False when the key is available and matches the entry's key_id,
    else None (cannot be checked). Prefer ``app.audit.anchors.build_index``, which also
    checks the line chain and picks the trusted record per run.
    """
    from .events import DuplicateKeyError, loads_strict

    entries: list[dict[str, Any]] = []
    problems: list[str] = []
    for n, line in enumerate(lines, 1):
        try:
            obj = loads_strict(line)
        except (ValueError, DuplicateKeyError, RecursionError) as e:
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
    return {k: v for k, v in entry.items() if not str(k).startswith("_")}
