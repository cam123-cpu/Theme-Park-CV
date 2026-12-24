"""Safe reading of manifest paths and image files (stdlib only, no torch).

A manifest is data: a line in it must not make training open a file elsewhere on the disk, or train or
evaluate on a picture that is not the one that was labelled.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

_DEVICE = re.compile(r"(CON|PRN|AUX|NUL|CLOCK\$|CONIN\$|CONOUT\$|(COM|LPT)[0-9¹²³])", re.IGNORECASE)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_IMAGE_MAGIC = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")


class UnsafeData(ValueError):
    """A path, hash or file type that must not be used."""


def safe_data_path(text: str, roots: Iterable[Path], base: Path = REPO) -> Path:
    """``base / text``, only if it lies inside one of ``roots`` after following links.

    The text is judged before the disk is touched, by the same rules on every system: plain ``a/b.jpg`` parts
    only. The result is compared with the RESOLVED roots, because data/train may itself be a link.
    """
    if not isinstance(text, str) or not text:
        raise UnsafeData(f"path is not a non-empty string: {text!r}")
    if "\\" in text or ":" in text or text.startswith("/") or any(ord(c) < 32 or 127 <= ord(c) < 160 for c in text):
        raise UnsafeData(f"path must be relative with forward slashes and no ':' or control characters: {text!r}")
    for part in text.split("/"):
        if not part or part[-1] in ". ":  # also covers "." and ".."
            raise UnsafeData(f"path has an empty part, '..', or a part ending in a dot or space: {text!r}")
        if _DEVICE.fullmatch(part.split(".")[0].rstrip(" ")):
            raise UnsafeData(f"path uses a Windows device name: {text!r}")
    path = (Path(base) / text).resolve()
    for root in roots:
        r = Path(root).resolve()
        if path != r and path.is_relative_to(r):
            return path
    raise UnsafeData(f"path leaves the allowed data folders: {text!r}")


def check_sha256(data: bytes, sha256: str, name: str) -> None:
    want = sha256.lower() if isinstance(sha256, str) else ""
    if not _SHA256.fullmatch(want):
        raise UnsafeData(f"{name}: expected hash is not a sha256: {sha256!r}")
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise UnsafeData(f"{name}: sha256 {got[:16]}... != expected {want[:16]}...")


def read_verified(path: Path, sha256: str | None = None) -> bytes:
    """The bytes of a JPEG or PNG file, read once; with ``sha256`` they must match it."""
    path = Path(path)
    data = path.read_bytes()
    if sha256 is not None:
        check_sha256(data, sha256, path.name)
    if not data.startswith(_IMAGE_MAGIC):
        raise UnsafeData(f"{path.name}: not a JPEG or PNG file")
    return data
