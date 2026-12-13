"""Pinned model table: the single source of truth for model files, URLs, sizes and SHA-256.

Stdlib only and free of package-relative imports, so ``scripts/download_models.py``
loads this file directly by path (it does not need the backend on ``sys.path``)
and the vision package uses it to verify weights before trusting them. The model
*version* reported in health/status comes from this table, never from a filename.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    size: int
    sha256: str
    license: str
    default: bool
    name: str  # reported model name
    version: str  # reported model version (release tag / versioned URL path)


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        "yolox_nano.onnx",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
        3_659_407,
        "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
        "Apache-2.0 (Megvii YOLOX)",
        True,
        "yolox-nano-onnx",
        "0.1.1rc0",
    ),
    ModelSpec(
        "yolox_s.onnx",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        35_858_002,
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        "Apache-2.0 (Megvii YOLOX)",
        False,
        "yolox-s-onnx",
        "0.1.1rc0",
    ),
    ModelSpec(
        # Versioned path (".../float16/1/..."), not ".../latest/...": the pinned SHA-256 cannot
        # silently go stale when Google publishes a new "latest". Verified 2026-12-13: same bytes
        # (md5 BKdd33yBGsehpFIyZt19iA==, 5,777,746 B) as the former latest URL.
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        5_777_746,
        "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
        "Apache-2.0 (Google MediaPipe)",
        False,
        "mediapipe-pose-landmarker-lite",
        "float16/1",
    ),
)

BY_FILENAME: dict[str, ModelSpec] = {m.filename: m for m in MODELS}

#: Set to "1" to let the app use model files whose size/SHA-256 do not match the table
#: (e.g. a locally re-exported detector). They are then reported with version "unverified".
ALLOW_UNVERIFIED_ENV = "CTD_ALLOW_UNVERIFIED_MODELS"


def allow_unverified() -> bool:
    return os.environ.get(ALLOW_UNVERIFIED_ENV, "").strip() == "1"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, spec: ModelSpec) -> str | None:
    """Return None if the file matches the pinned size and SHA-256, else a human-readable problem."""
    path = Path(path)
    if not path.is_file():
        return "missing"
    size = path.stat().st_size
    if size != spec.size:
        return f"size {size} != expected {spec.size}"
    digest = sha256_of(path)
    if digest != spec.sha256:
        return f"sha256 {digest[:16]}... != expected {spec.sha256[:16]}..."
    return None


_cache: dict[tuple[str, int, int], str | None] = {}


def verify_cached(path: Path, spec: ModelSpec) -> str | None:
    """``verify`` memoised on (path, size, mtime) so status endpoints can call it cheaply."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return "missing"
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _cache:
        _cache[key] = verify(path, spec)
    return _cache[key]
