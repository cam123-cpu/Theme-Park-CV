"""Pinned model table: the single source of truth for model files, URLs, sizes and SHA-256.

Stdlib only and free of package-relative imports, so ``scripts/download_models.py``
loads this file directly by path (it does not need the backend on ``sys.path``)
and the vision package uses it to verify weights before trusting them. The model
*version* reported in health/status comes from this table, never from a filename.
"""

from __future__ import annotations

import hashlib
import json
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
    #: LOCAL_MODELS only: ``gate_entry_hash`` of the reviewed entry in training/eval/gate.json. Empty = never gated.
    #: ``eval_*.py --write-gate`` prints this line after a passed gate; it goes in with the review of that entry.
    gate_entry_sha256: str = ""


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

#: Locally-built models (training/train/build_models.py). NOT downloadable (``url`` is empty and
#: download_models.py only iterates ``MODELS``); models/ stays gitignored. The pinned SHA-256 is what
#: the safety gate (training/eval/gate.json) was measured on: a rebuilt file with a different hash
#: still loads, but only in strictness-only mode (see restraint.py / phone_classifier.py).
LOCAL_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        # training run r3_hardneg (docs/MODEL_CARD_restraint.md), built 2026-12-13
        "restraint_classifier.onnx",
        "",
        6_103_552,
        "da1457eecdcc131f2d0c6e9b8623c87bcac633f55c06aac291c74d6cfdd0d06a",
        "research/demo only: fine-tuned from torchvision ImageNet weights (BSD-3-Clause code; ImageNet terms)",
        False,
        "restraint-mobilenetv3s-local",
        "local-r3_hardneg",
    ),
    ModelSpec(
        # training run p1 (docs/MODEL_CARD_phone.md), built 2026-12-13
        "phone_classifier.onnx",
        "",
        6_091_250,
        "ad3295d5af76c39ea236ba916e69d445fc63277727ba4c032c263ab869989405",
        "research/demo only: fine-tuned from torchvision ImageNet weights; Open Images CC BY 2.0 / CC BY 4.0",
        False,
        "phone-mobilenetv3s-local",
        "local-p1",
    ),
)

LOCAL_BY_FILENAME: dict[str, ModelSpec] = {m.filename: m for m in LOCAL_MODELS}

#: Set to "1" to let the app use model files whose size/SHA-256 do not match the table
#: (e.g. a locally re-exported detector). They are then reported with version "unverified".
ALLOW_UNVERIFIED_ENV = "CTD_ALLOW_UNVERIFIED_MODELS"


def gate_entry_hash(entry: dict) -> str | None:
    """SHA-256 of one gate entry in one canonical form: the order of the keys, the line endings of the file and the entries
    of other models do not matter, everything else does. None when it has no such form (NaN, nested without end)."""
    try:
        text = json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError, RecursionError):
        return None
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def gate_entry_problem(spec: ModelSpec, entry: dict) -> str | None:
    """None if ``entry`` is exactly the one pinned beside this model, else why it gates nothing. This stops a changed, stray or
    left-over gate.json. It does not stop somebody who can change this file too: only code review does."""
    if not spec.gate_entry_sha256:
        return "the gate entry is not pinned (gate_entry_sha256 in model_table.LOCAL_MODELS)"
    if gate_entry_hash(entry) != spec.gate_entry_sha256:
        return "the gate entry is not the pinned one: a field was changed, added or removed (model_table.LOCAL_MODELS)"
    return None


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


def verify_bytes(data: bytes, spec: ModelSpec) -> str | None:
    """``verify`` for bytes already in memory: use it on the exact bytes handed to the runtime, so the
    file cannot be swapped between the check and the load."""
    if len(data) != spec.size:
        return f"size {len(data)} != expected {spec.size}"
    digest = hashlib.sha256(data).hexdigest()
    if digest != spec.sha256:
        return f"sha256 {digest[:16]}... != expected {spec.sha256[:16]}..."
    return None


_cache: dict[tuple, str | None] = {}


def verify_cached(path: Path, spec: ModelSpec) -> str | None:
    """``verify`` memoised on the file's identity and times so status endpoints can call it cheaply.

    For display only. The file id and ctime catch a swapped-in file with a copied size and mtime, but an
    in-place rewrite with a restored mtime is not visible on Windows: loaders should use ``verify_bytes``."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return "missing"
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_dev, st.st_ino)
    if key not in _cache:
        _cache[key] = verify(path, spec)
    return _cache[key]
