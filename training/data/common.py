"""Shared helpers for the real-image training-data builders (training/data/*).

Everything here is stdlib + numpy + OpenCV (already in the backend venv).

Manifest format (JSONL, one record per crop), shared with training/train:
  {id, path, task, label|null, label_source, source, source_url, image_url, author,
   license, license_url, split, sha256, parent_image_id, ...optional extras}
``path`` is relative to the repo root and uses forward slashes.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO / "data" / "train"
RAW_ROOT = DATA_ROOT / "_raw"  # downloaded originals (gitignored, can be deleted after cropping)
MANIFEST_DIR = REPO / "training" / "data"

USER_AGENT = "ClearToDispatch-demo-fetcher/1.0"
SHORT_SIDE = 160

# Label vocabularies. The restraint classes mirror the 4-class training contract
# (LOCKED, CLOSED_UNVERIFIED, PARTIAL, OPEN); the two extra values are dataset-only:
#   no_restraint_visible -> negative (seat/person crop without a visible ride restraint)
#   unsure               -> excluded from training until a human resolves it
RESTRAINT_LABELS = ("LOCKED", "CLOSED_UNVERIFIED", "PARTIAL", "OPEN", "no_restraint_visible", "unsure")
#: Manifest label -> training class name of the 5-score contract used by training/synth
#: (OPEN, PARTIAL, CLOSED, LOCKED, NOT_VISIBLE). "unsure" and null are not trainable.
RESTRAINT_TO_TRAIN_CLASS = {
    "OPEN": "OPEN", "PARTIAL": "PARTIAL", "CLOSED_UNVERIFIED": "CLOSED", "LOCKED": "LOCKED",
    "no_restraint_visible": "NOT_VISIBLE",
}  # fmt: skip
BELT_LABELS = ("UNBUCKLED", "BUCKLED", "no_belt_visible", "unsure")
PHONE_LABELS = ("phone", "no_phone", "unsure")
# "staged" = label suggested at import (import_footage.py --state / --belt-state); not trainable until a human confirms it.
LABEL_SOURCES = ("open_images_bbox", "ai_assisted", "human", "staged", None)

MANIFEST_KEYS = (
    "id", "path", "task", "label", "label_source", "source", "source_url", "image_url", "author",
    "license", "license_url", "split", "sha256", "parent_image_id",
)  # fmt: skip


def manifest_path(task: str) -> Path:
    return MANIFEST_DIR / f"{task}_manifest.jsonl"


def read_manifest(task: str) -> list[dict]:
    p = manifest_path(task)
    if not p.is_file():
        return []
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_manifest(task: str, records: Iterable[dict]) -> None:
    p = manifest_path(task)
    tmp = p.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=False) + "\n")
    os.replace(tmp, p)


def merge_records(task: str, new: list[dict], replace_source: str | None = None) -> list[dict]:
    """Merge ``new`` into the manifest by id. Existing human labels are never overwritten.
    With ``replace_source``, records of that source not present in ``new`` are dropped."""
    old = {r["id"]: r for r in read_manifest(task)}
    new_ids = {r["id"] for r in new}
    out: dict[str, dict] = {}
    for rid, r in old.items():
        if replace_source and r.get("source") == replace_source and rid not in new_ids:
            continue
        out[rid] = r
    for r in new:
        prev = out.get(r["id"])
        if (
            prev
            and prev.get("label_source") in ("human", "ai_assisted")
            and r.get("label_source") not in ("human",)
        ):
            r = {**r, "label": prev["label"], "label_source": prev["label_source"]}
            for k in ("label_note", "labeled_at"):
                if k in prev:
                    r[k] = prev[k]
        elif prev and prev.get("label_source") == "staged" and r.get("label") is None:
            r = {**r, "label": prev["label"], "label_source": "staged"}  # no new suggestion: keep the old one
        if (
            prev
            and prev.get("excluded")
            and not str(prev["excluded"]).startswith(("near_duplicate_of:", "missing_file"))
        ):
            r = {**r, "excluded": prev["excluded"]}  # child-subject / human exclusions survive rebuilds
        if prev and prev.get("split") is not None and r.get("split") is None:
            r["split"] = prev["split"]
        out[r["id"]] = r
    recs = sorted(out.values(), key=lambda r: r["id"])
    write_manifest(task, recs)
    return recs


def make_record(**kw) -> dict:
    rec = {k: kw.pop(k, None) for k in MANIFEST_KEYS}
    rec.update(kw)
    return rec


# --------------------------------------------------------------------------- HTTP


class Http:
    """Polite HTTP client: generic UA, minimum interval between requests, 429/5xx backoff."""

    def __init__(self, min_interval: float = 1.0, timeout: float = 60.0) -> None:
        self.min_interval = min_interval
        self.timeout = timeout
        self._last = 0.0

    def _wait(self) -> None:
        dt = time.monotonic() - self._last
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.monotonic()

    def get(self, url: str, retries: int = 5) -> bytes:
        delay = 5.0
        for attempt in range(retries):
            self._wait()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    ra = e.headers.get("Retry-After")
                    wait = float(ra) if ra and ra.isdigit() else delay
                    log(f"  HTTP {e.code} for {url[:100]}; backing off {wait:.0f}s")
                    time.sleep(wait)
                    delay *= 2
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < retries - 1:
                    log(f"  {type(e).__name__} for {url[:100]}; retry in {delay:.0f}s")
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise
        raise RuntimeError("unreachable")

    def json(self, url: str) -> dict:
        return json.loads(self.get(url).decode("utf-8"))


def stream_lines(url: str) -> Iterator[str]:
    """Stream a (large) text file line by line without holding it in memory."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        for raw in r:
            yield raw.decode("utf-8", "replace").rstrip("\r\n")


# --------------------------------------------------------------------------- images


def log(msg: str) -> None:
    print(msg, flush=True)
    sys.stdout.flush()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def decode_image(b: bytes) -> np.ndarray | None:
    arr = np.frombuffer(b, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def resize_short(img: np.ndarray, short: int = SHORT_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    s = short / min(h, w)
    if s >= 1.0:
        # never upsample tiny crops by more than 2x; callers filter tiny crops first
        s = min(s, 2.0)
        interp = cv2.INTER_CUBIC
    else:
        interp = cv2.INTER_AREA
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)


def expand_box(box, img_w: int, img_h: int, pad: float = 0.1, square: bool = False):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = w * (1 + 2 * pad), h * (1 + 2 * pad)
    if square:
        w = h = max(w, h)
    nx1, ny1 = max(0, int(round(cx - w / 2))), max(0, int(round(cy - h / 2)))
    nx2, ny2 = min(img_w, int(round(cx + w / 2))), min(img_h, int(round(cy + h / 2)))
    return nx1, ny1, nx2, ny2


def save_crop(img: np.ndarray, box, rel_path: str, short: int = SHORT_SIDE, quality: int = 92) -> str | None:
    """Crop, resize to ``short`` px short side, write JPEG; return sha256 of the file bytes."""
    x1, y1, x2, y2 = (int(v) for v in box)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop = resize_short(crop, short)
    ok, enc = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return None
    b = enc.tobytes()
    p = REPO / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b)
    return sha256_bytes(b)


def phash(img_or_path, size: int = 32, keep: int = 8) -> int:
    """64-bit DCT perceptual hash (same idea as imagehash.phash)."""
    img = img_or_path
    if not isinstance(img, np.ndarray):
        img = cv2.imread(str(img_or_path), cv2.IMREAD_GRAYSCALE)
    elif img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(small)[:keep, :keep]
    med = np.median(d.reshape(-1)[1:])
    bits = (d > med).reshape(-1)
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def rel(p: Path) -> str:
    return p.resolve().relative_to(REPO).as_posix()


def add_backend_to_path() -> None:
    b = str(REPO / "backend")
    if b not in sys.path:
        sys.path.insert(0, b)
