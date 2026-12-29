"""Safe input and output for the synthetic renderers (OpenCV + numpy + stdlib).

What goes wrong without it: a failed image write leaves an old picture beside a new label; a second run into the
same folder mixes two sets; a mistyped condition is recorded as if it had been applied; background photos come
from the clips we test on. Everything here stops with an error instead.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import re
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
MANIFESTS = REPO / "training" / "data"
MARKER = "INCOMPLETE"  # present while a run is writing, and left behind by an interrupted run
PATCH_LIST = "patches.json"  # written last by bg_patches.py: only the pictures listed there are used
MAX_WEIGHT = 1e6
PROBABILITIES = ("real_texture", "real_crop_bg")

MAX_PATCH_BYTES = 1_000_000
MAX_PATCH_SIDE = 512
MAX_PATCHES = 5000
MAX_PATCH_PIXELS = 100_000_000  # all patches together, decoded: about 300 MB


class SynthError(ValueError):
    """Input or output that would make a synthetic set wrong."""


# --------------------------------------------------------------------------- conditions


def check_conditions(cond: object, defaults: dict) -> dict:
    """``defaults`` updated with ``cond``. Unknown names and unusable values are refused, never ignored."""
    if not isinstance(cond, dict):
        raise SynthError(f"conditions must be a JSON object, not {type(cond).__name__}")
    if unknown := sorted(str(k) for k in cond if k not in defaults):
        raise SynthError(f"unknown conditions {unknown}; known: {sorted(defaults)}")
    out = {**defaults, **cond}
    for k, v in out.items():
        if k == "allow_eval_bg":
            if not isinstance(v, bool):
                raise SynthError(f"{k} must be true or false, not {v!r}")
        elif k == "bg_dir":
            if v is not None and not (isinstance(v, str) and v and (REPO / v).is_dir()):
                raise SynthError(f"bg_dir is not an existing folder: {v!r}")
        elif isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v) or v < 0:
            raise SynthError(f"condition {k} must be a finite number >= 0, not {v!r}")
        elif v > (1.0 if k in PROBABILITIES else MAX_WEIGHT):
            raise SynthError(f"condition {k} is too large: {v!r}")
    return out


# --------------------------------------------------------------------------- output


def plain_name(name: object) -> str:
    """``name`` if it is a plain file name, so that joining it to a folder cannot leave the folder."""
    if not isinstance(name, str) or not re.fullmatch(r"\w[\w.\-]*", name) or ".." in name or name.endswith("."):
        raise SynthError(f"not a plain file name: {name!r}")
    return name


def encode(img: np.ndarray, ext: str = ".jpg", quality: int = 95) -> bytes:
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else [])
    if not ok:
        raise SynthError(f"could not encode a {ext} image")
    return buf.tobytes()


def write_new_image(path: Path, img: np.ndarray, quality: int = 95) -> str:
    """Write a jpg that must not exist yet; returns its sha256. Raises on any failure (cv2.imwrite only returns
    False, and cannot handle every folder name on Windows)."""
    data = encode(img, ".jpg", quality)
    with Path(path).open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def read_image(path: Path, sha256: str | None = None) -> np.ndarray:
    data = Path(path).read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise SynthError(f"{Path(path).name}: the picture is not the one that was recorded (sha256 differs)")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise SynthError(f"{Path(path).name}: not a readable image")
    return img


def start_output(out: Path) -> None:
    """Claim a new or empty folder for one run. Two runs cannot both claim it, and an interrupted run keeps it."""
    out.mkdir(parents=True, exist_ok=True)
    try:
        (out / MARKER).open("x").close()
    except FileExistsError:
        raise SynthError(f"{out}: another run is writing here, or one was interrupted; choose a new folder") from None
    if any(p.name != MARKER for p in out.iterdir()):
        (out / MARKER).unlink()
        raise SynthError(f"{out} is not empty; choose a new folder (old labels must never meet new pictures)")


def write_json_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def finish_output(out: Path, recs: list[dict], n: int, info: dict) -> None:
    """Publish meta.json and then labels.jsonl, only when every picture was written."""
    names = {r["path"] for r in recs}
    on_disk = {p.name for p in out.iterdir() if p.suffix == ".jpg"}
    if len(recs) != n or len(names) != n or names != on_disk:
        raise SynthError(f"{out}: {n} crops asked for, {len(recs)} recorded, {len(on_disk)} on disk; no labels written")
    write_json_atomic(out / "meta.json", json.dumps(info, indent=1, allow_nan=False))
    write_json_atomic(out / "labels.jsonl", "".join(json.dumps(r, allow_nan=False) + "\n" for r in recs))
    (out / MARKER).unlink()


def load_record_image(out: Path, rec: dict) -> np.ndarray:
    return read_image(out / plain_name(rec["path"]), rec.get("sha256"))


# --------------------------------------------------------------------------- background patches


def eval_clips() -> set[str]:
    """Clips with a crop in ANY task's manifest that is not plainly ``train``. Pictures from them must not
    reach training data: the test set would then score a scene the model has seen."""
    files = sorted(MANIFESTS.glob("*_manifest.jsonl"))
    if not files:
        raise SynthError(f"no manifests in {MANIFESTS}: cannot tell which clips are used for testing")
    clips = set()
    for f in files:
        for line in f.read_text(encoding="utf-8").split("\n"):  # not splitlines(): it also cuts at U+2028 inside a text field
            if not line.strip():
                continue
            r = json.loads(line)
            for key in ("parent_image_id", "group_id"):
                v = str(r.get(key) or "")
                if v.startswith("clip:") and r.get("split") != "train":
                    clips.add(v[5:])
    return clips


def jpeg_size(data: bytes) -> tuple[int, int]:
    """(width, height) from a JPEG header, without decoding the picture."""
    i = 2
    if data[:3] != b"\xff\xd8\xff":
        raise SynthError("not a JPEG file")
    while i + 9 <= len(data) and data[i] == 0xFF:
        m = data[i + 1]
        if m == 0xFF:  # padding
            i += 1
            continue
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(data[i + 7 : i + 9], "big"), int.from_bytes(data[i + 5 : i + 7], "big")
        i += 2 + int.from_bytes(data[i + 2 : i + 4], "big")
    raise SynthError("JPEG header without a size")


def load_patches(folder: Path, allow_eval: bool = False) -> tuple[list[tuple[str, np.ndarray]], dict]:
    """The background pictures of ``folder`` as (file name, image), plus what to write in meta.json.

    Only files listed in ``patches.json``, with a matching hash, from clips that no manifest tests on.
    ``allow_eval`` (condition ``allow_eval_bg``) drops the test-clip rule and also reads an old folder without a
    list; it exists only to rebuild the old lap-bar sets. Raises when nothing usable is found.
    """
    folder = Path(folder)
    if (folder / PATCH_LIST).is_file():
        listed = json.loads((folder / PATCH_LIST).read_text(encoding="utf-8"))["patches"]
    elif allow_eval:
        listed = [{"name": p.name} for p in sorted(folder.glob("*.jpg"))]  # the clip is not recorded, so it is not known
    else:
        raise SynthError(f"{folder} has no {PATCH_LIST}, so nobody knows which clips its pictures come from; "
                         "make a new set with training/synth/bg_patches.py")
    if not listed:
        raise SynthError(f"{folder}: no background pictures, but the conditions ask for them")
    if len(listed) > MAX_PATCHES:
        raise SynthError(f"{folder}: {len(listed)} pictures, more than {MAX_PATCHES}")
    if not allow_eval and (bad := sorted({str(r.get("clip")) for r in listed} & eval_clips())):
        raise SynthError(f"{folder} has pictures from clips we test on: {bad}")
    total, digest, out = 0, hashlib.sha256(), []
    for r in sorted(listed, key=lambda r: str(r["name"])):
        path = folder / plain_name(r["name"])
        if not allow_eval and not (r.get("clip") and r.get("sha256")):
            raise SynthError(f"{path.name}: {PATCH_LIST} gives no clip or no sha256")
        if path.stat().st_size > MAX_PATCH_BYTES:
            raise SynthError(f"{path.name}: larger than {MAX_PATCH_BYTES} bytes")
        w, h = jpeg_size(path.read_bytes())
        total += w * h
        if not (0 < w <= MAX_PATCH_SIDE and 0 < h <= MAX_PATCH_SIDE) or total > MAX_PATCH_PIXELS:
            raise SynthError(f"{path.name}: {w}x{h} is too large for a background picture")
        out.append((path.name, read_image(path, r.get("sha256"))))
        digest.update(f"{path.name}:{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return out, {"folder": folder.name, "patches": len(out), "sha256": digest.hexdigest(), "eval_clips_allowed": allow_eval,
                 "clips": {str(r["name"]): r.get("clip") for r in listed}}
