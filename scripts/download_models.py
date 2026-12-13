"""Download and verify ClearToDispatch model weights into models/.

    python scripts/download_models.py            # YOLOX-Nano ONNX (default, ~3.7 MB)
    python scripts/download_models.py --all      # + YOLOX-S ONNX (~36 MB) + MediaPipe pose lite (~5.8 MB)
    python scripts/download_models.py --only pose_landmarker_lite.task
    python scripts/download_models.py --check    # verify what is present, download nothing

Every file is checked against a pinned size and full SHA-256. Files already
present and valid are skipped. Downloads go to a temporary ``.part`` file and are
only moved into place after verification. Offline, the script fails with a
clear message and exit code 1; the app keeps working (video mode reports
``model.health`` FAULT, simulator mode is unaffected).

Licenses: YOLOX (Megvii) Apache-2.0; MediaPipe Pose Landmarker Apache-2.0.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = Path(os.environ.get("CTD_MODELS_DIR", REPO_ROOT / "models"))


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    size: int
    sha256: str
    license: str
    default: bool


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        "yolox_nano.onnx",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
        3_659_407,
        "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
        "Apache-2.0 (Megvii YOLOX)",
        True,
    ),
    ModelSpec(
        "yolox_s.onnx",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        35_858_002,
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        "Apache-2.0 (Megvii YOLOX)",
        False,
    ),
    ModelSpec(
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
        5_777_746,
        "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
        "Apache-2.0 (Google MediaPipe)",
        False,
    ),
)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, spec: ModelSpec) -> str | None:
    """Return None if valid, else a human-readable problem."""
    if not path.is_file():
        return "missing"
    size = path.stat().st_size
    if size != spec.size:
        return f"size {size} != expected {spec.size}"
    digest = sha256_of(path)
    if digest != spec.sha256:
        return f"sha256 {digest[:16]}... != expected {spec.sha256[:16]}..."
    return None


def download(spec: ModelSpec, dest_dir: Path, timeout: float = 60.0) -> None:
    dest = dest_dir / spec.filename
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(spec.url, headers={"User-Agent": "cleartodispatch-model-fetch/1"})
    print(f"  downloading {spec.url}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as out:
            done = 0
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                pct = 100.0 * done / spec.size
                print(f"\r  {done / 1e6:6.1f} / {spec.size / 1e6:.1f} MB ({pct:5.1f}%)", end="", flush=True)
        print()
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"could not download {spec.filename}: {e}. Are you offline? You can also copy the file "
            f"manually into {dest_dir} (expected sha256 {spec.sha256})."
        ) from e
    problem = verify(part, spec)
    if problem:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"downloaded {spec.filename} failed verification: {problem}")
    part.replace(dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="also fetch YOLOX-S and MediaPipe pose lite")
    ap.add_argument("--only", action="append", default=[], help="fetch only this filename (repeatable)")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help=f"target directory (default {DEFAULT_DIR})")
    ap.add_argument("--check", action="store_true", help="verify present files only; no downloads")
    ap.add_argument("--force", action="store_true", help="re-download even if a valid file exists")
    args = ap.parse_args(argv)

    names = {m.filename for m in MODELS}
    for o in args.only:
        if o not in names:
            ap.error(f"unknown model {o!r}; choose from {sorted(names)}")
    if args.only:
        wanted = [m for m in MODELS if m.filename in args.only]
    else:
        wanted = [m for m in MODELS if m.default or args.all]

    args.dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for spec in wanted:
        path = args.dir / spec.filename
        problem = verify(path, spec)
        print(f"{spec.filename} [{spec.license}]")
        if problem is None and not args.force:
            print("  present and verified (sha256 ok)")
            continue
        if args.check:
            print(f"  NOT OK: {problem}")
            failures += 1
            continue
        if problem not in (None, "missing"):
            print(f"  existing file invalid ({problem}); re-downloading")
        try:
            download(spec, args.dir)
            print("  ok (size + sha256 verified)")
        except RuntimeError as e:
            print(f"  ERROR: {e}", file=sys.stderr)
            failures += 1
    if failures:
        print(
            f"\n{failures} model(s) not available. The app still runs. Only yolox_nano.onnx (or yolox_s.onnx) "
            "is required for video mode; without a detector video mode reports model.health FAULT."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
