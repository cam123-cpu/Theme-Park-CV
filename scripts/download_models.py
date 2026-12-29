"""Download and verify ClearToDispatch model weights into models/.

    .venv/bin/python scripts/download_models.py            # YOLOX-Nano ONNX (default, ~3.7 MB)
    .venv/bin/python scripts/download_models.py --all      # + YOLOX-S ONNX (~36 MB) + MediaPipe pose lite (~5.8 MB)
    .venv/bin/python scripts/download_models.py --only pose_landmarker_lite.task
    .venv/bin/python scripts/download_models.py --check    # verify what is present, download nothing

Every file is checked against a pinned size and full SHA-256 (table:
backend/app/vision/model_table.py, shared with the app, which refuses unverified
weights unless CTD_ALLOW_UNVERIFIED_MODELS=1). All URLs are versioned (the
MediaPipe model uses its ".../float16/1/..." path, not ".../latest/..."), so a pin
cannot go stale silently. Each download is capped at the pinned size plus a small
margin (1 %, min 64 KiB) and aborted early (Content-Length or streamed bytes) if
larger. Files already present and valid are skipped. Downloads go to a temporary ``.part`` file and are
only moved into place after verification. Offline, the script fails with a
clear message and exit code 1; the app keeps working (video mode reports
``model.health`` FAULT, simulator mode is unaffected).

Licenses: YOLOX (Megvii) Apache-2.0; MediaPipe Pose Landmarker Apache-2.0.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = Path(os.environ.get("CTD_MODELS_DIR", REPO_ROOT / "models"))


def _load_model_table():
    """Load backend/app/vision/model_table.py by path: it is the single source of truth for
    filenames, URLs, sizes and SHA-256 (the app verifies weights against the same table)."""
    path = REPO_ROOT / "backend" / "app" / "vision" / "model_table.py"
    spec = importlib.util.spec_from_file_location("ctd_model_table", path)
    if spec is None or spec.loader is None or not path.is_file():
        raise SystemExit(f"model table not found at {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


_table = _load_model_table()
ModelSpec = _table.ModelSpec
MODELS: tuple = _table.MODELS
sha256_of = _table.sha256_of
verify = _table.verify


def max_download_bytes(spec) -> int:
    """Hard cap on bytes fetched for ``spec``: the pinned size plus a small margin (1 %, at
    least 64 KiB) so a re-published file of similar size can still reach --allow-unpinned,
    while a hostile or broken server cannot stream an unbounded body onto the disk."""
    return spec.size + max(64 * 1024, spec.size // 100)


class DownloadTooLarge(RuntimeError):
    pass


def open_url(req, timeout: float):
    """Python from python.org on a Mac has no certificates of its own until somebody installs them. Then the ones pip
    uses are tried (certifi, part of our setup). The site is always checked."""
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.URLError as e:
        if not isinstance(e.reason, ssl.SSLCertVerificationError):
            raise
        try:
            import certifi
        except ImportError:
            raise e from None
        return urllib.request.urlopen(req, timeout=timeout, context=ssl.create_default_context(cafile=certifi.where()))


def download(spec, dest_dir: Path, timeout: float = 60.0, allow_unpinned: bool = False) -> None:
    dest = dest_dir / spec.filename
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(spec.url, headers={"User-Agent": "cleartodispatch-model-fetch/1"})
    cap = max_download_bytes(spec)
    print(f"  downloading {spec.url}")
    try:
        with open_url(req, timeout) as resp, part.open("wb") as out:
            headers = getattr(resp, "headers", None)
            declared = headers.get("Content-Length") if headers is not None else None
            if declared is not None and declared.strip().isdigit() and int(declared) > cap:
                raise DownloadTooLarge(
                    f"server declares {int(declared)} bytes for {spec.filename}; expected {spec.size} "
                    f"(cap {cap}). Aborted before downloading."
                )
            whole = int(declared) if declared is not None and declared.strip().isdigit() else 0
            done = 0
            while True:
                chunk = resp.read(min(1 << 16, cap + 1 - done))
                if not chunk:
                    break
                done += len(chunk)
                if done > cap:
                    raise DownloadTooLarge(
                        f"{spec.filename} exceeded {cap} bytes (expected {spec.size}); aborted mid-download."
                    )
                out.write(chunk)
                pct = 100.0 * done / spec.size
                print(f"\r  {done / 1e6:6.1f} / {spec.size / 1e6:.1f} MB ({pct:5.1f}%)", end="", flush=True)
        print()
        if done < whole:
            raise OSError(f"it was cut off after {done / 1e6:.1f} of {whole / 1e6:.1f} MB")
    except DownloadTooLarge as e:
        print()
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{e} Nothing was written.") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        part.unlink(missing_ok=True)
        advice = "Are you offline? If not, run it again."
        if isinstance(getattr(e, "reason", None), ssl.SSLCertVerificationError):
            advice = ("Python could not check that this is the real site. On a Mac, open Applications > Python 3 and run "
                      "Install Certificates.command. On a school or office network, try another one.")  # fmt: skip
        raise RuntimeError(
            f"could not download {spec.filename}: {e}. {advice} You can also copy the file "
            f"manually into {dest_dir} (expected sha256 {spec.sha256})."
        ) from e
    problem = verify(part, spec)
    if problem:
        if allow_unpinned:
            print(
                f"  WARNING: {spec.filename} does not match the pinned size/SHA-256 ({problem}). "
                "Keeping it because --allow-unpinned was given. The app will refuse it unless "
                f"CTD_ALLOW_UNVERIFIED_MODELS=1 is set, and will report its version as 'unverified'."
            )
            part.replace(dest)
            return
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"downloaded {spec.filename} failed verification: {problem}. The upstream file at {spec.url} "
            "no longer matches the pinned SHA-256 (it may have been re-published). Nothing was written. "
            "Update the pin in backend/app/vision/model_table.py after checking the new file, or re-run "
            "with --allow-unpinned to keep it anyway (the app then needs CTD_ALLOW_UNVERIFIED_MODELS=1)."
        )
    part.replace(dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="also fetch YOLOX-S and MediaPipe pose lite")
    ap.add_argument("--only", action="append", default=[], help="fetch only this filename (repeatable)")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help=f"target directory (default {DEFAULT_DIR})")
    ap.add_argument("--check", action="store_true", help="verify present files only; no downloads")
    ap.add_argument("--force", action="store_true", help="re-download even if a valid file exists")
    ap.add_argument(
        "--allow-unpinned", action="store_true",
        help="keep a downloaded file even if it does not match the pinned SHA-256 (not recommended)",
    )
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
            download(spec, args.dir, allow_unpinned=args.allow_unpinned)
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
