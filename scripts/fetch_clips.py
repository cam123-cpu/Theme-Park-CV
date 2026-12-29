"""Download, verify and prepare the openly licensed demo clips listed in data/clips/manifest.json.

    .venv/bin/python scripts/fetch_clips.py                 # download missing originals, verify, build derived clips
    .venv/bin/python scripts/fetch_clips.py --only cc_ttd_prestage
    .venv/bin/python scripts/fetch_clips.py --check         # verify what is present; download nothing
    .venv/bin/python scripts/fetch_clips.py --no-process    # originals only (no trimming/transcoding)
    .venv/bin/python scripts/fetch_clips.py --pin           # record sha256/size of downloaded originals in the manifest

What it does, per clip:
  1. Downloads the ORIGINAL file (never YouTube; only the hosts in ALLOWED_HOSTS) into
     data/clips/<id>.<ext> with TLS verification, a hard size cap (pinned size + 1 %, or the
     clip's max_bytes), a ``.part`` temp file and an atomic rename after verification.
  2. Verifies the pinned SHA-256 (and, for Wikimedia Commons, the SHA-1 Commons publishes).
  3. Writes a trimmed (<= 60 s), downscaled (<= 1280 px wide), <= 30 fps MP4 to
     sample_data/<id>.mp4 (``CTD_SAMPLE_DATA_DIR`` overrides) so the backend can open it as
     ``video_source: "sample:<id>"``. OpenCV decodes and encodes. The default codec is MPEG-4 Part 2
     ('mp4v'), which the stock opencv-python wheels can write and the backend decodes. ``--h264``
     tries H.264 ('avc1') first, which needs the Cisco OpenH264 DLL next to OpenCV, and falls back
     to mp4v.
  4. Writes <id>.LICENSE.txt next to the original AND next to the derived clip. Attribution and
     license obligations travel with every derived file (CC BY / CC BY-SA require attribution and
     an indication of changes; CC BY-SA derivatives stay CC BY-SA).

Network etiquette: one file at a time, a pause between requests, and a generic User-Agent with no
personal data (override with --user-agent or CTD_FETCH_USER_AGENT; Wikimedia's User-Agent policy
asks automated clients to include a contact URL or address, which you may add yourself).

Licensing summary and the attribution table live in docs/DATA_SOURCES.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "data" / "clips" / "manifest.json"
RAW_DIR = REPO_ROOT / "data" / "clips"
DEFAULT_OUT_DIR = Path(os.environ.get("CTD_SAMPLE_DATA_DIR", REPO_ROOT / "sample_data"))
DEFAULT_UA = "ClearToDispatch-demo-fetcher/1.0"
ALLOWED_HOSTS = frozenset({"upload.wikimedia.org", "videos.pexels.com"})
DEFAULT_MAX_BYTES = 200 * 1024 * 1024
MAX_SECONDS = 60.0
MAX_WIDTH = 1280
MAX_FPS = 30.0
PAUSE_S = 2.0


class FetchError(RuntimeError):
    pass


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to https URLs on the allow-listed hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check_url(url: str) -> None:
    u = urllib.parse.urlparse(url)
    if u.scheme != "https" or u.hostname not in ALLOWED_HOSTS:
        raise FetchError(f"refusing URL {url!r}: only https on {sorted(ALLOWED_HOSTS)} is allowed")


def _opener() -> urllib.request.OpenerDirector:
    ctx = ssl.create_default_context()  # certificate + hostname verification on
    return urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx), _SafeRedirect())


def hash_file(path: Path) -> tuple[str, str]:
    s256, s1 = hashlib.sha256(), hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            s256.update(chunk)
            s1.update(chunk)
    return s256.hexdigest(), s1.hexdigest()


def load_manifest(path: Path = MANIFEST) -> dict:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if data.get("schema") != 1 or not isinstance(data.get("clips"), list):
        raise SystemExit(f"{path}: unsupported manifest (expected schema 1 with a 'clips' list)")
    ids = [c["id"] for c in data["clips"]]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path}: duplicate clip ids")
    for c in data["clips"]:
        if not c["id"].replace("_", "").replace("-", "").isalnum():
            raise SystemExit(f"{path}: clip id {c['id']!r} must match [A-Za-z0-9_-]+ (it becomes sample:<id>)")
        _check_url(c["file_url"])
    return data


def raw_path(clip: dict) -> Path:
    ext = Path(urllib.parse.urlparse(clip["file_url"]).path).suffix.lower() or ".bin"
    return RAW_DIR / f"{clip['id']}{ext}"


def cap_bytes(clip: dict) -> int:
    size = (clip.get("expected") or {}).get("size")
    if size:
        return int(size) + max(64 * 1024, int(size) // 100)
    return int(clip.get("max_bytes") or DEFAULT_MAX_BYTES)


def verify(path: Path, clip: dict) -> str | None:
    """Return a problem description, or None when the file matches every pin present."""
    exp = clip.get("expected") or {}
    if not path.is_file():
        return "missing"
    size = path.stat().st_size
    if exp.get("size") and size != int(exp["size"]):
        return f"size {size} != pinned {exp['size']}"
    s256, s1 = hash_file(path)
    if exp.get("sha256") and s256 != exp["sha256"]:
        return f"sha256 {s256} != pinned {exp['sha256']}"
    if exp.get("sha1") and s1 != exp["sha1"]:
        return f"sha1 {s1} != pinned {exp['sha1']} (Commons-published)"
    if not exp.get("sha256") and not exp.get("sha1"):
        return "no hash pinned (run with --pin after checking the file)"
    return None


def download(clip: dict, ua: str, timeout: float = 120.0) -> Path:
    dest = raw_path(clip)
    part = dest.with_name(dest.name + ".part")
    cap = cap_bytes(clip)
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(clip["file_url"], headers={"User-Agent": ua})
    print(f"  downloading {clip['file_url']}")
    try:
        with _opener().open(req, timeout=timeout) as resp, part.open("wb") as out:
            declared = resp.headers.get("Content-Length")
            if declared and declared.strip().isdigit() and int(declared) > cap:
                raise FetchError(f"server declares {declared} bytes; cap is {cap}. Aborted before download.")
            done = 0
            while True:
                chunk = resp.read(min(1 << 16, cap + 1 - done))
                if not chunk:
                    break
                done += len(chunk)
                if done > cap:
                    raise FetchError(f"exceeded cap of {cap} bytes; aborted mid-download.")
                out.write(chunk)
                print(f"\r  {done / 1e6:7.1f} MB", end="", flush=True)
        print()
    except (FetchError, urllib.error.URLError, TimeoutError, OSError) as e:
        print()
        part.unlink(missing_ok=True)
        raise FetchError(f"{clip['id']}: download failed: {e}") from e
    return part


def license_text(clip: dict, derived: dict | None, original_sha256: str) -> str:
    lic = clip["license"]
    lines = [
        f"{clip['title']}",
        "=" * min(78, len(clip["title"])),
        "",
        f"Author / creator : {clip['author']}" + (f" ({clip['author_url']})" if clip.get("author_url") else ""),
        f"Source page      : {clip['source_page_url']}",
        f"Original file    : {clip['file_url']}",
        f"Original sha256  : {original_sha256}",
        f"License          : {lic['name']}  <{lic['url']}>",
        f"Retrieved        : {clip.get('retrieved', '')}",
        "",
        f"Attribution line : {clip['attribution']}",
        "",
    ]
    if derived:
        lines += [
            "CHANGES MADE (this is a modified version of the original):",
            f"  - trimmed to {derived['start_s']:.2f}-{derived['end_s']:.2f} s of the original",
            f"  - scaled to {derived['width']}x{derived['height']}, {derived['fps']:.2f} fps, re-encoded ({derived['codec']}), audio removed",
            "  - no other edits. ClearToDispatch may additionally blur faces and draw overlays at display time.",
            "",
        ]
    lines += [clip.get("license_notes", "").strip(), ""] if clip.get("license_notes") else []
    lines += [
        "The people, venues and brands shown have not endorsed ClearToDispatch. Personality and",
        "trademark rights are not covered by the copyright license. Used here only as demo input for a",
        "decision-support prototype (no facial recognition; faces are blurred in the UI).",
        "",
    ]
    return "\n".join(lines)


def process(clip: dict, src: Path, out_dir: Path, h264: bool = False) -> dict:
    import cv2  # local import: --check and downloads work without OpenCV

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise FetchError(f"{clip['id']}: OpenCV cannot open {src.name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = n / fps if n else 0.0
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    p = clip.get("process") or {}
    start = float(p.get("start_s", 0.0))
    end = float(p.get("end_s") or dur or start + MAX_SECONDS)
    end = min(end, start + MAX_SECONDS, dur or end)
    max_w = int(p.get("max_width", MAX_WIDTH))
    scale = min(1.0, max_w / w0) if w0 else 1.0
    w, h = int(round(w0 * scale / 2)) * 2, int(round(h0 * scale / 2)) * 2
    step = max(1, int(round(fps / MAX_FPS))) if fps > MAX_FPS + 0.5 else 1
    out_fps = fps / step

    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{clip['id']}.mp4"
    tmp = out_dir / f"{clip['id']}.part.mp4"
    writer, codec = None, None
    for fcc in (("avc1", "mp4v") if h264 else ("mp4v",)):
        writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*fcc), out_fps, (w, h))
        if writer.isOpened():
            codec = fcc
            break
        writer.release()
    if codec is None:
        raise FetchError(f"{clip['id']}: no usable MP4 encoder in this OpenCV build")

    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    idx, written = 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t > end + 1e-3:
                break
            if idx % step == 0:
                if (frame.shape[1], frame.shape[0]) != (w, h):
                    frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                writer.write(frame)
                written += 1
            idx += 1
    finally:
        writer.release()
        cap.release()
    if written == 0:
        tmp.unlink(missing_ok=True)
        raise FetchError(f"{clip['id']}: no frames decoded in {start}-{end} s")
    tmp.replace(dest)
    return {"path": dest, "start_s": start, "end_s": start + written / out_fps, "width": w, "height": h,
            "fps": out_fps, "frames": written, "codec": codec, "src_size": (w0, h0), "src_fps": fps, "src_dur": dur}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--only", action="append", default=[], help="process only this clip id (repeatable)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help=f"derived clips (default {DEFAULT_OUT_DIR})")
    ap.add_argument("--check", action="store_true", help="verify present originals only; no downloads")
    ap.add_argument("--no-process", action="store_true", help="skip trimming/transcoding")
    ap.add_argument("--force", action="store_true", help="re-download even if a valid original exists")
    ap.add_argument("--pin", action="store_true",
                    help="write sha256/size of downloaded originals into the manifest (review the clip first)")
    ap.add_argument("--h264", action="store_true", help="try H.264 (needs OpenH264 DLL); default mp4v")
    ap.add_argument("--user-agent", default=os.environ.get("CTD_FETCH_USER_AGENT", DEFAULT_UA))
    args = ap.parse_args(argv)

    manifest = load_manifest(args.manifest)
    clips = [c for c in manifest["clips"] if not args.only or c["id"] in args.only]
    unknown = set(args.only) - {c["id"] for c in manifest["clips"]}
    if unknown:
        ap.error(f"unknown clip id(s) {sorted(unknown)}")
    failures, pinned = 0, False
    for i, clip in enumerate(clips):
        print(f"[{clip['id']}] {clip['title']}  ({clip['license']['name']})")
        dest = raw_path(clip)
        try:
            problem = verify(dest, clip) if dest.is_file() else "missing"
            if args.check:
                print(f"  {'OK' if problem is None else 'PROBLEM: ' + problem}")
                failures += problem is not None
                continue
            if problem is not None or args.force:
                if dest.is_file() and problem != "missing" and not args.force:
                    print(f"  existing file rejected: {problem}")
                if i:
                    time.sleep(PAUSE_S)
                part = download(clip, args.user_agent)
                problem = verify(part, clip)
                if problem and not (args.pin and problem.startswith("no hash pinned")):
                    part.unlink(missing_ok=True)
                    raise FetchError(f"{clip['id']}: downloaded file failed verification: {problem}. Nothing was kept.")
                part.replace(dest)
            s256, _ = hash_file(dest)
            if args.pin:
                exp = clip.setdefault("expected", {})
                if exp.get("sha256") not in (None, s256):
                    raise FetchError(f"{clip['id']}: refusing to re-pin; manifest sha256 differs from file")
                exp["sha256"], exp["size"] = s256, dest.stat().st_size
                pinned = True
            print(f"  original OK  {dest.relative_to(REPO_ROOT)}  sha256={s256[:16]}...")
            (RAW_DIR / f"{clip['id']}.LICENSE.txt").write_text(license_text(clip, None, s256), encoding="utf-8")
            if not args.no_process:
                d = process(clip, dest, args.out_dir, h264=args.h264)
                d_lic = args.out_dir / f"{clip['id']}.LICENSE.txt"
                d_lic.write_text(license_text(clip, d, s256), encoding="utf-8")
                print(f"  derived      {d['path'].name}  {d['width']}x{d['height']} {d['fps']:.2f}fps "
                      f"{d['frames']} frames ({d['end_s'] - d['start_s']:.1f} s, {d['codec']}) -> sample:{clip['id']}")
        except FetchError as e:
            print(f"  ERROR: {e}")
            failures += 1
    if pinned:
        manifest["pinned_on"] = date.today().isoformat()
        args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"pinned hashes written to {args.manifest}")
    print(f"done: {len(clips) - failures}/{len(clips)} ok")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
