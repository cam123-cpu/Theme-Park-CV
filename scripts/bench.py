"""Bench demo launcher: point a webcam at two chairs and open the bench screen. Run it through
scripts/run_bench.sh (Mac, Linux) or scripts\\run_bench.ps1 (Windows), which set everything up first.

    scripts/run_bench.sh                               # webcam 0
    scripts/run_bench.sh --camera 1                    # another webcam
    scripts/run_bench.sh --seats ~/Downloads/seats.json  # use (and remember) a seat map
    scripts/run_bench.sh --reset-seats                 # back to the default left / right halves
    scripts/run_bench.sh --sample synthetic_station    # no camera: play a sample clip

What it does: opens the camera once here, on the main thread, because macOS only shows its permission
question there, and waits for the answer; measures the real picture size; writes a two-seat ride config that fits it to
data/bench/ (never committed); starts the app with the webcam allowed for this run only; starts video
mode and opens the browser. Every safety rule of config/rides/webcam_bench.yaml is kept as it is.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
TEMPLATE = REPO / "config" / "rides" / "webcam_bench.yaml"
BENCH_DIR = REPO / "data" / "bench"
CAMERA_ID = "webcam_bench"
MAX_ASPECT_DIFF = 0.02
CAMERA_HELP = (
    "Could not get a picture from camera {n}.\n"
    "  - Close other apps that use it (Zoom, FaceTime, Photo Booth).\n"
    "  - Mac: System Settings > Privacy & Security > Camera, switch on {app}.\n"
    "    Then quit {app} fully (Cmd+Q), open it again, and run this again.\n"
    "  - Windows: Settings > Privacy & security > Camera, allow desktop apps, then run this again.\n"
    "  - More than one camera? Try --camera 1."
)
PERMISSION_WAIT_S = 60.0


def camera_app() -> str:
    """The app a Mac's camera switch belongs to: the one this terminal is in."""
    names = {"vscode": "Visual Studio Code (or Cursor)", "iTerm.app": "iTerm", "Apple_Terminal": "Terminal"}
    return names.get(os.environ.get("TERM_PROGRAM", ""), "the app you ran this from")


def open_logged(opener):
    """(opener's result, what it printed to stderr). OpenCV reports camera permission only by printing it."""
    sys.stderr.flush()
    keep = os.dup(2)
    with tempfile.TemporaryFile() as log:
        os.dup2(log.fileno(), 2)
        try:
            result = opener()
        finally:
            os.dup2(keep, 2)
            os.close(keep)
        log.seek(0)
        return result, log.read().decode(errors="replace")


def open_mac_camera(opener, wait_s: float = PERMISSION_WAIT_S, poll_s: float = 1.0):
    """Opens a camera on a Mac. OpenCV gives up while the permission question is still on screen, so keep
    trying until it is answered. Stops at once on a No, or when the problem is not permission."""
    end = time.monotonic() + wait_s
    asked = False
    while True:
        cap, log = open_logged(opener)
        waiting = not cap.isOpened() and "not authorized to capture video" in log
        if not waiting or time.monotonic() >= end:
            if log and not waiting:
                print(log, end="", file=sys.stderr)
            return cap
        cap.release()
        if not asked:
            print(f"Your Mac is asking to use the camera. Click Allow. Waiting up to {wait_s:.0f} seconds ...", flush=True)
            asked = True
        time.sleep(poll_s)


def open_camera(index: int):
    import cv2

    if sys.platform == "darwin":
        return open_mac_camera(lambda: cv2.VideoCapture(index, cv2.CAP_ANY))
    return cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)


def first_picture(cap, attempts: int = 40, wait_s: float = 0.1) -> tuple[int, int] | None:
    """(width, height) of a picture the source really delivers, or None. Webcams need a moment to wake up."""
    if not cap.isOpened():
        return None
    for _ in range(attempts):
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame.shape[1], frame.shape[0]
        time.sleep(wait_s)
    return None


def probe(target) -> tuple[int, int] | None:
    import cv2

    cap = open_camera(target) if isinstance(target, int) else cv2.VideoCapture(str(target))
    try:
        return first_picture(cap)
    finally:
        cap.release()


def scale(points, sx: float, sy: float) -> list[list[float]]:
    return [[round(x * sx, 1), round(y * sy, 1)] for x, y in points]


def assign_seats(seats: dict, ids: list[str]) -> dict:
    """Drawn seats keyed by the ride's seat ids: by name when the names match, else left to right."""
    if len(seats) != len(ids):
        raise ValueError(f"the seat map has {len(seats)} seat(s); the bench needs exactly {len(ids)}")
    if set(seats) == set(ids):
        return {i: seats[i] for i in ids}
    by_x = sorted(seats.values(), key=lambda p: sum(q[0] for q in p) / len(p))
    return dict(zip(ids, by_x, strict=True))


def build_config(template: dict, width: int, height: int, seat_map: dict | None = None) -> dict:
    """The bench template with its webcam resized to the real picture. Only camera geometry changes."""
    cfg = copy.deepcopy(template)
    cam = next(c for c in cfg["cameras"] if c["camera_id"] == CAMERA_ID)
    sx, sy = width / cam["width"], height / cam["height"]
    cam["width"], cam["height"] = width, height
    for zone in cam["zones"]:
        zone["polygon"] = scale(zone["polygon"], sx, sy)
    ids = sorted(cam["seat_regions"])
    if seat_map is None:
        cam["seat_regions"] = {i: scale(cam["seat_regions"][i], sx, sy) for i in ids}
        return cfg
    try:
        mw, mh, drawn = float(seat_map["width"]), float(seat_map["height"]), dict(seat_map["seats"])
        if not (mw > 0 and mh > 0) or any(len(p) < 3 or any(len(q) != 2 for q in p) for p in drawn.values()):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("that is not a seat map (expected the seats.json the app or seats.html downloads)") from None
    if abs((mw / mh) / (width / height) - 1) > MAX_ASPECT_DIFF:
        raise ValueError(
            f"the seat map was drawn on a {mw:.0f}x{mh:.0f} picture, but this camera gives {width}x{height}. "
            "Draw the seats again (run with --reset-seats first)"
        )
    cam["seat_regions"] = {i: scale(p, width / mw, height / mh) for i, p in assign_seats(drawn, ids).items()}
    return cfg


def model_report(directory: Path | None = None) -> list[str]:
    """One line per trained model: ready, not there yet, or there but refused (and why)."""
    from app.vision.belt import BELT_MODEL_FILE, create_belt_classifier
    from app.vision.paths import models_dir
    from app.vision.phone_classifier import PHONE_MODEL_FILE, get_phone_classifier
    from app.vision.restraint import RESTRAINT_MODEL_FILE, create_restraint_classifier

    folder = directory or models_dir()
    lines = []
    for label, file, load in (
        ("Lap bar", RESTRAINT_MODEL_FILE, create_restraint_classifier),
        ("Belt", BELT_MODEL_FILE, create_belt_classifier),
        ("Phone", PHONE_MODEL_FILE, get_phone_classifier),
    ):
        if not (folder / file).is_file():
            lines.append(f"  {label}: no model yet (put {file} in the models folder)")
            continue
        model = load(folder)
        if model is not None and getattr(model, "trained", True):
            gate = getattr(model, "gate", None)
            lines.append(f"  {label}: ready ({'safety gate passed' if gate and gate.passed else 'not validated yet'})")
            continue
        detail = model.detail() if model is not None else {}
        why = next((str(v) for k, v in detail.items() if k.endswith("_error")), "")
        lines.append(f"  {label}: {file} IS THERE BUT DID NOT LOAD. {why or 'Get the latest main, then ask Cam to export it again.'}")
    return lines


def wait_ready(base: str, server: subprocess.Popen, timeout_s: float = 60.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end and server.poll() is None:
        try:
            with urllib.request.urlopen(f"{base}/api/health", timeout=2):
                return True
        except OSError:
            time.sleep(0.3)
    return False


def start_video(base: str, source: str) -> str | None:
    """Starts video mode. Returns an error message, or None when it worked."""
    body = json.dumps({"mode": "VIDEO", "video_source": source}).encode()
    req = urllib.request.Request(f"{base}/api/runs", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30):
            return None
    except urllib.error.HTTPError as e:
        return e.read().decode(errors="replace")[:500]
    except OSError as e:
        return str(e)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="run_bench", description="Bench demo: a webcam pointed at two chairs.")
    ap.add_argument("--camera", type=int, default=0, choices=range(10), metavar="0-9")
    ap.add_argument("--sample", help="play a sample clip instead of a webcam")
    ap.add_argument("--seats", type=Path, help="seats.json to use from now on")
    ap.add_argument("--reset-seats", action="store_true", help="forget the saved seat map")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)

    import yaml

    from app.config import load_ride_config
    from app.vision.pipeline import resolve_source

    with socket.socket() as s:
        s.settimeout(0.5)
        if s.connect_ex(("127.0.0.1", a.port)) == 0:
            print(f"Port {a.port} is busy. Stop the other copy of the app, or add --port 8010.", file=sys.stderr)
            return 1

    source = f"sample:{a.sample}" if a.sample else f"webcam:{a.camera}"
    print(f"Checking {source} ... (if your computer asks for camera access, allow it)", flush=True)
    size = probe(resolve_source(source)[1])
    if size is None:
        print(CAMERA_HELP.format(n=a.camera, app=camera_app()) if not a.sample else f"No sample clip called {a.sample!r}.", file=sys.stderr)
        return 1

    saved = BENCH_DIR / "seats.json"
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    if a.reset_seats:
        saved.unlink(missing_ok=True)
    seat_file = a.seats or (saved if saved.is_file() and not a.sample else None)
    try:
        seat_map = json.loads(seat_file.read_text(encoding="utf-8")) if seat_file else None
        cfg = build_config(yaml.safe_load(TEMPLATE.read_text(encoding="utf-8")), *size, seat_map)
        path = BENCH_DIR / "webcam_bench.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        load_ride_config(path)  # the app's own checks, before anything starts
    except (OSError, ValueError) as e:
        print(f"Seat map problem: {e}.", file=sys.stderr)
        return 1
    if a.seats and not a.sample:
        saved.write_text(json.dumps(seat_map), encoding="utf-8")
    print(f"Picture {size[0]}x{size[1]}. Seats: {seat_file or 'default left / right halves'}.", flush=True)

    print("Trained models:", *model_report(), sep="\n", flush=True)

    env = {**os.environ, "CTD_RIDE_CONFIG": str(path), "CTD_AUTOSTART": "0", "CTD_ALLOW_WEBCAM": "0" if a.sample else "1"}
    base = f"http://localhost:{a.port}"
    # Closing the terminal must also stop the app, or it would keep the camera and the port.
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.default_int_handler)
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(a.port),
         "--no-proxy-headers", "--log-level", "warning", "--timeout-graceful-shutdown", "2"], cwd=REPO / "backend", env=env)  # fmt: skip
    try:
        if not wait_ready(base, server):
            print("The app did not start. Its error is above.", file=sys.stderr)
            return 1
        if err := start_video(base, source):
            print(f"The app started, but video did not: {err}", file=sys.stderr)
            return 1
        url = f"{base}/?view=bench"
        print(f"\nBench demo: {url}\nUnvalidated models. Not a safety decision. Press Ctrl+C to stop.\n", flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        return server.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(10)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    raise SystemExit(main())
