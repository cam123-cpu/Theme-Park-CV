"""Bench demo launcher: point a webcam at two chairs and open the bench screen. Run it through
scripts/run_bench.sh (Mac, Linux) or scripts\\run_bench.ps1 (Windows), which set everything up first.

    scripts/run_bench.sh                               # webcam 0
    scripts/run_bench.sh --camera 1                    # another webcam
    scripts/run_bench.sh --seats                       # use (and remember) the seat map you downloaded last
    scripts/run_bench.sh --seats path/to/seats.json    # or a certain one
    scripts/run_bench.sh --reset-seats                 # back to the default left / right halves
    scripts/run_bench.sh --better-phones               # larger detector: finds more phones, needs a faster computer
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
import math
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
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
LARGE_DETECTOR = "yolox_s.onnx"
MAX_ASPECT_DIFF = 0.02
MAX_SEAT_FILE = 100_000  # bytes; a real one is under 1 kB
MIN_SEAT_SHARE = 0.005  # of the picture
RESET_HINT = " (run with --reset-seats first)"  # the filming tools, which have no such option, swap this for their own
DASHBOARD = REPO / "frontend" / "dist" / "index.html"
CAMERA_HELP = (
    "Could not get a picture from camera {n}.\n"
    "  - Close other apps that use it (Zoom, FaceTime, Photo Booth).\n"
    "  - Mac: System Settings > Privacy & Security > Camera, switch on {app}.\n"
    "    Then quit {app} fully (Cmd+Q), open it again, and run this again.\n"
    "  - Windows: Settings > Privacy & security > Camera, allow desktop apps, then run this again.\n"
    "  - More than one camera? Try --camera 1."
)
PERMISSION_WAIT_S = 60.0
# Harmless start-up chatter of the hand finder (MediaPipe): dozens of lines that hide the ones that matter.
# Only these exact lines are left out; everything else the app says is shown.
CHATTER = re.compile(
    rb"WARNING: \[model_load\.cc:\d+\] Sparsity tensors may not yet be fully supported\."
    rb"|INFO: (\[(environment|accelerator_registry|cpu_registry|compiled_model)\.cc:\d+\] .*|Created TensorFlow Lite XNNPACK delegate for CPU\.)"
)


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


def first_picture(cap, give_up_s: float = 10.0, wait_s: float = 0.1, say_after_s: float = 3.0) -> tuple[int, int] | None:
    """(width, height) of a picture the source really delivers, or None. Webcams need a moment to wake up.
    By the clock and not by tries: on a Mac every failed read takes a second, so 40 tries were 44 silent seconds."""
    if not cap.isOpened():
        return None
    started, said = time.monotonic(), False
    while True:
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame.shape[1], frame.shape[0]
        waited = time.monotonic() - started
        if waited >= give_up_s:
            return None
        if not said and waited >= say_after_s:
            print("Still waiting for the first picture from the camera ...", flush=True)
            said = True
        time.sleep(wait_s)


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


def crosses(p, q, r, s) -> bool:
    """Do the lines p-q and r-s cross?"""

    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    return side(p, q, r) * side(p, q, s) < 0 and side(r, s, p) * side(r, s, q) < 0


def check_shape(points, width: float, height: float) -> None:
    """A seat shape the app cannot use would only show up as a seat that never sees anybody."""
    n = len(points)
    if any(not (-1 <= x <= width + 1 and -1 <= y <= height + 1) for x, y in points):
        raise ValueError("a seat is outside the picture. Draw the seats again")
    if any(crosses(points[i], points[(i + 1) % n], points[j], points[(j + 1) % n]) for i in range(n) for j in range(i)):
        raise ValueError("the sides of a seat cross each other. Draw it again as a simple box")
    area = abs(sum(points[i - 1][0] * points[i][1] - points[i][0] * points[i - 1][1] for i in range(n))) / 2
    if area < MIN_SEAT_SHARE * width * height:
        raise ValueError("a seat is too small. Draw it around the whole chair")


def newest_download(folder: Path | None = None) -> Path:
    """The browser calls a second download "seats (1).json", so a fixed name would load the old one."""
    folder = folder or Path.home() / "Downloads"
    try:
        found = [p for p in folder.iterdir() if p.name.startswith("seats") and p.suffix == ".json"]
        return max(found, key=lambda p: p.stat().st_mtime)
    except ValueError:
        raise ValueError(f"there is no seats.json in {folder}. Click Download seats.json in the app first") from None


def remember_camera(index: int) -> None:
    """So the filming tools film the camera the demo showed, without anyone having to repeat --camera."""
    try:
        (BENCH_DIR / "camera.json").write_text(json.dumps({"camera": index}), encoding="utf-8")
    except OSError:
        pass  # only a convenience: filming then asks for camera 0, and says so


def last_camera() -> int | None:
    """The webcam number the demo last ran with, or None when it never did (or the note cannot be read)."""
    path = BENCH_DIR / "camera.json"
    try:
        if path.stat().st_size > 1000:
            return None
        n = json.loads(path.read_text(encoding="utf-8"))["camera"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None
    return n if type(n) is int and 0 <= n <= 9 else None


def seat_age(path: Path | None) -> str:
    if path is None:
        return "default left / right halves"
    return f"{path}, drawn {time.strftime('%a %d %b %H:%M', time.localtime(path.stat().st_mtime))}"


def read_seats(path: Path):
    if path.stat().st_size > MAX_SEAT_FILE:
        raise ValueError(f"{path} is too big to be a seat map")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError):
        raise ValueError(f"{path} is not a seat map. Download it again, or go back with --reset-seats") from None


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
        mw, mh = float(seat_map["width"]), float(seat_map["height"])
        drawn = {str(k): [(float(x), float(y)) for x, y in p] for k, p in dict(seat_map["seats"]).items()}
        numbers = [mw, mh, *(v for p in drawn.values() for q in p for v in q)]
        if not all(map(math.isfinite, numbers)) or min(mw, mh) <= 0 or any(not 3 <= len(p) <= 50 for p in drawn.values()):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ValueError("that is not a seat map (expected the seats.json the app or seats.html downloads)") from None
    if abs((mw / mh) / (width / height) - 1) > MAX_ASPECT_DIFF:
        raise ValueError(
            f"the seat map was drawn on a {mw:.0f}x{mh:.0f} picture, but this camera gives {width}x{height}. "
            f"Draw the seats again{RESET_HINT}"
        )
    seats = assign_seats(drawn, ids)
    for points in seats.values():
        check_shape(points, mw, mh)
    cam["seat_regions"] = {i: scale(p, width / mw, height / mh) for i, p in seats.items()}
    return cfg


def model_report(directory: Path | None = None) -> list[str]:
    """One line per trained model: ready, not there yet, or there but refused (and why)."""
    from app.vision.belt import BELT_MODEL_FILE, create_belt_classifier
    from app.vision.detectors import DETECTOR_MODELS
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
    if not any((folder / f).is_file() for f in DETECTOR_MODELS):
        lines.append("  People: MODEL MISSING, so nobody will be seen. Go online and run this again to download it")
    return lines


def wait_ready(base: str, server: subprocess.Popen, token: str, timeout_s: float = 60.0) -> bool:
    """True once OUR app answers. Another copy on the same port answers too, but without the token."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end and server.poll() is None:
        try:
            with urllib.request.urlopen(f"{base}/api/health", timeout=2) as answer:
                if answer.headers.get("X-Bench") == token:
                    return True
        except OSError:
            pass
        time.sleep(0.3)
    return False


def pass_on(source, target) -> None:
    """Copies the app's messages line by line, without the chatter. Runs until the app ends."""
    for line in source:
        if not CHATTER.fullmatch(line.rstrip()):
            try:
                target.write(line)
                target.flush()
            except (OSError, ValueError):
                pass  # the terminal is gone; keep reading, or a full pipe would freeze the app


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


def node_fits(version: str) -> bool:
    """True when this Node can build the screen. The build tool needs "^20.19.0 || >=22.12.0" (scripts/_common.sh)."""
    m = re.match(r"v?(\d+)\.(\d+)", version)
    if not m:
        return False
    major, minor = int(m[1]), int(m[2])
    return major > 22 or (major == 22 and minor >= 12) or (major == 20 and minor >= 19)


def node_version() -> str:
    """What "node --version" prints here, or "" when there is no Node."""
    try:
        return subprocess.run(["node", "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def no_screen_text(node: str) -> str:
    need = "Node 22.12 or newer (Mac: brew install node ; others: nodejs.org)"
    if not node:
        return f"The screen has not been built: there is no Node on this computer. Install {need}, then run this again."
    if not node_fits(node):
        return f"The screen has not been built: Node here is {node}, which is too old. Install {need}, then run this again."
    return f"The screen has not been built, although Node here ({node}) is new enough. The reason is in the lines above."


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="run_bench", description="Bench demo: a webcam pointed at two chairs.")
    ap.add_argument("--camera", type=int, default=0, choices=range(10), metavar="0-9")
    ap.add_argument("--sample", help="play a sample clip instead of a webcam")
    ap.add_argument("--seats", nargs="?", const="", metavar="FILE",
                    help="seat map to use from now on (without a FILE: the newest seats.json in Downloads)")  # fmt: skip
    ap.add_argument("--better-phones", action="store_true", help="larger detector: finds more phones, but is slower")
    ap.add_argument("--reset-seats", action="store_true", help="forget the saved seat map")
    ap.add_argument("--port", type=int, default=os.environ.get("PORT") or "8000")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    if not 1 <= a.port <= 65535:
        ap.error("--port must be between 1 and 65535")
    if not DASHBOARD.is_file() and not a.no_browser:
        print(no_screen_text(node_version()), file=sys.stderr)
        return 1

    import yaml

    from app.config import load_ride_config
    from app.config.loader import ConfigError
    from app.vision.paths import sample_data_dir
    from app.vision.pipeline import resolve_source

    with socket.socket() as s:
        s.settimeout(0.5)
        if s.connect_ex(("127.0.0.1", a.port)) == 0:
            print(f"Port {a.port} is busy. Stop the other copy of the app, or add --port 8010.", file=sys.stderr)
            return 1

    source = f"sample:{a.sample}" if a.sample else f"webcam:{a.camera}"
    print(f"Checking {source} ... (if your computer asks for camera access, allow it)", flush=True)
    try:
        size = probe(resolve_source(source)[1])
    except ValueError:  # a sample name that is really a path
        size = None
    if size is None:
        clips = ", ".join(sorted(p.stem for p in sample_data_dir().glob("*.mp4"))) or "none"
        no_clip = f"No sample clip called {a.sample!r}. You have: {clips}."
        print(no_clip if a.sample else CAMERA_HELP.format(n=a.camera, app=camera_app()), file=sys.stderr)
        return 1

    saved = BENCH_DIR / "seats.json"
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    if a.reset_seats:
        saved.unlink(missing_ok=True)
    seat_file = saved if saved.is_file() and not a.sample else None
    try:
        if a.seats is not None:
            seat_file = Path(a.seats).expanduser() if a.seats else newest_download()
        seat_map = read_seats(seat_file) if seat_file else None
        if seat_file and seat_map is None:
            raise ValueError(f"{seat_file} is empty. Download it again")
        cfg = build_config(yaml.safe_load(TEMPLATE.read_text(encoding="utf-8")), *size, seat_map)
        path = BENCH_DIR / "webcam_bench.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        load_ride_config(path)  # the app's own checks, before anything starts
    except (OSError, ValueError, ConfigError) as e:
        print(f"Seat map problem: {e}.", file=sys.stderr)
        return 1
    if a.seats is not None and not a.sample:
        drawn_at = seat_file.stat().st_mtime
        saved.write_text(json.dumps(seat_map), encoding="utf-8")
        os.utime(saved, (drawn_at, drawn_at))  # so the next start still shows when it was drawn
    print(f"Picture {size[0]}x{size[1]}. Seats: {seat_age(seat_file)}.", flush=True)
    if not a.sample:
        remember_camera(a.camera)

    detector = {}
    if a.better_phones:
        get = [sys.executable, str(REPO / "scripts" / "download_models.py"), "--only", LARGE_DETECTOR]
        try:
            got = subprocess.run(get).returncode == 0
        except KeyboardInterrupt:
            print("\nStopped.", file=sys.stderr)
            return 1
        if got:
            detector = {"CTD_DETECTOR": LARGE_DETECTOR}
        else:
            print("Could not get the larger detector, so the normal one is used. Go online and try again.", file=sys.stderr)

    print("Trained models:", *model_report(), sep="\n", flush=True)

    token = secrets.token_hex(8)
    env = {**os.environ, "CTD_RIDE_CONFIG": str(path), "CTD_AUTOSTART": "0", "CTD_CORS_ORIGINS": "", "CTD_ALLOW_WEBCAM": "0" if a.sample else "1", **detector}
    base = f"http://127.0.0.1:{a.port}"  # not "localhost": a Mac may send that to another program over IPv6
    # Closing the terminal must also stop the app, or it would keep the camera and the port.
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.default_int_handler)
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(a.port),
         "--no-proxy-headers", "--log-level", "warning", "--timeout-graceful-shutdown", "2", "--header", f"X-Bench:{token}"], cwd=REPO / "backend", env=env,
        stderr=subprocess.PIPE)  # fmt: skip
    messages = threading.Thread(target=pass_on, args=(server.stderr, sys.stderr.buffer), daemon=True)
    messages.start()
    try:
        if not wait_ready(base, server, token):
            messages.join(1)  # so the app's own error comes first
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
        messages.join(1)


if __name__ == "__main__":
    raise SystemExit(main())
