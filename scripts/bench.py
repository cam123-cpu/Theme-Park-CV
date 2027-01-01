"""Bench demo launcher: point a webcam at two chairs and open the bench screen. Run it through
scripts/run_bench.sh (Mac, Linux) or scripts\\run_bench.ps1 (Windows), which set everything up first.

    scripts/run_bench.sh                               # the webcam of last time (the first time: 0)
    scripts/run_bench.sh --camera 1                    # another webcam
    scripts/run_bench.sh --seats                       # use (and remember) the seat map you downloaded last
    scripts/run_bench.sh --seats path/to/seats.json    # or a certain one
    scripts/run_bench.sh --reset-seats                 # back to the default left / right halves
    scripts/run_bench.sh --better-phones               # larger detector: finds more phones, needs a faster computer
    scripts/run_bench.sh --sample synthetic_station    # no camera: play a sample clip
    scripts/run_bench.sh --clip day2_setup01_mixed     # no camera: play one of our own clips, with its own seats

What it does: opens the camera once here, on the main thread, because macOS only shows its permission
question there, and waits for the answer; measures the real picture size; writes a two-seat ride config that fits it to
data/bench/ (never committed); starts the app with the webcam allowed for this run only; starts video
mode and opens the browser. Every safety rule of config/rides/webcam_bench.yaml is kept as it is.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import difflib
import hashlib
import itertools
import json
import math
import os
import re
import secrets
import shutil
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
FOOTAGE = REPO / "data" / "footage"  # our own clips: record.py and film_day.py save them there, git ignores them
CAMERA_ID = "webcam_bench"
LARGE_DETECTOR = "yolox_s.onnx"
MAX_ASPECT_DIFF = 0.02
MAX_SEAT_FILE = 100_000  # bytes; a real one is under 1 kB
MIN_SEAT_SHARE = 0.005  # of the picture
MAX_SEAT_OVERLAP = 0.5  # of the smaller seat: more than this, and both boxes are on one chair
MAX_SEAT_CORNERS = 50
SHAPES = {"16:9": 16 / 9, "4:3": 4 / 3, "16:10": 16 / 10, "3:2": 3 / 2, "1:1": 1.0, "9:16": 9 / 16, "3:4": 3 / 4}
LOW_DISK_GB = 5  # a scene that is on HOLD all the time saves up to about 1 GB of pictures an hour
RESET_HINT = " (run with --reset-seats first)"  # the filming tools, which have no such option, swap this for their own
DASHBOARD = REPO / "frontend" / "dist" / "index.html"
CAMERA_HELP = (
    "Could not get a picture from camera {n}.\n"
    "  - Close other apps that use it (Zoom, FaceTime, Photo Booth).\n"
    "  - Mac: System Settings > Privacy & Security > Camera, switch on {app}.\n"
    "    Then quit {app} fully (Cmd+Q), open it again, and run this again.\n"
    "  - Windows: Settings > Privacy & security > Camera, allow desktop apps, then run this again.\n"
    "  - More than one camera? Try {other}."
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


def camera_help(n: int) -> str:
    """What to try when camera `n` gives no picture. The last line never suggests the number that just failed."""
    other = "--camera 1" if n == 0 else f"--camera 0 or --camera {n + 1}" if n < 9 else "--camera 0"
    return CAMERA_HELP.format(n=n, app=camera_app(), other=other)


def port_number(text: str) -> int:
    try:
        port = int(text)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"{text!r} is not a port. Use a number such as 8010")
    return port


def free_port(busy: int) -> int:
    """A port to suggest instead of a busy one: the next one, in steps of 10, that nothing answers on."""
    for port in range(busy + 10, min(busy + 60, 65536), 10):
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return busy + 10 if busy + 10 <= 65535 else busy - 10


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
    twice = 0.0
    for i in range(n):  # term by term, as the seat editor adds them: sum() rounds differently from Python 3.12 on
        twice += points[i - 1][0] * points[i][1] - points[i][0] * points[i - 1][1]
    if abs(twice) / 2 < MIN_SEAT_SHARE * width * height:
        raise ValueError("a seat is too small. Draw it around the whole chair")


def inside(point, shape) -> bool:
    """Is the point inside the shape? A line from the point to the right then crosses its outline an odd number of times."""
    x, y = point
    hit = False
    for (x1, y1), (x2, y2) in zip(shape, [*shape[1:], shape[0]], strict=True):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def overlap(a, b, steps: int = 100) -> float:
    """How much of the smaller of two seats lies inside the other, from 0 to 1. Counted on a grid of points."""
    xs, ys = [x for x, _ in (*a, *b)], [y for _, y in (*a, *b)]
    grid = [
        (min(xs) + (i + 0.5) * (max(xs) - min(xs)) / steps, min(ys) + (j + 0.5) * (max(ys) - min(ys)) / steps)
        for i in range(steps)
        for j in range(steps)
    ]
    in_a, in_b = [inside(p, a) for p in grid], [inside(p, b) for p in grid]
    smaller = min(sum(in_a), sum(in_b))
    return sum(1 for one, other in zip(in_a, in_b, strict=True) if one and other) / smaller if smaller else 0.0


def shape_names(drawn: float, camera: float) -> tuple[str, str]:
    """Two picture shapes (width / height) in words. The seat editor shrinks the picture, so the drawn size in pixels
    is one nobody has seen: a 1280x720 camera's seat map says 960x540."""

    def name(ratio: float, digits: int = 2) -> str:
        known = [n for n, r in SHAPES.items() if abs(ratio / r - 1) <= MAX_ASPECT_DIFF / 2]
        return known[0] if known and digits == 2 else f"{ratio:.{digits}f}:1"

    names = name(drawn), name(camera)
    return names if names[0] != names[1] else (name(drawn, 4), name(camera, 4))


def newest_download(folder: Path | None = None) -> Path:
    """The browser calls a second download "seats (1).json", so a fixed name would load the old one."""
    folder = folder or Path.home() / "Downloads"
    try:
        found = [p for p in folder.iterdir() if p.name.startswith("seats") and p.suffix == ".json"]
        return max(found, key=lambda p: p.stat().st_mtime)
    except ValueError:
        raise ValueError(f"there is no seats.json in {folder}. Click Download seats.json in the app first") from None
    except PermissionError:  # a Mac asks once whether the terminal may read Downloads, and "Don't Allow" ends here
        raise ValueError(
            f"this computer does not let {camera_app()} read {folder}. Mac: System Settings > Privacy & Security > "
            f"Files & Folders, switch on Downloads for {camera_app()}. Or name the file: --seats path/to/seats.json"
        ) from None
    except FileNotFoundError:
        raise ValueError(f"there is no folder {folder}. Name the file: --seats path/to/seats.json") from None


def remember_camera(index: int) -> None:
    """So the filming tools film the camera the demo showed, without anyone having to repeat --camera."""
    try:
        (BENCH_DIR / "camera.json").write_text(json.dumps({"camera": index}), encoding="utf-8")
    except OSError:
        pass  # only a convenience: filming then asks for camera 0, and says so


def screen_built() -> tuple[bool, str]:
    """Whether the screen is there and made from the code of now. When a build fails, the demo goes on with the old screen.
    The list is the one of frontend_build_stale in scripts/_common.sh."""
    if not DASHBOARD.is_file():
        return False, "The screen is not built yet. Go online and run scripts/run_bench.sh once"
    built = DASHBOARD.stat().st_mtime
    parts = ("src", "public", "index.html", "package.json", "package-lock.json", "vite.config.ts", "tsconfig.json", "tsconfig.app.json")
    for part in parts:
        start = REPO / "frontend" / part
        if any(p.stat().st_mtime > built for p in [start, *start.rglob("*")] if p.is_file()):
            return False, "The screen is older than its code. Go online, run scripts/run_bench.sh once, and see that it builds the screen"
    return True, "The screen is built"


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


def own_clip(asked: str) -> str:
    """The name of one of our own clips. A file dragged into the terminal window gives its whole path, so that works too."""
    name = Path(asked).name.removesuffix(".mp4")
    if (FOOTAGE / f"{name}.mp4").is_file():
        if re.fullmatch(r"[A-Za-z0-9_-]{1,120}", name):  # the app's own rule (runtime/factories.py)
            return name
        raise ValueError(f"rename {name}.mp4 first: only letters, numbers, - and _ in its name")
    have = sorted(p.stem for p in FOOTAGE.glob("*.mp4") if not p.name.endswith(".part.mp4"))
    if not have:
        raise ValueError(f"there are no clips in {FOOTAGE}")
    like = difflib.get_close_matches(name, have, 5, 0.5) or have[:5]
    raise ValueError(f"there is no clip called {name!r} in {FOOTAGE}. It has {len(have)}, for example {', '.join(like)}")


def clip_seats(name: str) -> Path | None:
    """The seats a clip was filmed with: its own file, else the one of its filming setup, else the webcam's."""
    setup = re.match(r"day\d+_setup\d+", name)
    owners = [name, *([setup[0]] if setup else [])]
    files = [*(FOOTAGE / f"{owner}_seats.json" for owner in owners), BENCH_DIR / "seats.json"]
    return next((path for path in files if path.is_file()), None)


def read_seats(path: Path):
    if path.is_dir():
        raise ValueError(f"{path} is a folder. Name the seats.json file itself")
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        raise ValueError(f"there is no file {path}") from None
    if size > MAX_SEAT_FILE:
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
        corners_fit = all(3 <= len(p) <= MAX_SEAT_CORNERS for p in drawn.values())
        if not all(map(math.isfinite, numbers)) or min(mw, mh) <= 0 or not corners_fit:
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ValueError("that is not a seat map (expected the seats.json the app or seats.html downloads)") from None
    if abs((mw / mh) / (width / height) - 1) > MAX_ASPECT_DIFF:
        was, now = shape_names(mw / mh, width / height)
        raise ValueError(
            f"the seat map was drawn on a {was} picture, but this camera gives a {now} picture ({width}x{height}). "
            f"Draw the seats again{RESET_HINT}"
        )
    seats = assign_seats(drawn, ids)
    for points in seats.values():
        check_shape(points, mw, mh)
    if any(overlap(a, b) > MAX_SEAT_OVERLAP for a, b in itertools.combinations(seats.values(), 2)):
        raise ValueError("two seats cover the same place. Draw one box around each chair")
    cam["seat_regions"] = {i: scale(p, width / mw, height / mh) for i, p in seats.items()}
    return cfg


def model_report(directory: Path | None = None) -> list[str]:
    """One line per trained model: ready, not there yet, or there but refused (and why)."""
    from app.vision.belt import BELT_MODEL_FILE, create_belt_classifier
    from app.vision.detectors import detector_candidates
    from app.vision.model_table import BY_FILENAME, allow_unverified, verify_cached
    from app.vision.paths import models_dir
    from app.vision.phone_classifier import PHONE_MODEL_FILE, get_phone_classifier
    from app.vision.pose import POSE_MODEL_FILE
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
    again = "or its file is damaged. Go online and start the demo again to download it"
    if not any(c.usable for c in detector_candidates(folder)):
        lines.append(f"  People: MODEL MISSING, so nobody will be seen, {again}")
    if verify_cached(folder / POSE_MODEL_FILE, BY_FILENAME[POSE_MODEL_FILE]) and not (
        allow_unverified() and (folder / POSE_MODEL_FILE).is_file()
    ):
        lines.append(f"  Hands: MODEL MISSING, so the app takes no close look at the hands and misses more phones, {again}")
    return lines


# The app runs on this computer. A proxy setting (a school or office network, some VPN tools) must never get these
# requests: the launcher then waited a minute for an app that had long been up, and said "The app did not start".
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# What the demo runs. The gate file is in it because its limits decide which words the trained models may use.
THE_APP = ("backend/app", "backend/requirements.txt", "config", "frontend/src", "frontend/dist", "scripts/bench.py", "training/eval/gate.json")


def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def model_fingerprints() -> dict[str, str] | None:
    """{file: start of its SHA-256} of the trained models in this computer's models folder at this moment.
    None when they cannot be read, whatever the reason: it is never worth stopping for."""
    try:
        from app.vision.belt import BELT_MODEL_FILE
        from app.vision.paths import models_dir
        from app.vision.phone_classifier import PHONE_MODEL_FILE
        from app.vision.restraint import RESTRAINT_MODEL_FILE

        folder = models_dir()
        files = [f for f in (RESTRAINT_MODEL_FILE, BELT_MODEL_FILE, PHONE_MODEL_FILE) if (folder / f).is_file()]
        return {f: fingerprint((folder / f).read_bytes()) for f in files}
    except Exception:  # anything at all: a missing package, a file that cannot be read, a broken models folder
        return None


def app_fingerprint() -> str | None:
    """Changes when the app's code does, also through an edit that nobody has committed. None when it cannot be read."""
    said = b""
    try:
        for place in THE_APP:
            start = REPO / place
            for path in sorted(start.rglob("*")) if start.is_dir() else [start]:
                name = path.relative_to(REPO)
                if path.is_file() and not any(part.startswith((".", "__pycache__")) for part in name.parts):
                    said += name.as_posix().encode() + b" " + hashlib.sha256(path.read_bytes()).digest()
    except OSError:
        return None
    return fingerprint(said)


def setup_now(seat_map: dict | None) -> dict:
    """What the demo would start with now. A rehearsal is only worth something for the setup it was done with."""
    seats = fingerprint(json.dumps(seat_map, sort_keys=True).encode()) if seat_map else "default halves"
    return {"models": model_fingerprints(), "app": app_fingerprint(), "seats": seats}


closed = threading.Event()  # the window was closed: nobody can answer a question any more


def disk_space() -> tuple[bool, str]:
    """(whether there is enough for a long demo, how much is left) on the disk that the event log is saved to. When that
    one is full, the app cannot keep its log, so it stops checking and says FAULT."""
    from delete_pictures import database  # the script next to this one

    folder = database().parent
    while not folder.is_dir():  # before the first start it is not there yet
        folder = folder.parent
    left = shutil.disk_usage(folder).free / 1e9
    return left >= LOW_DISK_GB, f"{left:.1f} GB of disk space left"


def closing_is_ctrl_c() -> None:
    """Closing the Terminal window stops this program like Ctrl+C does, so it still puts everything away first. Only the
    first signal does: a window that closes often sends two, and the second one would stop the putting away.
    Windows says SIGBREAK, and may end the program before anything is put away (never tried on a real one)."""
    names = [getattr(signal, n) for n in ("SIGTERM", "SIGHUP", "SIGBREAK") if hasattr(signal, n)]

    def close(*_) -> None:
        for name in names:
            signal.signal(name, signal.SIG_IGN)
        closed.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, signal.default_int_handler)
    for name in names:
        signal.signal(name, close)


def stay_awake(screen: bool = False) -> None:
    """Until this program ends, the laptop does not go to sleep by itself, and with ``screen`` the screen stays on too.
    A closed lid or an empty battery still stops it. Linux is left alone. Without this everything works all the same."""
    try:
        if sys.platform == "darwin":  # part of every Mac. -w: it ends by itself when this program does
            subprocess.Popen(["caffeinate", "-di" if screen else "-i", "-w", str(os.getpid())],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
        elif sys.platform == "win32":
            import ctypes

            always, system, display = 0x80000000, 1, 2
            ctypes.windll.kernel32.SetThreadExecutionState(always | system | (display if screen else 0))
    except OSError:
        pass


def quiet_when_closed() -> None:
    """When the Terminal window is gone, every print fails. Then print into nothing, so that the results are still saved."""
    if closed.is_set():
        nowhere = os.open(os.devnull, os.O_WRONLY)
        for stream in (1, 2):
            os.dup2(nowhere, stream)
        os.close(nowhere)


def note_start(port: int, token: str, setup: dict) -> None:
    try:
        (BENCH_DIR / f"running_{port}.json").write_text(json.dumps({"token": token, "setup": setup}), encoding="utf-8")
    except OSError:
        pass  # the demo itself does not need it: a rehearsal then says that it does not know what it ran with


def started_with(port: int) -> dict | None:
    """What the launcher started the app on this port with. None for any other program there: the app sends the token
    of its start with every answer, so an old note, or a copy that was started in another way, is not believed."""
    try:
        note = json.loads((BENCH_DIR / f"running_{port}.json").read_text(encoding="utf-8"))
        with LOCAL.open(f"http://127.0.0.1:{port}/api/health", timeout=2) as answer:
            return note["setup"] if answer.headers.get("X-Bench") == note["token"] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def wait_ready(base: str, server: subprocess.Popen, token: str, timeout_s: float = 60.0) -> bool:
    """True once OUR app answers. Another copy on the same port answers too, but without the token."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end and server.poll() is None:
        try:
            with LOCAL.open(f"{base}/api/health", timeout=2) as answer:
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


@contextlib.contextmanager
def without_chatter():
    """While this runs, the hand finder's start-up chatter is left out. Every other line comes through at once."""
    sys.stderr.flush()
    keep = os.dup(2)
    out = os.fdopen(os.dup(keep), "wb")
    read, write = os.pipe()
    messages = threading.Thread(target=pass_on, args=(os.fdopen(read, "rb"), out), daemon=True)
    messages.start()
    os.dup2(write, 2)
    os.close(write)
    try:
        yield
    finally:
        sys.stderr.flush()
        os.dup2(keep, 2)  # the last way into the pipe is closed, so the thread reads the rest and ends
        os.close(keep)
        messages.join(5)
        if not messages.is_alive():
            out.close()


def start_video(base: str, source: str) -> str | None:
    """Starts video mode. Returns an error message, or None when it worked."""
    body = json.dumps({"mode": "VIDEO", "video_source": source}).encode()
    req = urllib.request.Request(f"{base}/api/runs", body, {"Content-Type": "application/json"})
    try:
        with LOCAL.open(req, timeout=30):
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
    ap.add_argument("--camera", type=int, choices=range(10), metavar="0-9", help="default: the camera you used last, or 0")
    recorded = ap.add_mutually_exclusive_group()
    recorded.add_argument("--sample", help="play a sample clip instead of a webcam")
    recorded.add_argument("--clip", metavar="NAME", help="play one of our own clips from data/footage, with the seats it was filmed with")
    ap.add_argument("--seats", nargs="?", const="", metavar="FILE",
                    help="seat map to use from now on (without a FILE: the newest seats.json in Downloads)")  # fmt: skip
    ap.add_argument("--better-phones", action="store_true", help="larger detector: finds more phones, but is slower")
    ap.add_argument("--reset-seats", action="store_true", help="forget the saved seat map")
    ap.add_argument("--port", type=port_number, default=os.environ.get("PORT") or "8000")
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
            other = free_port(a.port)
            print(f"Port {a.port} is busy. Stop the other copy of the app, or add --port {other}.", file=sys.stderr)
            return 1

    own = {}
    if a.clip:
        try:
            a.sample = own_clip(a.clip)  # from here on a sample clip, only from another folder and with its own seats
        except ValueError as e:
            print(f"Cannot play that clip: {e}.", file=sys.stderr)
            return 1
        # Only this clip: the seats below are its own, and another clip would play with them (Demo controls can start one).
        own = {"CTD_SAMPLE_DATA_DIR": str(FOOTAGE), "CTD_ONLY_SAMPLE": a.sample}
    if a.camera is None:  # the command the screen gives after drawing the seats has no number in it
        a.camera = last_camera() or 0
        if a.camera and not a.sample:
            print(f"Camera {a.camera}, the one you used last. For the first camera, add --camera 0.", flush=True)
    source = f"sample:{a.sample}" if a.sample else f"webcam:{a.camera}"
    allow = "" if a.sample else " (if your computer asks for camera access, allow it)"
    print(f"Checking {source} ...{allow}", flush=True)
    try:
        size = probe(FOOTAGE / f"{a.sample}.mp4" if own else resolve_source(source)[1])
    except ValueError:  # a sample name that is really a path
        size = None
    if size is None and own:
        print(f"{FOOTAGE / a.sample}.mp4 cannot be played, so the file is damaged. Copy it again.", file=sys.stderr)
        return 1
    if size is None:
        clips = ", ".join(sorted(p.stem for p in sample_data_dir().glob("*.mp4"))) or "none"
        no_clip = f"No sample clip called {a.sample!r}. You have: {clips}."
        print(no_clip if a.sample else camera_help(a.camera), file=sys.stderr)
        return 1

    saved = BENCH_DIR / "seats.json"
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    if a.reset_seats and a.sample:
        uses = "one of our own clips uses the seats it was filmed with" if own else "a sample clip always uses the default seats"
        print(f"--reset-seats does nothing with {'--clip' if own else '--sample'}: {uses}. The webcam's seat map is kept.",
              file=sys.stderr)  # fmt: skip
    elif a.reset_seats:
        saved.unlink(missing_ok=True)
    seat_file = clip_seats(a.sample) if own else saved if saved.is_file() and not a.sample else None
    try:
        if a.seats is not None:
            seat_file = None  # until the new one is found: a failed search must not be blamed on the saved map
            seat_file = Path(a.seats).expanduser() if a.seats else newest_download()
        seat_map = read_seats(seat_file) if seat_file else None
        if seat_file and seat_map is None:
            raise ValueError(f"{seat_file} is empty. Download it again")
        cfg = build_config(yaml.safe_load(TEMPLATE.read_text(encoding="utf-8")), *size, seat_map)
        path = BENCH_DIR / f"webcam_bench_{a.port}.yaml"  # a second demo on another port must not get these seats
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        load_ride_config(path)  # the app's own checks, before anything starts
    except (OSError, ValueError, ConfigError) as e:
        # Name the file: with --seats alone it is "the newest seats*.json in Downloads", which may not be the one meant.
        named = "" if seat_file is None or str(seat_file) in str(e) else f" in {seat_file}"
        why = str(e).replace(RESET_HINT, ", or name another seat map with --seats") if own else e
        print(f"Seat map problem{named}: {why}.", file=sys.stderr)
        return 1
    if a.seats is not None and not a.sample:
        drawn_at = seat_file.stat().st_mtime
        saved.write_text(json.dumps(seat_map), encoding="utf-8")
        os.utime(saved, (drawn_at, drawn_at))  # so the next start still shows when it was drawn
    # Files copied from the shared folder have the date of the copy, so no date for a clip's own seats.
    seats = seat_file.name if own and seat_file and seat_file.parent == FOOTAGE else seat_age(seat_file)
    print(f"Picture {size[0]}x{size[1]}. Seats: {seats}.", flush=True)
    if own and a.seats is None and (seat_file is None or seat_file.parent != FOOTAGE):
        whose = "the default left / right halves" if seat_file is None else "the seats of the webcam demo"
        print(f"WARNING: this clip has no seat map of its own ({a.sample}_seats.json next to it), so it plays with {whose}. "
              "If the chairs are somewhere else in it, the words are wrong.", file=sys.stderr, flush=True)  # fmt: skip
    if own:
        print("This is a recording, and the screen says so. Show it to other people only if everyone in it agreed to that. "
              "The consent form of the filming days says those clips are not shown in public.", flush=True)  # fmt: skip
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
    enough, left = disk_space()
    if not enough:
        print(f"WARNING: only {left}. When the disk is full the demo stops checking and says FAULT. Free up some space.",
              file=sys.stderr, flush=True)  # fmt: skip
    # Now, not later: the app reads the models when it starts, and a file that is replaced after that is not in the demo.
    setup = None if a.sample else {**setup_now(seat_map), "camera": a.camera, "better_phones": bool(detector)}

    token = secrets.token_hex(8)
    env = {**os.environ, "CTD_RIDE_CONFIG": str(path), "CTD_AUTOSTART": "0", "CTD_CORS_ORIGINS": "", "CTD_PLAIN_PICTURE": "1", "CTD_ALLOW_WEBCAM": "0" if a.sample else "1", **detector, **own}
    base = f"http://127.0.0.1:{a.port}"  # not "localhost": a Mac may send that to another program over IPv6
    closing_is_ctrl_c()  # or the app would keep the camera and the port
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(a.port),
         "--no-proxy-headers", "--log-level", "warning", "--timeout-graceful-shutdown", "2", "--header", f"X-Bench:{token}"], cwd=REPO / "backend", env=env,
        stderr=subprocess.PIPE)  # fmt: skip
    messages = threading.Thread(target=pass_on, args=(server.stderr, sys.stderr.buffer), daemon=True)
    ran = False
    try:  # right away: from here on the app is stopped whatever happens
        messages.start()
        if not wait_ready(base, server, token):
            messages.join(1)  # so the app's own error comes first
            if server.poll() is None:  # still running, but silent (it is stopped below)
                print(f"The app did not answer on port {a.port} within a minute, so it is stopped now. "
                      "Run the same command again: a first start can be slow.", file=sys.stderr)  # fmt: skip
            else:
                print("The app did not start. Its error is above.", file=sys.stderr)
            return 1
        if err := start_video(base, source):
            print(f"The app started, but video did not: {err}", file=sys.stderr)
            return 1
        if setup:
            note_start(a.port, token, setup)
        url = f"{base}/?view=bench"
        built, why = screen_built()
        if not built and not a.no_browser:
            print(f"\nWARNING: {why}. Until then the screen may leave out new warnings.", file=sys.stderr, flush=True)
        print(f"\nBench demo: {url}\nUnvalidated models. Not a safety decision. Press Ctrl+C to stop.\n", flush=True)
        ran = True
        if not a.no_browser:
            webbrowser.open(f"{url}&start={token[:6]}")  # a new address each time: the browser may still keep an old screen
        return server.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(30)  # it signs the event log first, and that reads every picture of the run
            except subprocess.TimeoutExpired:
                server.kill()
        if messages.is_alive():
            messages.join(1)
        if ran:
            from delete_pictures import saved_line  # the script next to this one

            if saved := saved_line():
                print(saved, flush=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:  # Ctrl+C before the app runs, while it waits for the camera, say
        print("\nStopped.", file=sys.stderr)
        raise SystemExit(130) from None
