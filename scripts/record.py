"""Film training clips with the demo's own webcam, so Cam's models learn from the same picture the demo sees.

    .venv/bin/python scripts/record.py day1_setup03_bar-up                 # 20 seconds
    .venv/bin/python scripts/record.py day1_setup03_bar-half --seconds 30 --camera 1
    .venv/bin/python scripts/record.py backup --seconds 90                 # for demo day, in case the webcam fails

(Windows: .venv\\Scripts\\python.) Stop the demo first: only one program can use the webcam. Without --camera it films
the camera the demo last used, and says which one. Clips go to
data/footage/, which git ignores. There is no sound. Everyone in view must have signed the consent form.
Import a clip with training/data/import_footage.py and the same seats.json as the demo, if the camera did not move.
"""

from __future__ import annotations

import argparse
import datetime
import functools
import json
import re
import shutil
import sys
import time
from pathlib import Path

import bench  # the demo launcher next to this file: same way of opening the camera

FOLDER = bench.FOOTAGE
FPS = 10  # the import uses 1 or 2 pictures a second, so this is plenty
BACKUP = "backup"  # a clip of ourselves for demo day, in case the webcam fails: run_bench.sh --clip backup
NAME = re.compile(BACKUP + r"|day[0-9]+_setup[0-9]+_[a-z0-9-]+(_[a-z0-9-]+)*")
REDRAW = ": stop here, start the demo with --reset-seats, and do Step 2 of docs/team/JOSEPH.md"


class NoPicture(ValueError):
    """The camera gave no picture at all."""


def which_camera(asked: int | None) -> tuple[int, str | None]:
    """(the camera to film, a warning or None). Without --camera that is the one the demo last used: on a Mac the
    webcam is often not number 0, and filming the laptop's own camera by mistake looks fine until somebody watches."""
    last = bench.last_camera()
    if asked is None:
        return (0 if last is None else last), None
    if last is not None and asked != last:
        return asked, f"you are filming camera {asked}, but the demo last used camera {last}. Is this the camera you want?"
    return asked, None


def no_picture_help(camera: int) -> str:
    return bench.camera_help(camera) + "\n  - Is the demo still running? Stop it first."


def seats_line() -> tuple[str, str | None]:
    """(which seat map is used and when it was drawn, a warning when that was not today or None)."""
    path = bench.BENCH_DIR / "seats.json"
    line = f"Seats: {bench.seat_age(path)}."
    if datetime.date.fromtimestamp(path.stat().st_mtime) == datetime.date.today():
        return line, None
    return line, (
        "these seats were not drawn today. If the camera or the chairs were set up again since then, "
        "draw the seats again first (Step 2 of docs/team/JOSEPH.md)"
    )


def pictures_in(path: Path) -> int:
    """How many pictures this video says it has. 0 when it cannot be played."""
    import cv2

    video = cv2.VideoCapture(str(path))
    try:
        return int(video.get(cv2.CAP_PROP_FRAME_COUNT)) if video.read()[0] else 0
    finally:
        video.release()


def record(cap, path: Path, seconds: float, clock=time.monotonic, *, look=None) -> tuple[int, tuple[int, int]]:
    """Writes `seconds` of video at a steady FPS. Returns (pictures, size). Leaves no file behind when it fails.
    `look(picture, second)` sees one picture a second, before the video file makes it smoother."""
    import cv2
    import numpy as np

    part = path.with_name(path.stem + ".part.mp4")
    writer, size, count = None, None, 0
    before, changed = None, 0.0  # the last picture that was different, and when it came
    done = False
    try:
        start = last_ok = clock()
        while count < round(seconds * FPS):
            ok, frame = cap.read()
            now = clock()
            if not ok or frame is None:
                if now - last_ok > 2:
                    raise RuntimeError("the camera stopped sending pictures")
                time.sleep(0.02)
                continue
            if now - last_ok > 1:
                raise RuntimeError("the picture froze for more than a second")
            last_ok = now
            if size and size != (frame.shape[1], frame.shape[0]):  # the video file would leave these out without a word
                raise RuntimeError("the picture changed its size. Do not turn the camera while it films")
            if before is None or not np.array_equal(before, frame):  # a live camera always has noise
                before, changed = frame, now
            elif now - changed > 1 and readable(frame):
                raise RuntimeError("the camera keeps sending the same picture. Is it paused?")
            if writer is None:
                size = (frame.shape[1], frame.shape[0])
                path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(part), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
                if not writer.isOpened():
                    raise RuntimeError("this computer cannot write mp4 files")
                start = now
            # A picture is due every 1/FPS s; a slow camera repeats one, so the clip keeps real time.
            while count < round(seconds * FPS) and now - start >= count / FPS:
                writer.write(frame)
                if look and count % FPS == 0:
                    look(frame, count // FPS)
                count += 1
        writer.release()
        if pictures_in(part) < count:  # OpenCV says nothing when the disk is full
            raise RuntimeError("the video file is not complete. Is the disk full?")
        done = True
    finally:
        if writer is not None:
            writer.release()
        if done:
            part.replace(path)
        else:
            part.unlink(missing_ok=True)
    return count, size


def readable(frame) -> bool:
    """False for a dark or covered picture, which may well stay the same: the backup clip covers the camera on purpose."""
    from app.vision.pipeline import PipelineSettings, cannot_read

    return not cannot_read(frame, PipelineSettings(), limits().system_health)


@functools.cache
def limits():
    from app.config import load_ride_config

    return load_ride_config(bench.REPO / "config" / "rides" / "webcam_bench.yaml").config


def seat_regions(width: int, height: int, seat_map: dict | None) -> dict:
    """The seats of the demo for this camera picture. No seat map: the default left / right halves."""
    import yaml

    template = yaml.safe_load(bench.TEMPLATE.read_text(encoding="utf-8"))
    config = bench.build_config(template, width, height, seat_map)
    return next(c for c in config["cameras"] if c["camera_id"] == bench.CAMERA_ID)["seat_regions"]


def saved_seats(width: int, height: int) -> dict:
    """The demo's saved seats, scaled to this camera. Raises ValueError when they do not fit it."""
    try:
        return seat_regions(width, height, bench.read_seats(bench.BENCH_DIR / "seats.json"))
    except ValueError as e:  # the launcher's advice names an option only the launcher has
        raise ValueError(str(e).replace(bench.RESET_HINT, REDRAW)) from None


def keep_backup_seats(seats: dict, size: tuple[int, int]) -> None:
    """The backup clip gets its own copy of the seats: the demo's may be drawn again before the clip is needed."""
    drawn, own = bench.BENCH_DIR / "seats.json", FOLDER / f"{BACKUP}_seats.json"
    if seats:
        shutil.copy2(drawn, own)
    elif not drawn.is_file():  # the demo runs with the default halves, so the clip was filmed for them
        own.write_text(json.dumps({"width": size[0], "height": size[1], "seats": seat_regions(*size, None)}), encoding="utf-8")
    else:
        own.unlink(missing_ok=True)  # of an older backup clip: with this one its boxes lie in the wrong places
        print("WARNING: the saved seats do not fit this camera, so this backup has no seats and its words would be wrong. "
              "Draw the seats again (Step 2 of docs/team/JOSEPH.md), delete this clip and film it again.",
              file=sys.stderr)  # fmt: skip
        return
    print("Try it now: scripts/run_bench.sh --clip backup")


def picture_problem(frame, seats: dict) -> str | None:
    """Why the demo could not read this picture or one of these seats, or None when it is fine."""
    import numpy as np

    from app.vision.overlay import view_problem
    from app.vision.pipeline import PipelineSettings, VideoSource, picture_quality

    health = limits().system_health
    gray, light, smooth, block = picture_quality(frame, PipelineSettings())
    if why := view_problem(light, health.min_lighting_score, float(smooth.mean()), health.max_global_occlusion):
        return why
    for name, points in seats.items():
        share, _ = VideoSource._seat_occlusion(smooth, np.array(points), gray.shape[1] / frame.shape[1], block)
        if share >= limits().confidence.max_occlusion_fraction:
            return f"seat {name} is blocked from view, or it looks too plain"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Film one training clip with the demo's webcam.")
    ap.add_argument("name", help="like day1_setup03_bar-up or day1_setup03_bar-down_belt-off. Never a person's name")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--camera", type=int, choices=range(10), metavar="0-9", help="default: the camera the demo last used")
    ap.add_argument("--wait", type=int, default=5, help="seconds to get ready")
    # film_day.py films a whole setup: it says which camera and seats once, and its clips must fit the setup's seat map.
    # The value is the size of the picture when the setup started, like 1280x720.
    ap.add_argument("--setup-clip", metavar="SIZE", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if not NAME.fullmatch(a.name):
        ap.error("the name must look like day1_setup03_bar-up (small letters, numbers and dashes)")
    if not 1 <= a.seconds <= 600:
        ap.error("--seconds must be between 1 and 600")
    path = FOLDER / f"{a.name}.mp4"
    if path.exists():
        print(f"{path} already exists. Use another setup number, or delete it first.", file=sys.stderr)
        return 1

    for half in sorted(FOLDER.glob("*.part.mp4")):  # the computer went off, or the window was closed too fast
        print(f"WARNING: half a clip of people is still there: {half}\nDelete it, unless another window is filming it now.",
              file=sys.stderr, flush=True)  # fmt: skip

    camera, other_camera = which_camera(a.camera)
    if other_camera and not a.setup_clip:
        print(f"WARNING: {other_camera}", file=sys.stderr, flush=True)
    cap = bench.open_camera(camera)
    try:
        size = bench.first_picture(cap)
        if size is None:
            print(no_picture_help(camera), file=sys.stderr)
            return 1
        if a.setup_clip and a.setup_clip != f"{size[0]}x{size[1]}":
            print(f"Not filmed: the camera gives a {size[0]}x{size[1]} picture now, but this setup started with {a.setup_clip}. "
                  "Is it still the same camera?", file=sys.stderr)  # fmt: skip
            return 1
        if not a.setup_clip:
            print(f"Filming camera {camera}, picture {size[0]}x{size[1]}.", flush=True)
        seats = {}
        if (bench.BENCH_DIR / "seats.json").is_file():
            try:
                seats = saved_seats(*size)
            except ValueError as e:
                if a.setup_clip:
                    print(f"Not filmed: {e}.", file=sys.stderr)
                    return 1
                print(f"WARNING: single seats are not checked: {e}. The clip is filmed anyway, but it cannot be "
                      "imported with this seat map.", file=sys.stderr)  # fmt: skip
            else:
                if not a.setup_clip:
                    line, old = seats_line()
                    print(line, flush=True)
                    if old:
                        print(f"WARNING: {old}.", file=sys.stderr, flush=True)
        else:
            print("No seat map yet, so single seats are not checked. Draw the seats in the demo first.")
        found = []

        def look(frame, second):
            if not found and (why := picture_problem(frame, seats)):
                found.append(f"{why} (at {second} s)")

        try:
            for left in range(a.wait, 0, -1):
                print(f"Recording starts in {left} ...", flush=True)
                end = time.monotonic() + 1
                while time.monotonic() < end:
                    cap.read()  # keeps old pictures from piling up in the camera
            ok, frame = cap.read()
            if ok and frame is not None and (why := picture_problem(frame, seats)):
                print(f"WARNING: {why}. Press Ctrl+C to stop and fix it.", file=sys.stderr, flush=True)
            now_do = "Do rows 2 to 8 of docs/DEMO_SCRIPT.md." if a.name == BACKUP else "Hold still."
            print(f"RECORDING for {a.seconds:.0f} seconds. {now_do}", flush=True)
            # Row 8 covers the camera on purpose, so a dark picture is no mistake in the backup clip.
            count, size = record(cap, path, a.seconds, look=None if a.name == BACKUP else look)
        except KeyboardInterrupt:
            print("\nStopped. Nothing was saved.", file=sys.stderr)
            return 1
        except RuntimeError as e:
            print(f"Nothing was saved: {e}. Try again.", file=sys.stderr)
            return 1
    finally:
        cap.release()
    print(f"Saved {path} ({count / FPS:.0f} s, {size[0]}x{size[1]}). Watch it before you film the next one.")
    if a.name == BACKUP:
        keep_backup_seats(seats, size)
    if found:
        print(f"WARNING: {found[0]}. The demo cannot read such a picture. Fix it, delete this clip and film it again.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    bench.closing_is_ctrl_c()  # or half a recording of people would stay behind
    bench.stay_awake(screen=True)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:  # Ctrl+C while it opens the camera or lets it go, so it does not say what was saved
        print("\nStopped.", file=sys.stderr)
        raise SystemExit(130) from None
