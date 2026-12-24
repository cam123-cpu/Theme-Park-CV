"""Film training clips with the demo's own webcam, so Cam's models learn from the same picture the demo sees.

    .venv/bin/python scripts/record.py day1_setup03_bar-up                 # 20 seconds
    .venv/bin/python scripts/record.py day1_setup03_bar-half --seconds 30 --camera 1

(Windows: .venv\\Scripts\\python.) Stop the demo first: only one program can use the webcam. Clips go to
data/footage/, which git ignores. There is no sound. Everyone in view must have signed the consent form.
Import a clip with training/data/import_footage.py and the same seats.json as the demo, if the camera did not move.
"""

from __future__ import annotations

import argparse
import functools
import re
import sys
import time
from pathlib import Path

import bench  # the demo launcher next to this file: same way of opening the camera

FOLDER = bench.REPO / "data" / "footage"
FPS = 10  # the import uses 1 or 2 pictures a second, so this is plenty
NAME = re.compile(r"day[0-9]+_setup[0-9]+_[a-z0-9-]+(_[a-z0-9-]+)*")


def record(cap, path: Path, seconds: float, clock=time.monotonic, *, look=None) -> tuple[int, tuple[int, int]]:
    """Writes `seconds` of video at a steady FPS. Returns (pictures, size). Leaves no file behind when it fails.
    `look(picture, second)` sees one picture a second, before the video file makes it smoother."""
    import cv2

    part = path.with_name(path.stem + ".part.mp4")
    writer, size, count = None, None, 0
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
        done = True
    finally:
        if writer is not None:
            writer.release()
        if done:
            part.replace(path)
        else:
            part.unlink(missing_ok=True)
    return count, size


@functools.cache
def limits():
    from app.config import load_ride_config

    return load_ride_config(bench.REPO / "config" / "rides" / "webcam_bench.yaml").config


def saved_seats(width: int, height: int) -> dict:
    """The demo's saved seats, scaled to this camera. Raises ValueError when they do not fit it."""
    import yaml

    template = yaml.safe_load((bench.REPO / "config" / "rides" / "webcam_bench.yaml").read_text(encoding="utf-8"))
    config = bench.build_config(template, width, height, bench.read_seats(bench.BENCH_DIR / "seats.json"))
    return next(c for c in config["cameras"] if c["camera_id"] == bench.CAMERA_ID)["seat_regions"]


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
    ap.add_argument("--camera", type=int, default=0, choices=range(10), metavar="0-9")
    ap.add_argument("--wait", type=int, default=5, help="seconds to get ready")
    a = ap.parse_args(argv)
    if not NAME.fullmatch(a.name):
        ap.error("the name must look like day1_setup03_bar-up (small letters, numbers and dashes)")
    if not 1 <= a.seconds <= 600:
        ap.error("--seconds must be between 1 and 600")
    path = FOLDER / f"{a.name}.mp4"
    if path.exists():
        print(f"{path} already exists. Use another setup number, or delete it first.", file=sys.stderr)
        return 1

    cap = bench.open_camera(a.camera)
    try:
        size = bench.first_picture(cap)
        if size is None:
            print(bench.CAMERA_HELP.format(n=a.camera, app=bench.camera_app()), file=sys.stderr)
            print("  - Is the demo still running? Stop it first.", file=sys.stderr)
            return 1
        seats = {}
        if (bench.BENCH_DIR / "seats.json").is_file():
            try:
                seats = saved_seats(*size)
            except ValueError as e:
                print(f"WARNING: single seats are not checked: {e}.", file=sys.stderr)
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
            print(f"RECORDING for {a.seconds:.0f} seconds. Hold still.", flush=True)
            count, size = record(cap, path, a.seconds, look=look)
        except KeyboardInterrupt:
            print("\nStopped. Nothing was saved.", file=sys.stderr)
            return 1
        except RuntimeError as e:
            print(f"Nothing was saved: {e}. Try again.", file=sys.stderr)
            return 1
    finally:
        cap.release()
    print(f"Saved {path} ({count / FPS:.0f} s, {size[0]}x{size[1]}). Watch it before you film the next one.")
    if found:
        print(f"WARNING: {found[0]}. The demo cannot read such a picture. Fix it, delete this clip and film it again.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
