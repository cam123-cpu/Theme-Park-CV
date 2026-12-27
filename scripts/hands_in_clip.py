"""Counts in how many pictures of a clip the import would find somebody's hands, per seat.

film_day.py runs this right after a phone clip, while everybody is still there to film it again. It uses the import's
own code (training/data/import_footage.py), so a clip that looks fine here also gives hand pictures later.

    .venv/bin/python scripts/hands_in_clip.py data/footage/day1_setup01_phone.mp4 data/footage/day1_setup01_seats.json

Prints one line of JSON: {"looks": 10, "seats": {"C1-R1-S1": 9, "C1-R1-S2": 0}} or {"error": "why it could not check"}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "training" / "data"), str(REPO / "backend")]
EVERY_S = 2.0  # a clip of 20 seconds gives 10 pictures


def count(clip: Path, seats: Path) -> dict:
    import cv2
    import import_footage as importer

    from app.vision.calibration import CameraCalibration
    from app.vision.pipeline import PipelineSettings, fit_width

    camera = importer.load_camera(seats, None)
    detector, pose, why = importer.phone_tools()
    if why:
        return {"error": why}
    video = cv2.VideoCapture(str(clip))
    every = max(1, round((video.get(cv2.CAP_PROP_FPS) or 10) * EVERY_S))
    looks, found, number = 0, dict.fromkeys(camera.seat_regions, 0), 0
    while video.grab():
        if number % every == 0:
            ok, frame = video.retrieve()
            if ok:
                frame = fit_width(frame, PipelineSettings().max_width)
                calib = CameraCalibration(camera, frame.shape[1], frame.shape[0])
                hands = importer.wrist_crops(frame, calib, detector, pose)
                if isinstance(hands, tuple):  # a later version of the import also returns how many people it saw
                    hands = hands[0]
                looks += 1
                for seat in hands:
                    found[seat] += 1
        number += 1
    video.release()
    return {"looks": looks, "seats": found} if looks else {"error": "the clip cannot be played"}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    print(json.dumps(count(Path(argv[0]), Path(argv[1]))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
