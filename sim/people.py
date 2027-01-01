"""Does the app count people right? Films people getting on and off with the simulator and compares with the truth.

    .venv/bin/python -m sim.people

Simulated people only: it shows that the counting works, not that the camera recognises every real person.
"""

from __future__ import annotations

import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "scripts")]

from sim.scene import Filming, Rig, State  # noqa: E402

FPS, PART_S, SETTLE_S = 5, 5, 2
_EMPTY, _BAG = State("up", "off", rider=False), State("up", "off", lap_covered=True, rider=False)
_SITS, _READY = State("up", "off"), State("down", "on")
# what happens, left chair, right chair, people on each chair
PARTS = (
    ("both sit", _SITS, _SITS, (1, 1)),
    ("the right one gets off", _SITS, _EMPTY, (1, 0)),
    ("nobody", _EMPTY, _EMPTY, (0, 0)),
    ("only the right one", _EMPTY, _SITS, (0, 1)),
    ("a jacket on the left chair", _BAG, _SITS, (0, 1)),
    ("a jacket, and nobody", _BAG, _EMPTY, (0, 0)),
    ("both, bars down", _READY, _READY, (1, 1)),
)


def frames(setup: int):
    """(picture, second, which part)"""
    film, n = Filming(Rig(3, 4 + setup), 7000 + setup), 0
    for i, (_, left, right, _) in enumerate(PARTS):
        for _ in range(PART_S * FPS):
            yield film.picture([left, right], n / FPS)[0], n / FPS, i
            n += 1


def check(setup: int) -> tuple[int, int, Counter]:
    """(right, all, wrong ones) over every chair in every picture, without the first two seconds after a change."""
    import bench
    import check_clips

    from app.vision.pipeline import PipelineSettings, VideoSource

    rig = Rig(3, 4 + setup)
    seats = {"width": rig.cam.w, "height": rig.cam.h, "seats": rig.seats()}
    settings = PipelineSettings(load_shedding=False, pose_budget_ms=1e9, hand_crop_budget_ms=1e9)
    source = VideoSource(check_clips.ride_config(seats, rig.cam.w, rig.cam.h), bench.CAMERA_ID, "sample:..", loop=False, settings=settings, **check_clips.load_models())  # fmt: skip
    right, total, wrong = 0, 0, Counter()
    for picture, t, part in frames(setup):
        source._process(picture, t, t, t)
        if t - part * PART_S < SETTLE_S:
            continue
        for seat, truth in zip(source.latest_overlay.seats, PARTS[part][3], strict=True):
            total += 1
            if bool(seat.occupant) == bool(truth):
                right += 1
            else:
                wrong[PARTS[part][0]] += 1
    return right, total, wrong


def main() -> int:
    with Pool(3) as pool:
        results = pool.map(check, range(3))
    right, total = sum(r[0] for r in results), sum(r[1] for r in results)
    print(f"Simulated people: {right} of {total} chairs counted right, with {len(results)} pairs of people.")
    for name, n in sum((r[2] for r in results), Counter()).items():
        print(f"  wrong {n} times: {name}")
    return 0 if right == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
