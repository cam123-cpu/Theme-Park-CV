"""One clip that plays the demo script (docs/DEMO_SCRIPT.md, rows 2 to 9) in the simulator, with what is true at every moment.

    .venv/bin/python -m sim.story --out data/footage/sim_demo.mp4
    .venv/bin/python scripts/bench.py --clip sim_demo

The people are new: they are in none of the training or test clips."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .film import DATES
from .scene import BAR_ANGLE, Filming, Rig, State

FPS = 10
S = State
# (seconds, what happens, seat 1, seat 2). "dark" covers the camera.
STORY = [
    (8, "Nobody has put the bar down", S("up", "off"), S("up", "off")),
    (7, "Seat 1: bar halfway, belt on", S("halfway", "on"), S("up", "off")),
    (7, "Seat 1: bar down, belt OFF", S("down", "off"), S("halfway", "off")),
    (8, "Both: bar down, belt on", S("down", "on"), S("down", "on")),
    (8, "Seat 2: jacket over the lap", S("down", "on"), S("down", "covered", lap_covered=True)),
    (8, "Seat 1: phone in the hand", S("down", "on", "phone_up"), S("down", "on")),
    (8, "Phone away", S("down", "on"), S("down", "on")),
    (6, "dark", S("down", "on"), S("down", "on")),
    (10, "All good again", S("down", "on"), S("down", "on")),
]
MOVE_S = 1.2  # a bar takes this long to move


def moment(t: float) -> tuple[int, list[State], bool]:
    """Which part of the story it is, both seats, and whether this is a change (then no reading is right or wrong yet)."""
    start = 0.0
    for i, (seconds, *_) in enumerate(STORY):
        if t < start + seconds or i == len(STORY) - 1:
            break
        start += seconds
    now, into = list(STORY[i][2:]), t - start
    if i and into < MOVE_S:
        for k, old in enumerate(STORY[i - 1][2:]):
            if old.bar != now[k].bar:
                share = into / MOVE_S
                now[k] = replace(now[k], bar=BAR_ANGLE[old.bar] * (1 - share) + BAR_ANGLE[now[k].bar] * share)
    return i, now, into < MOVE_S


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=3, help="the same mock seat as the training clips")
    ap.add_argument("--people", type=int, default=9001)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rig = Rig(a.seed, 4)  # a fourth day: the room and the camera are new too
    place = Filming(rig, a.people)
    w = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (rig.cam.w, rig.cam.h))
    for k in range(sum(p[0] for p in STORY) * FPS):
        i, now, _ = moment(k / FPS)
        img, _, _ = place.picture(now, k / FPS)
        if STORY[i][1] == "dark":
            img = np.clip(place.rng.normal(14, 3, img.shape), 0, 255).astype(np.uint8)
            cv2.putText(img, "SIMULATION", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 2)
        w.write(img)
    w.release()
    note = {"width": rig.cam.w, "height": rig.cam.h, "seats": rig.seats(), "filmed_on": DATES[3], "empty_seat": None}
    a.out.with_name(a.out.stem + "_seats.json").write_text(json.dumps(note))
    print(f"{a.out}: {sum(p[0] for p in STORY)} seconds")


if __name__ == "__main__":
    main()
