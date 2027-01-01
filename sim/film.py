"""Films the whole filming plan of docs/FILMING.md in the simulator: 3 days, with the file names of scripts/film_day.py.

    .venv/bin/python -m sim.film --out data/sim_footage

Every step after it is the real one: import, training, the test day, the demo. So it shows that the whole chain works
before anybody films. It does NOT show how well the AI reads real people and a real bar: only real footage can.
Use it in a copy of the project, never next to real footage: the import writes its pictures into the same lists."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from .scene import Filming, Rig, State

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

DATES = {1: "2027-01-05", 2: "2027-01-12", 3: "2027-01-19"}  # made up: the importer wants three dates
MIN_SEEN = {"buckle": 60, "belt": 150, "bar": 300, "phone": 120}  # pixels, or nobody could read it in the picture


def states(shot: str, k: int) -> list[State]:
    """What is true in picture ``k`` of a clip, for seat 1 and seat 2. Follows the words in film_day.SHOTS."""
    if shot == "phone":
        return [State(hands=("phone_low", "phone_up", "phone_both")[(k // 20 + s) % 3]) for s in (0, 1)]
    if shot == "no-phone":
        return [State(hands=("wave", "wallet", "on_bar")[(k // 20 + s) % 3]) for s in (0, 1)]
    if shot == "mixed":
        return [State("up", "on", "phone_low" if k // 20 % 2 else "phone_up"), State("down", "off")]
    if shot == "lap-covered":
        return [State("down", "covered", lap_covered=True) for _ in (0, 1)]
    bar, belt = shot.removeprefix("bar-").split("_belt-")
    return [State(bar, belt) for _ in (0, 1)]


def seen(ids: np.ndarray, names: list[str], seat_x: tuple[float, float]) -> dict[str, int]:
    """How many pixels of every thing are in view in this seat."""
    part = ids[:, int(seat_x[0]) : int(seat_x[1])]
    count = np.bincount(part.ravel(), minlength=len(names) + 1)[1:]
    out: dict[str, int] = {}
    for n, c in zip(names, count, strict=True):
        out[n] = out.get(n, 0) + int(c)
    return out


def film(job: tuple) -> str:
    """One clip. Every picture is checked: what the file name promises must really be in view."""
    out, seat, day, setup, shot, seconds, fps, unique = job
    cv2.setNumThreads(1)
    path = Path(out) / f"day{day}_setup{setup:02d}_{shot}.mp4"
    rig = Rig(seat, day)
    place = Filming(rig, 1000 * seat + 100 * day + setup)
    offset = 50.0 * sum(map(ord, shot)) % 997  # other movements in every clip
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (rig.cam.w, rig.cam.h))
    bad = []
    for k in range(round(seconds * fps)):
        if k % unique == 0:
            now = states(shot, round(k * 10 / fps))
            img, ids, names = place.picture(now, offset + k / fps)
            for st, corners in zip(now, rig.seats().values(), strict=True):
                got = seen(ids, names, (corners[0][0], corners[1][0]))
                want = {"bar": not st.lap_covered, "buckle": st.belt == "on", "phone": st.hands.startswith("phone")}
                bad += [f"{n}: {got.get(n, 0)} pixels" for n, yes in want.items() if yes and got.get(n, 0) < MIN_SEEN[n]]
                if st.belt == "covered" and got.get("buckle", 0) + got.get("belt", 0) > MIN_SEEN["buckle"]:
                    bad.append("the belt is not hidden")
        w.write(img)
    w.release()
    return f"{path.name}: {len(bad)} pictures do not show what they should, such as {bad[0]}" if bad else ""


def main() -> int:
    import film_day

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=3, help="which mock seat, room and people")
    ap.add_argument("--setups", type=int, nargs=3, default=(12, 5, 6), help="setups on day 1, 2 and 3")
    ap.add_argument("--days", type=int, nargs="+", default=(1, 2, 3), choices=(1, 2, 3))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for day in a.days:
        rig = Rig(a.seed, day)
        for setup in range(1, a.setups[day - 1] + 1):
            note = {"width": rig.cam.w, "height": rig.cam.h, "seats": rig.seats(), "filmed_on": DATES[day], "empty_seat": None}
            (a.out / f"day{day}_setup{setup:02d}_seats.json").write_text(json.dumps(note))
            # Day 1 is only imported, a picture every 4 seconds. Days 2 and 3 are also played in the app.
            jobs += [(a.out, a.seed, day, setup, s, 48 if day == 1 else 16, 10 if day == 1 else 8, 20 if day == 1 else 1) for s in film_day.SHOTS]
    start, wrong = time.time(), []
    with Pool(a.jobs) as pool:
        for i, said in enumerate(pool.imap_unordered(film, jobs), 1):
            wrong += [said] if said else []
            if i % 20 == 0 or i == len(jobs):
                print(f"{i} of {len(jobs)} clips, {time.time() - start:.0f} s", flush=True)
    print("\n".join(wrong) or "Every picture shows what its file name says.")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
