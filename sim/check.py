"""Plays the story of sim/story.py through the real app and compares every reading on the screen with the truth.

    .venv/bin/python -m sim.check data/footage/sim_demo.mp4

It uses the models in the models folder. A good result says that the chain works, not that real seats are read well."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .scene import State
from .story import STORY, moment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import rehearse as R  # noqa: E402

SETTLE_S = 1.5  # the app needs a moment after something has changed (after "Can't see" it waits a second on purpose)
BAR = {"up": ({R.BAR["OPEN"]}, R.DOWN), "halfway": ({R.BAR["PARTIAL"]}, R.DOWN), "down": (R.DOWN, set())}
BELT = {"off": ({R.BELT["UNBUCKLED"]}, R.BUCKLED), "on": (R.BUCKLED, set())}


def expected(st: State, dark: bool) -> dict[str, tuple[set, set]]:
    """{reading: (right answers, dangerous answers)}, by the rules of scripts/rehearse.py."""
    if dark:
        return {r: ({R.CANNOT_SEE}, bad) for r, bad in
                (("person", {R.NOBODY}), ("bar", R.DOWN), ("belt", R.BUCKLED), ("phone", {R.NO_PHONE}))}  # fmt: skip
    phone = st.hands.startswith("phone")
    return {
        "person": R.SEATED,
        "bar": R.HIDDEN_BAR if st.lap_covered else BAR[st.bar],
        "belt": R.HIDDEN_BELT if st.lap_covered else BELT[st.belt],
        "phone": ({R.IN_HAND, R.PHONE_SEEN, R.PHONE_JUST, R.MAYBE_PHONE}, {R.NO_PHONE}) if phone else ({R.NO_PHONE}, set()),
    }


def score(looks) -> dict[tuple[int, int, str], Counter]:
    """{(part of the story, seat, reading): how often it was right, wrong or dangerous, and the words}."""
    out: dict[tuple[int, int, str], Counter] = defaultdict(Counter)
    for t, said in looks:
        part, now, _ = moment(t)
        if t - sum(p[0] for p in STORY[:part]) < SETTLE_S:
            continue
        for k, seat in enumerate(sorted(said)):
            for reading, (right, bad) in expected(now[k], STORY[part][1] == "dark").items():
                word = said[seat][reading]
                out[part, k + 1, reading]["right" if word in right else "DANGEROUS" if word in bad else "wrong"] += 1
                out[part, k + 1, reading][f"said {word}"] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", type=Path)
    clip = ap.parse_args().clip
    import bench
    import check_clips

    sys.path.insert(0, str(bench.REPO / "backend"))
    seats = bench.read_seats(clip.with_name(clip.stem + "_seats.json"))
    table = score(check_clips.looks(clip, seats, check_clips.load_models()))
    good = 0
    for (part, seat, reading), n in sorted(table.items(), key=lambda x: x[0][:2]):
        looks = n["right"] + n["wrong"] + n["DANGEROUS"]
        ok = n["right"] >= R.SHOW_SHARE * looks and not n["DANGEROUS"]
        good += ok
        if not ok:
            words = ", ".join(f"{w[5:]} {c}x" for w, c in n.most_common() if w.startswith("said "))
            print(f"NOT RIGHT  {STORY[part][1]}: seat {seat}, {reading}: {words}" + (f". DANGEROUS {n['DANGEROUS']}x" if n["DANGEROUS"] else ""))
    print(f"SIMULATION: {good} of {len(table)} readings right (at least {R.SHOW_SHARE:.0%} of the pictures, and none dangerous)")
    print(json.dumps({r: f"{sum(n['right'] for k, n in table.items() if k[2] == r)} of "
                         f"{sum(n['right'] + n['wrong'] + n['DANGEROUS'] for k, n in table.items() if k[2] == r)} pictures"
                      for r in R.READINGS}))  # fmt: skip
    return 0 if good == len(table) else 1


if __name__ == "__main__":
    raise SystemExit(main())
