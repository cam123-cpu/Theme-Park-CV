"""Undo an import: take one filming day, or one clip, out of all three lists (restraint, belt, phone).

    .venv/bin/python training/data/undo_import.py --day 2027-01-05 --ride mock-seat
    .venv/bin/python training/data/undo_import.py --clip 0123456789        (or the video file itself)

(Windows: .venv\\Scripts\\python.) For a wrong date, split, ride or camera. Afterwards import the clips again the
right way. Close the label tool first: it writes the same lists.

It shows what goes and asks first. The labels of those pictures go too, also the ones a person confirmed. Pictures
that a person excluded are printed, because the next import does not know about them: exclude them again (x).
Only our own footage can be taken out. The picture files stay on this computer; without a list nothing uses them.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import common as C

SOURCE = "own_footage"
TASKS = ("restraint", "belt", "phone")


def find(day: str | None = None, ride: str | None = None, clip: str | None = None) -> dict[str, list[dict]]:
    """The records of that day (of one ride) or that clip, per list."""

    def hit(r: dict) -> bool:
        if r.get("source") != SOURCE:
            return False
        if clip is not None:
            return r.get("clip_id") == clip
        return r.get("capture_day") == day and ride in (None, r.get("ride_id"))

    return {t: [r for r in C.read_manifest(t) if hit(r)] for t in TASKS}


def take_out(found: dict[str, list[dict]]) -> None:
    for task, recs in found.items():
        if recs:
            ids = {r["id"] for r in recs}
            C.write_manifest(task, [r for r in C.read_manifest(task) if r["id"] not in ids])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--day", type=lambda s: date.fromisoformat(s).isoformat(), help="filming day, YYYY-MM-DD")
    what.add_argument("--clip", help="the clip_id that import_footage.py printed, or the video file")
    ap.add_argument("--ride", help="only this ride's pictures of that day")
    ap.add_argument("--yes", action="store_true", help="do not ask")
    a = ap.parse_args(argv)
    if a.clip and a.ride:
        ap.error("--ride goes with --day")
    clip = C.sha256_bytes(Path(a.clip).read_bytes())[:10] if a.clip and Path(a.clip).is_file() else a.clip

    found = find(a.day, a.ride, clip)
    every = [r for recs in found.values() for r in recs]
    if not every:
        print(f"Nothing found for {a.day or a.clip}. Nothing was changed.", file=sys.stderr)
        return 1
    rides = sorted({str(r.get("ride_id")) for r in every})
    if a.day and len(rides) > 1:
        print(f"That day has several rides ({', '.join(rides)}). Say which one with --ride. Nothing was changed.",
              file=sys.stderr)  # fmt: skip
        return 1

    print("This takes out of the lists:")
    for group, split in sorted({(str(r.get("group_id")), str(r.get("split"))) for r in every}):
        print(f"  {group} (in '{split}')")
    for task, recs in found.items():
        done = sum(r.get("label_source") == "human" for r in recs)
        print(f"  {task}: {len(recs)} pictures, {done} of them labelled by a person")
    gone = sorted({(str(r.get("clip_id")), r.get("clip_time_s") or 0, str(r.get("seat_id")), str(r["excluded"]))
                   for r in every if r.get("excluded")})  # fmt: skip
    if gone:
        print("A person excluded these. Exclude them again (x) after the next import, or they are used again:")
        for c, t, seat, why in gone:
            print(f"  clip {c}, second {t:g}, seat {seat} ({why})")
    if not a.yes:
        try:
            answer = input("Type yes to take them out: ")
        except EOFError:
            answer = ""
        if answer.strip().lower() != "yes":
            print("Nothing was changed.")
            return 1
    take_out(found)
    print("Done. Now import the clips again the right way.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
