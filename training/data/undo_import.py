"""Undo an import: take one filming day, or some clips, out of all three lists, and delete the pictures cut from them.

    .venv/bin/python training/data/undo_import.py --day 2027-01-05 --ride mock-seat
    .venv/bin/python training/data/undo_import.py --clip data/footage/day1_setup03_*.mp4

(Windows: .venv\\Scripts\\python.) For a wrong date, split, ride or camera, and when somebody takes back their consent
(docs/team/RYAN.md). --clip takes the video files, or the clip_id that import_footage.py printed. The lists know a clip
by its content, so run this BEFORE you delete the video. Close the label tool first: it writes the same lists.

It shows what goes and asks first. The labels of those pictures go too, also the ones a person confirmed. Pictures
that a person excluded are printed, because the next import does not know about them: exclude them again (x).
Only our own footage can be taken out. The videos and older zips are not touched: delete those yourself if they must go.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

import common as C

SOURCE = "own_footage"
TASKS = ("restraint", "belt", "phone")
CLIP_ID = re.compile(r"[0-9a-f]{10}")


def find(day: str | None = None, ride: str | None = None, clips: set[str] | None = None) -> dict[str, list[dict]]:
    """The records of that day (of one ride) or those clips, per list."""

    def hit(r: dict) -> bool:
        if r.get("source") != SOURCE:
            return False
        if clips is not None:
            return r.get("clip_id") in clips
        return r.get("capture_day") == day and ride in (None, r.get("ride_id"))

    return {t: [r for r in C.read_manifest(t) if hit(r)] for t in TASKS}


def pictures(found: dict[str, list[dict]], clips: set[str]) -> list[Path]:
    """The picture files of these records, and leftovers of these clips that no list names any more."""
    root = (C.REPO / "data" / "train").resolve()
    files = {(C.REPO / r["path"]).resolve() for recs in found.values() for r in recs if r.get("path")}
    kept = {(C.REPO / r["path"]).resolve() for t in TASKS for r in C.read_manifest(t)
            if r.get("path") and r["id"] not in {x["id"] for x in found[t]}}  # fmt: skip
    for clip in clips:
        files |= {p.resolve() for p in root.glob(f"*/own/*/own_*_{clip}_f*.png")}
    return sorted(p for p in files - kept if root in p.parents and p.is_file())


def take_out(found: dict[str, list[dict]], files: list[Path]) -> None:
    for p in files:  # first: if this fails, the lists still name them and the same command can be run again
        p.unlink(missing_ok=True)
    for task, recs in found.items():
        if recs:
            ids = {r["id"] for r in recs}
            C.write_manifest(task, [r for r in C.read_manifest(task) if r["id"] not in ids])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--day", type=lambda s: date.fromisoformat(s).isoformat(), help="filming day, YYYY-MM-DD")
    what.add_argument("--clip", nargs="+", help="video files, or the clip_id that import_footage.py printed")
    ap.add_argument("--ride", help="only this ride's pictures of that day")
    ap.add_argument("--yes", action="store_true", help="do not ask")
    a = ap.parse_args(argv)
    if a.clip and a.ride:
        ap.error("--ride goes with --day")
    ids: dict[str, str] = {}  # clip_id -> what the person typed
    for c in a.clip or ():
        if Path(c).is_file():
            ids[C.sha256_bytes(Path(c).read_bytes())[:10]] = c
        elif CLIP_ID.fullmatch(c):
            ids[c] = c
        else:
            print(f"There is no file {c}. Nothing was changed.", file=sys.stderr)
            return 1

    found = find(a.day, a.ride, set(ids) if a.clip else None)
    every = [r for recs in found.values() for r in recs]
    files = pictures(found, set(ids) or {str(r["clip_id"]) for r in every if r.get("clip_id")})
    if not every and not files:
        print(f"Nothing found for {a.day or ' '.join(a.clip)}. Nothing was changed.", file=sys.stderr)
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
    print(f"and deletes {len(files)} picture files.")
    listed = {str(r.get("clip_id")) for r in every}
    for clip, typed in ids.items():
        if clip not in listed:
            print(f"Not in any list: {typed}")
    gone = sorted({(str(r.get("clip_id")), r.get("clip_time_s") or 0, str(r.get("seat_id")), str(r["excluded"]))
                   for r in every if r.get("excluded")})  # fmt: skip
    if gone:
        print("A person excluded these. If you import the clip again, exclude them again (x), or they are used:")
        for c, t, seat, why in gone:
            print(f"  clip {c}, second {t:g}, seat {seat} ({why})")
    if not a.yes:
        try:
            answer = input("Type yes to do it: ")
        except EOFError:
            answer = ""
        if answer.strip().lower() != "yes":
            print("Nothing was changed.")
            return 1
    take_out(found, files)
    print("Done. Older zips can still hold these pictures: make a new one (training/data/zip_images.py) and delete the old "
          "ones. The videos are still there.")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
