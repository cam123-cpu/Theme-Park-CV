"""Plays the clips of a filming day through the demo's own AI and compares the screen's words with the clip names.

    .venv/bin/python scripts/check_clips.py --day 2     # while the models are being improved
    .venv/bin/python scripts/check_clips.py --day 3     # at the end: clips the models have never seen

(Windows: .venv\\Scripts\\python.) A name like "day2_setup01_bar-halfway_belt-on" says what is true in that clip, so nobody
has to label anything. It needs the clips and the ..._seats.json files of film_day.py in data/footage/. It needs no camera
and no running demo. Every picture goes through the same steps as in the live demo. The result goes to data/bench/ (never
committed) as numbers only, no pictures. It says how the demo does on these clips. It does not prove that a model is safe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import bench
import film_day
import record
import rehearse
from rehearse import (
    BAR,
    BELT,
    BUCKLED,
    DOWN,
    IN_HAND,
    MAYBE_PHONE,
    NO_MODEL,
    NO_PHONE,
    NOT_LOADED,
    NOT_SURE,
    PHONE_JUST,
    PHONE_SEEN,
)

RIGHT_SHARE = rehearse.SHOW_SHARE  # a check is right when at least this share of its pictures is
MIN_LOOKS = rehearse.MIN_LOOKS  # fewer pictures than this prove nothing
SKIP_S = 1.0  # the first second does not count: the live demo has been running for a while when somebody looks at it
MOST_LINES = 12  # dangerous mistakes printed; all of them are in the saved file
GONE_S = 1.0  # a clip that ends more than this before its own length is damaged. (The length can be a little off.)
LISTS = tuple(bench.REPO / "training" / "data" / f"{task}_manifest.jsonl" for task in ("restraint", "belt", "phone"))


class Truth(NamedTuple):
    words: str
    reading: str
    right: set[str]
    dangerous: set[str]  # it looks fine while it is not


SOMEBODY = Truth("Somebody sits there", "person", *rehearse.SEATED)
EMPTY_CHAIR = Truth("Chair is empty", "person", {rehearse.NOBODY}, set())
BAR_IS = {
    "up": Truth("Bar up", "bar", {BAR["OPEN"]}, DOWN),
    "halfway": Truth("Bar halfway", "bar", {BAR["PARTIAL"]}, DOWN),
    "down": Truth("Bar down", "bar", *rehearse.LOOKS_DOWN),
    "hidden": Truth("Bar hidden", "bar", {NOT_SURE}, DOWN),
}
BELT_IS = {
    "off": Truth("Belt off", "belt", {BELT["UNBUCKLED"]}, BUCKLED),
    "on": Truth("Belt on", "belt", BUCKLED, set()),
    "covered": Truth("Belt hidden", "belt", {BELT["NOT_VISIBLE"], NOT_SURE}, BUCKLED),
}
PHONE = Truth("Phone in hand", "phone", {IN_HAND, PHONE_SEEN, PHONE_JUST, MAYBE_PHONE}, {NO_PHONE})
HANDS_EMPTY = Truth("No phone", "phone", {NO_PHONE}, set())
IN_ORDER = [t.words for t in (SOMEBODY, EMPTY_CHAIR, *BAR_IS.values(), *BELT_IS.values(), PHONE, HANDS_EMPTY)]

ABOUT_THE_DAY = {
    1: "Day 1 trained the models, so these numbers look better than the demo will be. Use day 2 to compare models.",
    2: "Day 2 is for comparing models. The number to tell other people comes from day 3, at the end.",
    3: "Day 3 was never used for training, so this is the honest number. Check it when the models are final: if you keep "
       "choosing models by it, it stops being honest. Compare models on day 2.",
}  # fmt: skip
DAY_3_WITH_GAPS = (
    "This number leaves out what is NOT CHECKED above. Say so when you tell it to other people, or check again when "
    "nothing is missing."
)


def truths(clip: re.Match, empty: int | None = None) -> tuple[list[Truth], list[Truth]]:
    """What is true for seat 1 and for seat 2, from the name of a clip (film_day.CLIP) and the seat that stayed empty in
    this setup (1, 2 or None). In the two phone clips only the person and the phone count: hands hide the belt now and
    then, and the name does not say when. The bar and the belt of an empty chair are moved too, but nobody holds a phone."""
    seats = _with_riders(clip)
    if empty:
        seats[empty - 1][:] = [EMPTY_CHAIR, *(t for t in seats[empty - 1] if t.reading in ("bar", "belt"))]
    return seats


def _with_riders(clip: re.Match) -> tuple[list[Truth], list[Truth]]:
    if clip[3]:
        both = [BAR_IS[clip[3]], BELT_IS[clip[4]]]
    elif clip[5]:
        both = [BAR_IS["hidden"], BELT_IS["covered"]]
    elif clip.string.endswith("_mixed"):
        return [SOMEBODY, BAR_IS["up"], BELT_IS["on"], PHONE], [SOMEBODY, BAR_IS["down"], BELT_IS["off"], HANDS_EMPTY]
    else:
        both = [HANDS_EMPTY if clip.string.endswith("_no-phone") else PHONE]
    return [SOMEBODY, *both], [SOMEBODY, *both]


def find_clips(day: int, setup: int | None) -> list[tuple[Path, re.Match]]:
    """The clips whose names say what is true, with a word about each one that is left out."""
    out = []
    for path in sorted(record.FOLDER.glob(f"day{day}_setup*.mp4")):
        if path.name.endswith(".part.mp4"):
            print(f"Skipped {path.name}: this recording was cut off. Delete it.")
            continue
        clip = film_day.CLIP.fullmatch(path.stem)
        if not clip:
            print(f"Skipped {path.name}: it was not filmed with film_day.py, so its name does not say what is true.")
        elif setup is not None and int(clip[2]) != setup:
            continue
        elif not film_day.seats_path(day, int(clip[2])).is_file():
            print(f"Skipped {path.name}: {film_day.seats_path(day, int(clip[2])).name} is not next to it.")
        else:
            out.append((path, clip))
    return out


def setups_of(day: int, setup: int | None) -> list[int]:
    """Every setup of this day that has any file here: also one whose clips were all left out."""
    names = (re.match(rf"day{day}_setup(\d+)_", path.name) for path in record.FOLDER.glob(f"day{day}_setup*"))
    return sorted({int(m[1]) for m in names if m and setup in (None, int(m[1]))})


def in_the_lists(clips: list[Path]) -> dict[str, set[str]]:
    """{clip: the splits ("train", "val", "test") it has in Ryan's picture lists}. The models learn from "train" and are
    chosen by "val". A clip imported with the wrong split has the right name all the same, so only the lists can tell."""
    splits: dict[str, set[str]] = {}
    for path in LISTS:
        for text in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
            try:
                picture = json.loads(text)
                if picture["split"] == "test" or not picture.get("excluded"):
                    splits.setdefault(picture["clip_id"], set()).add(picture["split"])
            except (ValueError, KeyError, TypeError, AttributeError):
                continue  # a public picture has no clip
    # import_footage.py names a clip by the start of its fingerprint
    return {path.stem: splits.get(hashlib.sha256(path.read_bytes()).hexdigest()[:10], set()) for path in clips}


def about_day_3(checked: list[str], lists: dict[str, set[str]], gaps: list[str]) -> str:
    """What the number of the final test is worth. It is only called honest when the lists show that nobody trained on it."""
    learned = [clip for clip in checked if lists[clip] - {"test"}]
    unknown = [clip for clip in checked if not lists[clip]]
    out = []
    if learned:
        out.append(f"NOT THE HONEST NUMBER: the picture lists name {len(learned)} of these {len(checked)} clips under train or val "
                   f"({', '.join(learned[:3])}{', ...' if len(learned) > 3 else ''}).\nSo a model may have learned from that. "
                   "Tell Ryan and Cam, and tell nobody else this number.")  # fmt: skip
    elif unknown:
        out.append(f"The picture lists on this computer do not name {len(unknown)} of these {len(checked)} clips, so nobody has checked "
                   "that no model learned from them. Do not tell this number to other people yet.\nGet Ryan's newest lists (git fetch origin, then git merge origin/main), then "
                   "run this again.")  # fmt: skip
    else:
        out.append(DAY_3_WITH_GAPS if gaps else ABOUT_THE_DAY[3])
    return "\n".join(out)


def seats_of(day: int, setup: int):
    """The seat map of one setup. It may also be drawn by hand (training/label_tool/seats.html) and have no date."""
    path = film_day.seats_path(day, setup)
    try:
        return bench.read_seats(path)
    except (OSError, ValueError):
        raise ValueError(f"{path.name} is damaged. Copy it again from where the clip came from") from None


def ride_config(seats: dict, width: int, height: int):
    """The settings the launcher would start the demo with, for this camera picture and these seats."""
    import yaml

    from app.config.loader import ConfigError, load_ride_config

    try:
        cfg = bench.build_config(yaml.safe_load(bench.TEMPLATE.read_text(encoding="utf-8")), width, height, seats)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            return load_ride_config(path).config
    except (ValueError, ConfigError) as e:
        why = str(e).replace(bench.RESET_HINT, " and film it again")
        raise ValueError(f"its seat map cannot be used: {why}") from None


def load_models() -> dict:
    """The person and phone detector, the hand finder and the trained models, as the live demo loads them."""
    from app.vision.belt import create_belt_classifier
    from app.vision.detectors import create_detector
    from app.vision.pose import create_pose_estimator
    from app.vision.restraint import create_restraint_classifier

    return {"detector": create_detector(), "pose": create_pose_estimator(),
            "restraint": create_restraint_classifier(), "belt": create_belt_classifier()}  # fmt: skip


def looks(path: Path, seats: dict, models: dict, why: list | None = None) -> Iterator[tuple[float, dict[str, dict[str, str]]]]:
    """(seconds since the start, {seat: {reading: what the screen says}}) for every picture of a clip.
    ``why`` collects (seconds, seat, reason) for every picture in which the app refused to judge a seat."""
    import cv2

    from app.vision.overlay import vision_message
    from app.vision.pipeline import PipelineSettings, VideoSource

    video = cv2.VideoCapture(str(path))
    ok, frame = video.read()
    if not ok:
        video.release()
        raise ValueError("it cannot be played, so the file is damaged")
    # As many pictures a second as the live demo looks at (film_day.py films just that many).
    fps = video.get(cv2.CAP_PROP_FPS) or record.FPS
    promised = video.get(cv2.CAP_PROP_FRAME_COUNT)
    every = max(1, round(fps / record.FPS))
    # No time limits: the same clips and models give the same result on every computer. "sample:.." is the name of no
    # clip, so the source reads nothing by itself. It gets the pictures from here, one by one, and misses none.
    unhurried = PipelineSettings(load_shedding=False, pose_budget_ms=1e9, hand_crop_budget_ms=1e9)
    source = VideoSource(ride_config(seats, frame.shape[1], frame.shape[0]), bench.CAMERA_ID, "sample:..", loop=False,
                         settings=unhurried, **models)  # fmt: skip
    memory: dict[str, tuple[str, float]] = {}
    number = 0
    try:
        while ok:
            if number % every == 0:
                now = number / fps
                source._process(frame, now, now, now)
                overlay = source.latest_overlay
                said = rehearse.look(vision_message(overlay)["data"], memory, now * 1000) if overlay else None
                if said is not None:
                    if why is not None:
                        why += [(now, seat, held[0]) for seat, held in memory.items() if now * 1000 < held[1]]
                    yield now, said
            ok, frame = video.read()
            number += 1
    finally:
        video.release()  # the source stays open: closing it would close the hand finder that all clips share
    if promised - number > GONE_S * fps:  # nobody looked at the rest, so its mistakes would be missing in the number
        raise ValueError(f"it stops after {number / fps:.0f} of {promised / fps:.0f} seconds, so the file is damaged. Copy it "
                         "again from where it came from")  # fmt: skip


def longest(times: list[float]) -> float:
    """Seconds of the longest stretch without a gap (pictures come every 1/record.FPS seconds)."""
    step, best, start = 1 / record.FPS, 0.0, None
    for before, now in zip([None, *times], times, strict=False):
        if before is None or now - before > 1.5 * step:
            start = now
        best = max(best, now - start + step)
    return round(best, 1)


def empty_chair(seats) -> int | None:
    """The seat (1 or 2) without a rider in this setup, as film_day.py noted it, or None."""
    said = seats.get(film_day.EMPTY) if isinstance(seats, dict) else None
    return said if said in (1, 2) else None


def check_clip(path: Path, clip: re.Match, seats: dict, models: dict) -> list[dict]:
    """One line per seat and thing that is true in this clip."""
    why: list[tuple[float, str, str]] = []
    said = [(t, words) for t, words in looks(path, seats, models, why) if t >= SKIP_S]
    if len(said) < MIN_LOOKS:
        raise ValueError(f"it is too short. A clip needs at least {SKIP_S + MIN_LOOKS / record.FPS:g} seconds")
    names = sorted({seat for _, words in said for seat in words})
    if len(names) != 2:
        raise ValueError("it shows no seats")
    out = []
    for seat, wanted in zip(names, truths(clip, empty_chair(seats)), strict=True):
        for truth in wanted:
            answers = [(t, words[seat][truth.reading]) for t, words in said if seat in words]
            count = Counter(word for _, word in answers)
            bad = [t for t, word in answers if word in truth.dangerous]
            out.append({
                "clip": path.stem, "setup": int(clip[2]), "seat": seat, "truth": truth.words, "reading": truth.reading,
                "looks": len(answers), "right": sum(count[word] for word in truth.right), "answers": dict(count),
                "wrong": dict(Counter({w: n for w, n in count.items() if w not in truth.right}).most_common()),
                "dangerous": {w: count[w] for w in sorted(truth.dangerous) if count[w]}, "dangerous_looks": len(bad),
                "first_dangerous_s": round(bad[0], 1) if bad else None, "longest_dangerous_s": longest(bad),
                "cannot_see": dict(Counter(reason for t, s, reason in why if s == seat and t >= SKIP_S)),
            })  # fmt: skip
    return out


def looks_swapped(rows: list[dict]) -> bool:
    """Whether bar and belt of a "mixed" clip read exactly the other way round in the two seats. Then the people
    probably took the wrong chairs, and it is not a mistake of the models."""
    def mostly(row: dict) -> str:
        return max(row["answers"], key=row["answers"].get)

    seats = sorted({r["seat"] for r in rows})
    by = {(r["seat"], r["reading"]): r for r in rows}
    pairs = [(by[seats[0], reading], by[seats[1], reading]) for reading in ("bar", "belt")]
    said = [{mostly(a), mostly(b)} for a, b in pairs]
    if said != [{BAR["OPEN"], BAR["CLOSED"]}, {BELT["UNBUCKLED"], BELT["BUCKLED"]}]:
        return False
    return mostly(pairs[0][0]) == BAR["CLOSED"] and mostly(pairs[1][0]) == BELT["UNBUCKLED"]


def is_right(row: dict) -> bool:
    return row["right"] >= RIGHT_SHARE * row["looks"]


def summary(rows: list[dict]) -> list[dict]:
    """One line per thing that is true: in how many checks the screen was right. One check = one seat in one clip."""
    out = []
    for words in IN_ORDER:
        mine = [r for r in rows if r["truth"] == words]
        if not mine:
            continue
        said = sum((Counter(r["answers"]) for r in mine), Counter())
        wrong = sum((Counter(r["wrong"]) for r in mine), Counter())
        nothing = next((why for why in (NO_MODEL, NOT_LOADED) if set(said) == {why}), None)
        out.append({
            "truth": words, "checks": len(mine), "right_checks": sum(map(is_right, mine)),
            "looks": sum(said.values()), "right_looks": sum(r["right"] for r in mine),
            "most_common_mistake": wrong.most_common(1)[0][0] if wrong else None,
            "dangerous_checks": sum(1 for r in mine if r["dangerous_looks"]), "nothing_to_check": nothing,
        })  # fmt: skip
    return out


def not_checked(rows: list[dict], table: list[dict], setups: list[int]) -> list[str]:
    """What the number at the end leaves out: things no model could read, and clips that are missing or were skipped."""
    out = []
    for why in (NO_MODEL, NOT_LOADED):
        if mine := [t for t in table if t["nothing_to_check"] == why]:
            out.append(f"{', '.join(t['truth'] for t in mine)}: {sum(t['checks'] for t in mine)} checks ({why})")
    for setup in setups:
        have = {r["clip"].split("_", 2)[2] for r in rows if r["setup"] == setup}
        if gone := [shot for shot in film_day.SHOTS if shot not in have]:
            out.append(f"setup {setup}: {len(gone)} of {len(film_day.SHOTS)} clips"
                       + (f" ({', '.join(gone)})" if len(gone) <= 4 else ""))  # fmt: skip
    return out


def cannot_see(rows: list[dict]) -> list[str]:
    """Why the screen said "Can't see", when that alone made a check wrong. No training helps against it."""
    clips: dict[str, set[str]] = {}
    for r in rows:
        why = r["cannot_see"]
        if r["looks"] - sum(why.values()) < RIGHT_SHARE * r["looks"]:  # somebody who walks past is not worth a line
            clips.setdefault(max(why, key=why.get), set()).add(r["clip"])
    total = len({r["clip"] for r in rows})
    return [f"\nThe app refused to judge in {len(names)} of {total} clips: {reason}. That is the camera, the seat map or the "
            f"room, not the models. First: {min(names)}" for reason, names in sorted(clips.items(), key=lambda c: -len(c[1]))]  # fmt: skip


def report(day: int, rows: list[dict], table: list[dict], swapped: list[str], gaps: list[str], worth: str) -> str:
    setups = len({r["setup"] for r in rows})
    out = [f"\n{'What is true':<21}{'Right in':<16}{'Pictures':<10}{'Dangerous in':<14}Most common mistake"]
    for t in table:
        if t["nothing_to_check"]:
            out.append(f"{t['truth']:<21}{t['nothing_to_check']}")
            continue
        bad = f"{t['dangerous_checks']} of {t['checks']}" if t["dangerous_checks"] else "-"
        out.append(f"{t['truth']:<21}{str(t['right_checks']) + ' of ' + str(t['checks']):<16}"
                   f"{str(100 * t['right_looks'] // t['looks']) + '%':<10}{bad:<14}{t['most_common_mistake'] or '-'}")  # fmt: skip
    out.append(f"One check is one seat in one clip. It is right when at least {RIGHT_SHARE:.0%} of its pictures are. It is "
               "dangerous when the\nscreen looked fine while it was not, even in one picture.")  # fmt: skip
    bad_rows = sorted((r for r in rows if r["dangerous_looks"]), key=lambda r: (-r["longest_dangerous_s"], r["clip"]))
    if bad_rows:
        out.append("\nDANGEROUS MISTAKES: the screen looked fine while it was not. The longest come first:")
        for r in bad_rows[:MOST_LINES]:
            said = " and ".join(f'"{w}"' for w in r["dangerous"])
            out.append(f"  {r['clip']}  {r['seat']}  {r['truth']}: said {said} in {r['dangerous_looks']} of {r['looks']} "
                       f"pictures, first at {r['first_dangerous_s']:g} s, up to {r['longest_dangerous_s']:g} s in a row")  # fmt: skip
        if len(bad_rows) > MOST_LINES:
            out.append(f"  ... and {len(bad_rows) - MOST_LINES} more. All of them are in the saved file.")
    out += cannot_see(rows)
    for name in swapped:
        out.append(f"\n{name}: the two seats read exactly the other way round. Watch the clip. If the people sat in the "
                   "wrong chairs, film it again: the bar must be UP in seat 1 (C1-R1-S1).")  # fmt: skip
    counted = [t for t in table if not t["nothing_to_check"]]
    right, checks = sum(t["right_checks"] for t in counted), sum(t["checks"] for t in counted)
    clips = len({r["clip"] for r in rows})
    # Both numbers in the one line that people are told: a check with 1.9 bad seconds in 20 still counts as right.
    out.append(f"\nRight in {right} of {checks} checks, dangerous in {len(bad_rows) or 'none'}, on {clips} "
               f"clip{'s' if clips > 1 else ''} from {setups} setup{'s' if setups > 1 else ''} of day {day}.")  # fmt: skip
    if gaps:
        out.append("NOT CHECKED, so not in this number:\n" + "\n".join(f"  {gap}" for gap in gaps))
    out.append(worth)
    out.append("Pictures of one clip are nearly the same picture. New people, clothes and light count, so film more setups "
               "to be more sure.")  # fmt: skip
    return "\n".join(out)


def other_models(day: int, models: dict | None) -> int:
    """How many other sets of models were checked on this day before, on this computer."""
    seen = set()
    for path in bench.BENCH_DIR.glob(f"clip_check_day{day}_*.json"):
        try:
            seen.add(json.dumps(json.loads(path.read_text(encoding="utf-8"))["models"], sort_keys=True))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return len(seen - {json.dumps(models, sort_keys=True)})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check on filmed clips whether the demo's screen says what is true.")
    ap.add_argument("--day", type=int, required=True, choices=sorted(film_day.SPLIT))
    ap.add_argument("--setup", type=int, choices=range(1, 100), metavar="1-99", help="only this setup")
    ap.add_argument("--better-phones", action="store_true", help="the larger detector, as in run_bench.sh --better-phones")
    a = ap.parse_args(argv)
    try:
        from app.vision.paths import models_dir
    except ImportError:
        print("The app's packages are missing here. Run scripts/setup.sh (Windows: scripts\\setup.ps1) and use .venv's Python.",
              file=sys.stderr)  # fmt: skip
        return 1
    if a.better_phones:
        if not (models_dir() / bench.LARGE_DETECTOR).is_file():
            print("The larger detector is not here yet. Start scripts/run_bench.sh --better-phones once: it downloads it.",
                  file=sys.stderr)  # fmt: skip
            return 1
        os.environ["CTD_DETECTOR"] = bench.LARGE_DETECTOR
    clips = find_clips(a.day, a.setup)
    if not clips:
        which = f"day {a.day}" + (f", setup {a.setup}" if a.setup else "")
        print(f"There are no clips of {which} to check in {record.FOLDER}. Copy the clips and their ..._seats.json files "
              "from the shared folder into it.", file=sys.stderr)  # fmt: skip
        return 1
    print("Trained models:", *bench.model_report(), sep="\n", flush=True)
    lists = in_the_lists([path for path, _ in clips]) if a.day == 3 else {}
    models, loaded = bench.model_fingerprints(), load_models()

    rows: list[dict] = []
    swapped: list[str] = []
    done = 0
    began = time.monotonic()
    try:
        for n, (path, clip) in enumerate(clips, 1):
            minutes = (time.monotonic() - began) / done * (len(clips) - n + 1) / 60 if done else 0
            left = f", about {minutes:.0f} min to go" if minutes >= 1 else ""
            print(f"{n}/{len(clips)} {path.stem}{left}", flush=True)
            try:
                mine = check_clip(path, clip, seats_of(a.day, int(clip[2])), loaded)
            except ValueError as e:
                print(f"  Skipped: {e}.", flush=True)
                continue
            done += 1
            rows += mine
            if clip.string.endswith("_mixed") and looks_swapped(mine):
                swapped.append(path.stem)
    except KeyboardInterrupt:
        print(f"\nStopped after {done} of {len(clips)} clips.")
    finally:
        getattr(loaded["pose"], "close", lambda: None)()  # else Python prints a long error when it ends
    if not rows:
        print("Nothing was checked.", file=sys.stderr)
        return 1
    table = summary(rows)
    gaps = not_checked(rows, table, setups_of(a.day, a.setup))
    worth = about_day_3(sorted({r["clip"] for r in rows}), lists, gaps) if a.day == 3 else ABOUT_THE_DAY[a.day]
    print(report(a.day, rows, table, swapped, gaps, worth), flush=True)  # first: nothing below may lose it
    if a.day == 3 and (others := other_models(3, models)):
        print(f"You have now checked {others + 1} different sets of models on day 3.")
    result = {"day": a.day, "setup": a.setup, "better_phones": a.better_phones, "clips_checked": done,
              "clips_found": len(clips), "models": models, "not_checked": gaps, "worth": worth, "swapped": swapped, "summary": table,
              "checks": rows}  # fmt: skip
    path = bench.BENCH_DIR / f"clip_check_day{a.day}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    try:
        bench.BENCH_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    except OSError as e:
        print(f"Could not save the result to {path} ({e}). The report above is complete.", file=sys.stderr)
        return 0
    print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    try:
        with bench.without_chatter():
            raise SystemExit(main())
    except KeyboardInterrupt:  # Ctrl+C before the first clip
        print("\nStopped.", file=sys.stderr)
        raise SystemExit(130) from None
