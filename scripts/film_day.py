"""Films every training clip of one setup in order, then imports a whole day with the right labels.

    .venv/bin/python scripts/film_day.py film --day 1 --setup 1
    .venv/bin/python scripts/film_day.py import --day 1

(Windows: .venv\\Scripts\\python.) One "setup" is the same people, clothes and light. Stop the demo first and draw the
seats in it before you film. It films the camera the demo last used, and refuses when the seats do not fit that
camera's picture. Stop any time with q and run the same command again: it carries on where you were.
Day 1 is for training, day 2 for checking, day 3 for the final test. They must be three different dates.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import bench
import record

SPLIT = {1: "train", 2: "val", 3: "test"}
BAR = {"up": "OPEN", "halfway": "PARTIAL", "down": "CLOSED_UNVERIFIED"}  # file name -> label of import_footage.py
BELT = {"off": "UNBUCKLED", "on": "BUCKLED", "covered": "no_belt_visible"}
EVERY = {1: 4, 2: 4, 3: 2}  # seconds between imported pictures: the final test needs enough of every bar and belt state
LAP_COVERED = ("no_restraint_visible", "no_belt_visible")  # lap-bar label, belt label
# The 9 clips and file names of docs/FILMING.md. Every bar position comes with both belt states: if the belt were only
# ever off while the bar is up, the AI would look at the bar instead of the buckle.
# Then 2 clips in which nobody can see the belt. Without such pictures nobody knows what the AI says about a hidden belt,
# and a lap under a jacket must never read as closed or buckled.
SHOTS = {
    "bar-up_belt-off": "Bar UP, belt OFF",
    "bar-halfway_belt-off": "Bar HALFWAY, belt OFF",
    "bar-down_belt-off": "Bar DOWN, belt OFF",
    "bar-up_belt-on": "Bar UP, belt ON",
    "bar-halfway_belt-on": "Bar HALFWAY, belt ON",
    "bar-down_belt-on": "Bar DOWN, belt ON",
    "phone": "Bar DOWN, belt ON, PHONE in hand: low on the lap, raised to film, both hands",
    "no-phone": "Bar DOWN, belt ON, NO phone: move your empty hands, or hold a wallet",
    "mixed": "MIXED. Seat 1: bar UP, belt ON, phone in hand. Seat 2: bar DOWN, belt OFF, no phone",
    "bar-down_belt-covered": "Bar DOWN and in view. Belt HIDDEN: pull a jacket or hoodie over the whole belt, strap and buckle",
    "lap-covered": "Lap HIDDEN: lay a jacket or a bag over the lap, so that it covers the bar and the whole belt",
}
HANDS_WAIT_S = 60  # the hand finder needs a few seconds; nobody should wait longer between two clips
EMPTY = "empty_seat"  # in the note of a setup: the seat (1 or 2) without a rider, or null
CLIP = re.compile(
    r"day([1-3])_setup(\d+)_(?:bar-(up|halfway|down)_belt-(off|on|covered)|(lap-covered)|phone|no-phone|mixed)"
)


def seats_path(day: int, setup: int) -> Path:
    return record.FOLDER / f"day{day}_setup{setup:02d}_seats.json"


class NoDate(ValueError):
    """A seat map that somebody drew by hand for a clip from another camera (training/label_tool/seats.html)."""


def read_note(path: Path) -> dict:
    """The seat map of one setup plus its filming date. (The caller makes sure the file is there.)"""
    try:
        note = json.loads(path.read_text(encoding="utf-8"))
        if not note["seats"]:
            raise ValueError
        if "filmed_on" in note:
            datetime.date.fromisoformat(note["filmed_on"])
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError(f"{path} is damaged. Film that setup again under a new setup number") from None
    if "filmed_on" not in note:  # without it nobody can tell whether one real day ends up in two splits
        raise NoDate(f"{path} has no filming date, so film_day.py did not make it. Move it to another folder")
    return note


def ask_empty() -> int | None:
    """The seat that has no rider in this setup. check_clips.py needs to know: "No person detected" is right there."""
    while True:
        said = input("Who sits there? Enter = somebody in both seats, 1 = seat 1 stays empty, 2 = seat 2 stays empty: ").strip()
        if said.lower() == "q":
            raise EOFError
        if said in ("", "1", "2"):
            return int(said) if said else None


def start_setup(day: int, setup: int, today: str, camera_fits=lambda: None, empty: int | None = None) -> int | None:
    """Keeps the seat map with the clips it belongs to, and refuses mixes that would spoil the test. Returns the seat
    without a rider. ``empty`` says which one it is (0 = none); None = ask once, when the setup is new.
    `camera_fits()` raises ValueError when the drawn seats do not fit the camera: asked last, as it opens the camera,
    and before anything is written, so a setup is never started with seats its clips cannot be imported with."""
    for path in sorted(record.FOLDER.glob("day*_setup*_seats.json")):
        other = int(path.name[3])
        if other != day and read_note(path)["filmed_on"] == today:
            raise ValueError(f"today is already filming day {other}. Days 1, 2 and 3 must be different dates")
    drawn = bench.BENCH_DIR / "seats.json"
    if not drawn.is_file():
        raise ValueError("there is no seat map yet. Draw the seats in the demo first (JOSEPH.md, step 2)")
    seats = bench.read_seats(drawn)
    mine = seats_path(day, setup)
    old = read_note(mine) if mine.is_file() else None
    if old and (old["filmed_on"] != today or any(old.get(k) != seats.get(k) for k in ("width", "height", "seats"))):
        raise ValueError(f"setup {setup} was filmed on another date or with other seats. Use a new --setup number")
    camera_fits()
    if empty is None:
        empty = old.get(EMPTY) if old else ask_empty()
    note = {**seats, "filmed_on": today, EMPTY: empty or None}
    if note != old:
        mine.parent.mkdir(parents=True, exist_ok=True)
        mine.write_text(json.dumps(note), encoding="utf-8")
    return note[EMPTY]


def seat_order(seats: dict) -> list[str]:
    """The names in a seat map: seat 1 first, then seat 2, as the demo screen numbers them. A map that was drawn outside
    the app can list the right chair first."""
    import yaml

    template = yaml.safe_load(bench.TEMPLATE.read_text(encoding="utf-8"))
    camera = next(c for c in template["cameras"] if c["camera_id"] == bench.CAMERA_ID)
    in_order = bench.assign_seats(seats, sorted(camera["seat_regions"])).values()
    return [next(name for name, corners in seats.items() if corners is wanted) for wanted in in_order]


def hands_line(clip: Path, empty: int | None) -> str:
    """What to say about the hands in a clip that was just filmed. The phone model learns only from hand pictures, and
    the import is too late to notice: then everybody has gone home. It never stops the filming, whatever goes wrong."""
    m = CLIP.fullmatch(clip.stem)
    tool = [sys.executable, str(bench.REPO / "scripts" / "hands_in_clip.py"), str(clip), str(seats_path(int(m[1]), int(m[2])))]
    print("Looking for the hands in this clip ...", flush=True)
    try:
        done = subprocess.run(tool, cwd=bench.REPO, capture_output=True, timeout=HANDS_WAIT_S)
        said = json.loads(done.stdout.splitlines()[-1])
        if "error" in said:
            return f"The hands were not checked: {said['error']}. Look at the clip yourself."
        looks = said["looks"]
        counts = [said["seats"][name] for name in seat_order(read_note(seats_path(int(m[1]), int(m[2])))["seats"])]
    except subprocess.TimeoutExpired:
        return "The hands were not checked: it took too long. Look at the clip yourself."
    except (OSError, ValueError, IndexError, KeyError, TypeError, AttributeError):
        return "The hands were not checked: the hand finder stopped. Look at the clip yourself."
    seats = [(n, k) for n, k in enumerate(counts, 1) if n != empty]
    line = "Hands seen: " + ", ".join(f"seat {n} in {k} of {looks} pictures" for n, k in seats) + "."
    if few := [str(n) for n, k in seats if 2 * k < looks]:
        line = (f"WARNING: {line}\nThat is too few for seat {' and '.join(few)}: the phone model learns nothing without hands. "
                "Film it again (r) with head, shoulders and both hands in the picture.")  # fmt: skip
    return line


def film(a: argparse.Namespace) -> int:
    camera, other_camera = record.which_camera(a.camera)
    if other_camera:  # said first: it is the likely reason when the seats do not fit
        print(f"WARNING: {other_camera}", file=sys.stderr, flush=True)
    picture = []

    def camera_fits() -> None:
        size = bench.probe(camera)
        if size is None:
            raise record.NoPicture
        record.saved_seats(*size)
        picture.append(size)

    try:
        empty = start_setup(a.day, a.setup, datetime.date.today().isoformat(), camera_fits, a.empty)
    except record.NoPicture:
        print(record.no_picture_help(camera), file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Cannot film: {e}.", file=sys.stderr)
        return 1
    print(f"Filming camera {camera}, picture {picture[0][0]}x{picture[0][1]}.")
    line, old = record.seats_line()
    print(line, flush=True)
    if old:
        print(f"WARNING: {old}. Stop with q, draw them, and use a new --setup number.", file=sys.stderr, flush=True)
    print("Film only if everyone in view is an adult who signed the consent form. Both seats do the same, except in MIXED.")
    if empty:
        print(f"Seat {empty} stays empty in this setup. Move its bar and belt for every clip all the same. It has no phone. "
              "Not true? Stop with q and add --empty 0.")  # fmt: skip
    for n, (shot, words) in enumerate(SHOTS.items(), 1):
        name = f"day{a.day}_setup{a.setup:02d}_{shot}"
        path = record.FOLDER / f"{name}.mp4"
        if path.exists():
            print(f"{n}/{len(SHOTS)} {words}: already filmed.")
            continue
        while True:
            answer = input(f"\n{n}/{len(SHOTS)} {words}\nEnter = film, s = skip, q = stop: ").strip().lower()
            if answer == "q":
                print("Stopped. Run the same command again to carry on.")
                return 0
            if answer == "s":
                break
            if answer:
                continue
            if record.main([name, "--seconds", str(a.seconds), "--camera", str(camera),
                            "--setup-clip", "x".join(map(str, picture[0]))]) != 0:
                if bench.closed.is_set():
                    return 1
                continue
            if shot in ("phone", "no-phone"):
                print(hands_line(path, empty), flush=True)
            if input("Enter = keep it, r = film it again: ").strip().lower() != "r":
                break
            path.unlink()  # the clip this loop just made
    done = sum((record.FOLDER / f"day{a.day}_setup{a.setup:02d}_{s}.mp4").exists() for s in SHOTS)
    todo = "run this again for the missing clips, or" if done < len(SHOTS) else ""
    print(f"\nSetup {a.setup}: {done} of {len(SHOTS)} clips. Next: {todo} change clothes, light or people and use "
          f"--setup {a.setup + 1}.".replace("  ", " "))  # fmt: skip
    return 0


def suggestion(m: re.Match) -> list[str]:
    """The labels a clip's name stands for. Phone, no-phone and mixed clips get none: a person labels them by hand."""
    if m[3]:
        return ["--state", BAR[m[3]], "--belt-state", BELT[m[4]]]
    if m[5]:
        return ["--state", LAP_COVERED[0], "--belt-state", LAP_COVERED[1]]
    return []


def import_commands(day: int, consent_ref: str | None, ride: str, no_phone: bool = False, every: int = 4) -> list[list[str]]:
    """One import_footage.py command per clip. Raises ValueError before anything is imported. Without ``consent_ref`` every
    clip gets "consent-" and its own filming date: that is how the numbers on the forms of that date begin."""
    found = sorted(record.FOLDER.glob(f"day{day}_setup*.mp4"))
    if not found:
        raise ValueError(f"there are no clips of day {day} in {record.FOLDER}")
    if all(path.name.endswith(".part.mp4") for path in found):
        cut = ", ".join(path.name for path in found)
        raise ValueError(f"every recording of day {day} was cut off ({cut}). Delete them and film again")
    out, dates = [], set()
    for path in found:
        if path.name.endswith(".part.mp4"):  # Ctrl+C pressed twice, or the computer went off
            print(f"Skipped {path.name}: this recording was cut off. Delete it.")
            continue
        m = CLIP.fullmatch(path.stem)
        if not m:
            print(f"Skipped {path.name}: it was not filmed with film_day.py, so import it by hand.")
            continue
        seats = seats_path(day, int(m[2]))
        if not seats.is_file():
            print(f"Skipped {path.name}: {seats.name} is not next to it. If film_day.py filmed this setup, copy that file "
                  "from where the clip came from. If record.py filmed the clip, import it by hand.")  # fmt: skip
            continue
        try:
            filmed_on = read_note(seats)["filmed_on"]
        except NoDate:
            print(f"Skipped {path.name}: {seats.name} has no filming date, so film_day.py did not make it. Import the clip by "
                  "hand (docs/OWN_FOOTAGE.md).")  # fmt: skip
            continue
        dates.add(filmed_on)
        out.append([
            sys.executable, str(bench.REPO / "training" / "data" / "import_footage.py"), str(path),
            "--seats", str(seats), "--ride", ride, "--day", filmed_on, "--camera", "cam1",
            "--split", SPLIT[day], "--consent-ref", consent_ref or f"consent-{filmed_on}",
            "--fps", str(1 / every),
            *suggestion(m),
            *(["--no-phone"] if no_phone else []),
        ])  # fmt: skip
    if not out:
        raise ValueError(f"no clip of day {day} has a seat map of film_day.py. If film_day.py filmed that day, also copy the "
                         "..._seats.json files. If not, import the clips by hand (docs/OWN_FOOTAGE.md)")  # fmt: skip
    if consent_ref and len(dates) > 1:  # one number for all would also go to the pictures imported before
        raise ValueError(f"the clips of day {day} are from {len(dates)} dates ({', '.join(sorted(dates))}), and each date has its "
                         "own consent forms. Leave --consent-ref out: then every clip gets the number of its own date")  # fmt: skip
    return out


def hands_found(commands: list[list[str]]) -> str:
    """How many hand pictures the phone model gets from these clips. They are cut by themselves, only where the tool sees
    somebody's hands: a phone clip can give none, and nobody would notice before the training."""
    listed = bench.REPO / "training" / "data" / "phone_manifest.jsonl"
    lines = listed.read_text(encoding="utf-8").splitlines() if listed.is_file() else []
    found = Counter((r.get("clip_id"), r.get("seat_id")) for r in (json.loads(x) for x in lines if x.strip()))
    total, none = 0, []
    for command in commands:
        clip, note = Path(command[2]), read_note(Path(command[command.index("--seats") + 1]))
        clip_id = hashlib.sha256(clip.read_bytes()).hexdigest()[:10]  # as import_footage.py names a clip
        seats = {n: found[clip_id, seat] for n, seat in enumerate(seat_order(note["seats"]), 1)}
        total += sum(seats.values())
        if clip.stem.endswith("phone"):  # the phone and the no-phone clip: hands are what they are for
            none += [f"{clip.name}, seat {n}" for n, k in seats.items() if not k and n != note.get(EMPTY)]
    said = f"Hand pictures for the phone model: {total}."
    if none:
        said += ("\nWARNING: no hands were found here, so the phone model learns nothing from it:\n  " + "\n  ".join(none)
                 + ("\nFilm a phone clip again with a new --setup number: head, shoulders and both hands in the picture." if total
                    else "\nNot one clip gave any. If it says NO PHONE above, install pose first (it says how) and run this again."
                    " Otherwise film the phone clips again: head, shoulders and both hands in the picture."))  # fmt: skip
    return said


def import_day(a: argparse.Namespace) -> int:
    try:
        every = a.every or EVERY[a.day]
        commands = import_commands(a.day, a.consent_ref, a.ride, a.no_phone, every)
    except ValueError as e:
        print(f"Cannot import: {e}.", file=sys.stderr)
        return 1
    print(f"Taking one picture every {every} seconds." if every > 1 else "Taking one picture every second.")
    for n, command in enumerate(commands, 1):
        print(f"{n}/{len(commands)} {Path(command[2]).name}", flush=True)
        done = subprocess.run(command, cwd=bench.REPO, stderr=subprocess.PIPE)
        bench.pass_on(io.BytesIO(done.stderr), sys.stderr.buffer)  # without the hand finder's start-up chatter
        if done.returncode != 0:
            print("Stopped at this clip. Fix it and run the same command again: nothing is imported twice.", file=sys.stderr)
            return 1
    print(f"Imported {len(commands)} clips into '{SPLIT[a.day]}'. The labels are only suggestions: a person must confirm "
          "every picture with training/label_tool/server.py.")  # fmt: skip
    if not a.no_phone:
        print(hands_found(commands))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Film and import one day of training clips.")
    sub = ap.add_subparsers(dest="command", required=True)
    f = sub.add_parser("film", help="film every clip of one setup, one after the other")
    f.add_argument("--setup", type=int, required=True, choices=range(1, 100), metavar="1-99")
    f.add_argument("--seconds", type=int, default=20, choices=range(5, 121), metavar="5-120")
    f.add_argument("--camera", type=int, choices=range(10), metavar="0-9", help="default: the camera the demo last used")
    f.add_argument("--empty", type=int, choices=(0, 1, 2), help="the seat without a rider (0 = none), to correct your first answer")
    i = sub.add_parser("import", help="import every clip of one day with the labels from the file names")
    i.add_argument("--consent-ref", help="how the numbers on the consent forms begin, never a name (default: consent- and the "
                   "date the clip was filmed on)")  # fmt: skip
    i.add_argument("--ride", default="mock-seat")
    i.add_argument("--every", type=int, choices=(1, 2, 4), help="seconds between pictures (default: 4, and 2 for day 3, the "
                   "final test). A person confirms every picture, so start with that; a smaller number "
                   "later adds pictures and keeps confirmed labels")  # fmt: skip
    i.add_argument("--no-phone", action="store_true", help="only bar and belt pictures (if the importer asks for it)")
    for p in (f, i):
        p.add_argument("--day", type=int, required=True, choices=sorted(SPLIT))
    a = ap.parse_args(argv)
    try:
        return film(a) if a.command == "film" else import_day(a)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Run the same command again to carry on.")
        return 1


if __name__ == "__main__":
    bench.closing_is_ctrl_c()  # or half a recording of people would stay behind
    bench.stay_awake(screen=True)
    raise SystemExit(main())
