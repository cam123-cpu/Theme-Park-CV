"""Is the demo ready? Run this on demo day, before the audience comes. It only looks: it changes nothing.

    .venv/bin/python scripts/demo_day.py

(Windows: .venv\\Scripts\\python.) It takes your last rehearsals (scripts/rehearse.py) and checks that the demo is still
the one you rehearsed: the same trained models, seat map and app. So a model that arrived last night, or a pull this
morning, does not surprise you in front of people. Then it says which rows of docs/DEMO_SCRIPT.md to show, which to
leave out, and what is still to do. It is about the demo. It does not say that a model is accurate or safe.
"""

from __future__ import annotations

import json
import sys
import time

import bench
import delete_pictures
import record
import rehearse

MIN_BACKUP_S = 30  # record.py films 90 seconds: a much shorter clip cannot show the rows
FRESH_HOURS = 12  # on another day the light, the clothes and the place of the chairs are different
SAME = {"models": "the trained models", "seats": "the seat map", "app": "the app itself", "camera": "the camera number",
        "better_phones": "--better-phones"}  # fmt: skip
REHEARSE = ".venv/bin/python scripts/rehearse.py"
FILM = f".venv/bin/python scripts/record.py {record.BACKUP} --seconds 90"


def day_time(at: float) -> str:
    return time.strftime("%a %d %b %H:%M", time.localtime(at))


def rehearsals() -> list[dict]:
    """The saved results of scripts/rehearse.py, newest first."""
    found = []
    for path in bench.BENCH_DIR.glob("rehearsal_*.json"):
        try:
            # The time in the name, not that of the file: copying the project gives every file a new time.
            at = time.mktime(time.strptime(path.stem, "rehearsal_%Y%m%d_%H%M%S"))
            saved = json.loads(path.read_text(encoding="utf-8"))
            rows = {r["row"]: {"verdict": r["verdict"], "because": r["because"]} for r in saved["demo_rows"]}
            found.append({"at": at, "setup": saved["setup"], "rows": rows, "seats": saved["seats_judged"],
                          "other_seats": saved["seats_not_judged"], "lost_app": saved.get("lost_app", False)})  # fmt: skip
        except (OSError, ValueError, KeyError, TypeError):
            continue  # damaged, or from a version that did not save what it ran with
    return sorted(found, key=lambda r: r["at"], reverse=True)


def different(rehearsed: dict, now: dict) -> str:
    """What is not the same any more, in words. What cannot be read counts as different."""
    return ", ".join(words for key, words in SAME.items() if key in now and (now[key] is None or now[key] != rehearsed.get(key)))


def running() -> dict[int, dict]:
    """{port: what it was started with} of every webcam demo that runs on this computer now."""
    ports = [p.stem.removeprefix("running_") for p in bench.BENCH_DIR.glob("running_*.json")]
    return {int(p): setup for p in sorted(ports) if p.isdecimal() and (setup := bench.started_with(int(p)))}


def what_counts(runs: list[dict], now: dict, clock: float) -> tuple[list[dict], str | None]:
    """(the rehearsals that still say something about the demo of now, or none and why)."""
    if not runs:
        return [], f"You have not rehearsed yet. Start the demo, then run {REHEARSE} in a second window"
    last = runs[0]
    when = day_time(last["at"])
    if not last["setup"]:
        return [], f"In the rehearsal of {when} the demo was not started with scripts/run_bench.sh, or was restarted halfway. Start it, and rehearse again"
    if changed := different(last["setup"], now):
        return [], f"Changed since your rehearsal of {when}: {changed}. Restart the demo and rehearse again"
    fresh = [r for r in runs if clock - r["at"] <= FRESH_HOURS * 3600]
    if not fresh:
        return [], f"Your last rehearsal was on {when}. The light, the people and the chairs are different today: rehearse again"
    return [r for r in fresh if (r["setup"], r["seats"]) == (last["setup"], last["seats"])], None


def verdicts(runs: list[dict]) -> list[dict]:
    """For every row of the demo script the newest verdict in these rehearsals. So after a full rehearsal you can do one
    row again and skip the others. A row that failed before the newest one says so: it may fail again."""
    out = []
    for number, words, _ in rehearse.DEMO_ROWS:
        done = [r["rows"][number] for r in runs if r["rows"].get(number, {}).get("verdict", rehearse.NOT_DONE) != rehearse.NOT_DONE]
        newest = done[0] if done else {"verdict": rehearse.NOT_DONE, "because": None}
        failed = any(r["verdict"] == rehearse.DO_NOT for r in done[1:])
        out.append({"row": number, "do": words, **newest, "failed_before": failed})
    return out


def backup_clip() -> tuple[bool, str]:
    import cv2

    path = bench.FOOTAGE / f"{record.BACKUP}.mp4"
    if not path.is_file():
        return False, f"There is no backup clip for when the webcam fails. Stop the demo, then run {FILM}"
    again = f"Delete {path}, stop the demo, then run {FILM}"
    if (size := bench.probe(path)) is None:
        return False, f"The backup clip cannot be played. {again}"
    seats = path.with_name(f"{record.BACKUP}_seats.json")
    if not seats.is_file():
        return False, f"The backup clip has no seats of its own, so its words may be wrong. {again}"
    try:
        record.seat_regions(*size, bench.read_seats(seats))
    except (OSError, ValueError):  # run_bench.sh --clip backup would stop here, just when the webcam has failed
        return False, f"The seats of the backup clip cannot be used, so the clip would not start. {again}"
    clip = cv2.VideoCapture(str(path))
    seconds = clip.get(cv2.CAP_PROP_FRAME_COUNT) / (clip.get(cv2.CAP_PROP_FPS) or 1)
    clip.release()
    if seconds < MIN_BACKUP_S:
        return False, f"The backup clip is only {seconds:.0f} seconds long. {again}"
    return True, f"Backup clip: {seconds:.0f} seconds, filmed {day_time(path.stat().st_mtime)}"


def screen_built() -> tuple[bool, str]:
    """Whether the screen is there and made from the code of now. When a build fails, the demo goes on with the old screen."""
    if not bench.DASHBOARD.is_file():
        return False, "The screen is not built yet. Go online and run scripts/run_bench.sh once"
    built = bench.DASHBOARD.stat().st_mtime
    if any(p.is_file() and p.stat().st_mtime > built for p in (bench.REPO / "frontend" / "src").rglob("*")):
        return False, "The screen is older than its code. Go online, run scripts/run_bench.sh once, and see that it builds the screen"
    return True, "The screen is built"


def large_detector_ready() -> bool:
    from app.vision.detectors import detector_candidates

    return any(c.usable and c.path.name == bench.LARGE_DETECTOR for c in detector_candidates())


def main() -> int:
    lines: list[tuple[str, str]] = []

    def say(ok: bool, text: str) -> None:
        lines.append(("OK" if ok else "TO DO", text))

    seats = bench.BENCH_DIR / "seats.json"
    try:
        now = bench.setup_now(bench.read_seats(seats) if seats.is_file() else None)
    except (OSError, ValueError) as e:
        say(False, f"The saved seat map cannot be used: {e}")
        now = {**bench.setup_now(None), "seats": None}

    runs = rehearsals()
    count, problem = what_counts(runs, now, time.time())
    if problem:
        say(False, problem)
    else:
        say(True, f"Rehearsed {day_time(count[0]['at'])} with the same models, seat map and app as now")
        if not any(t["verdict"] == rehearse.SHOW for t in verdicts(count)):
            say(False, "No row worked in that rehearsal. The list below says what went wrong")
        if count[0]["lost_app"]:
            say(False, "The app stopped, or could not be reached, during that rehearsal. Look in its window why, and rehearse again")
        if count[0]["setup"].get("better_phones") and not large_detector_ready():
            say(False, "You rehearsed with --better-phones, but its model file is missing or damaged. Go online and start the demo once")
        for port, setup in running().items():
            if changed := different(count[0]["setup"], setup):
                say(False, f"The demo that runs now (port {port}) was started differently: {changed}. Stop it, and start it as below")
    say(*screen_built())
    say(*backup_clip())
    enough, left = bench.disk_space()
    say(enough, left if enough else f"Only {left}. When the disk is full the demo stops checking and says FAULT. Free up some space")
    models = bench.model_report()
    for line in models:
        if "DID NOT LOAD" in line or "MODEL MISSING" in line:
            say(False, line.strip().rstrip("."))

    print("Is the demo ready?")
    for mark, text in lines:
        print(f"  {mark:<6} {text}.")
    print("\nTrained models:", *models, sep="\n")

    table = verdicts(count)
    show = [t for t in table if t["verdict"] == rehearse.SHOW]
    if count:
        print(f"\nRows of docs/DEMO_SCRIPT.md to show: {', '.join(['1', *(str(t['row']) for t in show)])}")
        for t in table:
            if t["verdict"] != rehearse.SHOW:
                print(f"  leave out {t['row']}  {t['do']}: {t['verdict']}{' (' + t['because'] + ')' if t['because'] else ''}")
            elif t["failed_before"]:
                print(f"  careful with {t['row']}  {t['do']}: it failed in an earlier rehearsal")
        if others := count[0]["other_seats"]:
            print(f"  Only {', '.join(count[0]['seats'])} was rehearsed. Leave {', '.join(others)} empty.")
        setup = count[0]["setup"]
        options = (f" --camera {setup['camera']}" if setup["camera"] else "") + (" --better-phones" if setup["better_phones"] else "")
        print(f"\nStart it as you rehearsed it: scripts/run_bench.sh{options}")
        print(f"If the webcam fails:          scripts/run_bench.sh --clip {record.BACKUP}")
    if saved := delete_pictures.saved_line():
        print(f"\n{saved}\nDo that after the demo.")
    print("\nOnly you can check: the laptop is plugged in, the chairs and the camera did not move, and everyone on camera "
          "has signed the\nconsent form for being shown live.")  # fmt: skip
    todo = sum(mark == "TO DO" for mark, _ in lines)
    print(f"\n{todo} thing{'' if todo == 1 else 's'} to do first." if todo else "\nNothing left to do here.")
    return 1 if todo else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        raise SystemExit(130) from None
