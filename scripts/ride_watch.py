"""Counts how often a ride goes round, and measures whether it shakes more than usual. Point a camera at the track.

    .venv/bin/python scripts/ride_watch.py coaster --camera 1                      # first: saves a picture with a grid
    .venv/bin/python scripts/ride_watch.py coaster --camera 1 --passing 40,30,20,20 --shaking 10,50,10,30 --still 80,10,15,20
    .venv/bin/python scripts/ride_watch.py coaster --camera 1                      # from then on it remembers the boxes
    .venv/bin/python scripts/ride_watch.py coaster --clip my_clip.mp4              # the same with a filmed clip

(Windows: .venv\\Scripts\\python.) Each box is LEFT,TOP,WIDTH,HEIGHT in percent of the picture.
  --passing  a piece of track that only the train crosses, where nobody walks
  --shaking  a part of the ride that stays in place, such as a support (leave it out to count only)
  --still    something that never moves, such as a building. It takes the camera's own shaking off
The train must not drive in front of --shaking or --still, or nothing can be measured there.

Fix the camera to something solid. No train may pass in the first second. Every pass goes into data/ride_watch/NAME.csv,
with numbers only. The picture with the grid can show people: it is deleted after the first counted pass. When the camera moved, use a new NAME: the old numbers no longer compare.
It compares the ride with itself. It cannot say that a ride is safe, and it never replaces an inspection.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import bench  # the demo launcher next to this file: same way of opening the camera

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

FOLDER = bench.REPO / "data" / "ride_watch"  # git ignores it
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
BOXES = ("passing", "shaking", "still")
# One line per pass. A line without a pass number says how often it was not sure, or how long it could not see the track.
COLUMNS = ("when", "source", "pass", "seconds", "shake_px", "picture", "unsure", "not_watched_s")
LOST_S = 5.0
WANDERED = 0.03  # of the picture's width
TELL_S = 2.0  # how often the live screen gets news


def box(text: str) -> list[float]:
    try:
        v = [float(p) for p in text.split(",")]
    except ValueError:
        v = []
    if len(v) != 4 or min(v) < 0 or min(v[2:]) <= 0 or v[0] + v[2] > 100 or v[1] + v[3] > 100:
        raise argparse.ArgumentTypeError("needs LEFT,TOP,WIDTH,HEIGHT in percent, for example 40,30,20,20")
    return [p / 100 for p in v]


def clip_pictures(path: Path) -> Iterator[tuple[object, float]]:
    import cv2

    video = cv2.VideoCapture(str(path))
    fps, n, last = video.get(cv2.CAP_PROP_FPS) or 30.0, 0, -1.0
    try:
        while (got := video.read())[0]:
            t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000  # phones film with a changing speed
            last = t if t > last else last + 1 / fps
            yield got[1], last
            n += 1
    finally:
        video.release()


def camera_pictures(cap) -> Iterator[tuple[object, float]]:
    good = time.monotonic()
    while time.monotonic() - good < LOST_S:
        ok, frame = cap.read()
        if ok and frame is not None:
            good = time.monotonic()
            yield frame, good
        else:
            time.sleep(0.05)
    print("The camera stopped sending pictures.", flush=True)


def save_grid(frame, path: Path) -> None:
    """A picture with a line at every 10 percent, to read the boxes from."""
    import cv2

    pic = frame.copy()
    h, w = pic.shape[:2]
    for i in range(1, 10):
        x, y = w * i // 10, h * i // 10
        cv2.line(pic, (x, 0), (x, h), (255, 255, 255), 1)
        cv2.line(pic, (0, y), (w, y), (255, 255, 255), 1)
        for at in ((x + 2, 14), (2, y - 3)):
            cv2.putText(pic, str(i * 10), at, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), pic)


def earlier(path: Path, source: str, picture: str) -> list[float]:
    """The shake of every pass measured so far in the same way: a phone's clip and a webcam do not compare, as shake is in
    pixels. A line that is cut off is skipped."""
    if not path.is_file():
        return []
    out = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (row.get("source"), row.get("picture")) != (source, picture):
                continue
            try:
                out.append(float(row["shake_px"]))
            except (TypeError, ValueError, KeyError):
                continue
    return out


def add_rows(path: Path, rows: list[list]) -> bool:
    """False when the file cannot be written now: Excel on Windows locks a table that is open in it."""
    try:
        _add_rows(path, rows)
    except OSError:
        return False
    return True


def _add_rows(path: Path, rows: list[list]) -> None:
    new = not path.is_file() or path.stat().st_size == 0
    cut_off = not new and path.read_bytes()[-1:] != b"\n"  # the power went off while it wrote
    with path.open("a", newline="", encoding="utf-8") as f:
        if cut_off:
            f.write("\r\n")
        w = csv.writer(f)
        if new:
            w.writerow(COLUMNS)
        w.writerows(rows)


def per_hour(starts: list[float], now: float) -> float | None:
    """How often the train comes by, from the newest passes (at most 20). Needs three: one gap alone says little. None when
    the last train is long ago: then the ride does not run like that any more."""
    s = starts[-20:]
    if len(s) < 3 or s[-1] <= s[0]:
        return None
    usual = (s[-1] - s[0]) / (len(s) - 1)
    return None if now - s[-1] > 5 * usual else 3600 / usual


def tell_screen(path: Path, now: dict) -> None:
    """For the app's live screen. In one step, so that it never reads half a file. Never stops the watch."""
    part = path.with_suffix(".part")
    try:
        part.write_text(json.dumps(now), encoding="utf-8")
        part.replace(path)
    except OSError:
        pass


def watch(pictures, boxes: dict, table: Path, source: str) -> int:
    """Returns the number of passes."""
    import cv2

    from app.ride_watch import RideWatch, verdict

    w = RideWatch(*(tuple(boxes[n]) if n in boxes else None for n in BOXES))
    shakes: list[float] = []
    unsure, blind, first, last_t, told = 0, 0.0, True, 0.0, 0.0
    wandered = slow = False
    picture = ""
    waiting: list[list] = []  # lines that are not in the table yet
    starts: list[float] = []
    now = {"name": table.stem, "source": source, "running": True, "passes": 0, "unsure": 0, "not_watched_s": 0.0, "lost": False, "slow": False, "not_saved": 0, "per_hour": None, "last_seconds": None, "shake": None, "word": None, "why": None}
    live = table.with_suffix(".live.json")

    def save(*values) -> None:
        """Keeps what cannot be written now, and tries again with the next line and every two seconds."""
        if values:
            waiting.append([time.strftime("%Y-%m-%d %H:%M:%S"), source, *values])
        if waiting and add_rows(table, waiting):
            waiting.clear()
        if waiting and not now["not_saved"]:
            print(f"The table {table} cannot be written now. Is it open in Excel? Close it there: nothing is lost, it is saved later.", flush=True)
        now["not_saved"] = len(waiting)

    def save_blind(at_least: float) -> None:
        nonlocal blind
        now["not_watched_s"] = w.blind_s
        if w.blind_s - blind >= at_least:
            save("", "", "", picture, "", f"{w.blind_s - blind:.0f}")
            blind = w.blind_s

    def tell(p) -> None:
        nonlocal shakes
        save(p.number, f"{p.seconds:.2f}", "" if p.shake is None else f"{p.shake:.3f}", picture, "", "")
        line = f"Pass {p.number} at {p.start:.1f} s, took {p.seconds:.1f} s"
        if "shaking" in boxes:
            if p.shake is None:
                line += ". Shake: could not be measured (too few pictures, or something stood in front of a box, such as the train itself)"
                now.update(word="NOT MEASURED", why="the newest pass could not be measured")
            else:
                shakes = [*shakes, p.shake]
                word, why = verdict(shakes)
                line += f". Shake {p.shake:.2f} px. {word}: {why}"
                now.update(word=word, why=why)
        starts.append(p.start)
        now.update(passes=p.number, last_seconds=p.seconds, shake=p.shake)
        print(line, flush=True)

    def tell_unsure(t: float) -> None:
        nonlocal unsure
        if w.unsure > unsure:
            save("", "", "", picture, w.unsure - unsure, "")
            unsure = now["unsure"] = w.unsure
            print(f"At {t:.0f} s something came by, or not: {w.why_unsure}. Not counted.", flush=True)

    try:
        for frame, t in pictures:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if first:
                first = False
                picture = f"{gray.shape[1]}x{gray.shape[0]}"
                shakes = earlier(table, source, picture)
                if problem := w.problem(gray):
                    raise SystemExit(f"{problem[0].upper()}{problem[1:]}.")
            last_t = t
            if p := w.add(gray, t):
                tell(p)
            tell_unsure(t)
            if w.lost != now["lost"]:
                now["lost"] = w.lost
                print(f"At {t:.0f} s " + ("the camera does not see the passing box any more: it turned away, or something hides the view. NOTHING IS COUNTED until it points there again."
                      if w.lost else "it sees the passing box again. Counting goes on."), flush=True)  # fmt: skip
            if w.wandered > WANDERED and not wandered:
                wandered = True
                print("The camera has moved since the start. The count follows the view, but the shake no longer compares with earlier days: "
                      "fix the camera to something solid and use a new name.", flush=True)  # fmt: skip
            if time.monotonic() - told >= TELL_S:
                told = time.monotonic()
                save()
                save_blind(60)
                now["per_hour"] = per_hour(starts, t)
                tell_screen(live, {**now, "updated": time.time()})
            if w.slow != slow:
                slow = now["slow"] = w.slow
                if slow:
                    print(f"Only about {1 / w.gap_s:.0f} pictures a second: a very fast train can pass between two of them and is then missed.", flush=True)
    except KeyboardInterrupt:
        pass
    if first:
        raise SystemExit("There was no picture to read.")
    if p := w.end():
        tell(p)
    tell_unsure(last_t)
    save_blind(1)
    save()
    now["per_hour"] = per_hour(starts, last_t)
    tell_screen(live, {**now, "running": False, "updated": time.time()})
    speed = f", about {now['per_hour']:.0f} an hour" if now["per_hour"] else ""
    missed = f" Not sure {w.unsure} more times, see above." if w.unsure else ""
    missed += f" For {w.blind_s:.0f} s it could not see the track." if w.blind_s >= 1 else ""
    missed += f" {len(waiting)} lines could NOT be saved." if waiting else ""
    print(f"\nPasses counted: {w.count} in {last_t - (w._t0 or 0):.0f} s{speed}.{missed} Saved in {table}")
    return w.count


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="a short name for this ride and this camera position: small letters, numbers, - and _")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--camera", type=int, choices=range(10), metavar="0-9")
    where.add_argument("--clip", type=Path)
    for n in BOXES:
        ap.add_argument(f"--{n}", type=box, metavar="L,T,W,H")
    args = ap.parse_args(argv)
    if not NAME.fullmatch(args.name):
        ap.error("the name may hold small letters, numbers, - and _ (at most 40)")
    table, saved, grid = (FOLDER / f"{args.name}{end}" for end in (".csv", ".json", ".png"))
    given = {n: getattr(args, n) for n in BOXES if getattr(args, n)}
    try:
        boxes = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
    except ValueError:
        boxes = {}
    if given and given != boxes and table.is_file():
        ap.error(f"'{args.name}' has passes from other boxes, and they do not compare. Use a new name")
    boxes = given or boxes
    if boxes and "passing" not in boxes:
        ap.error("--passing is needed too: it shows when a train goes by")

    cap = None
    if args.clip:
        if not args.clip.is_file():
            ap.error(f"there is no clip {args.clip}")
        pictures = clip_pictures(args.clip)
    else:
        bench.stay_awake(screen=False)
        cap = bench.open_camera(args.camera)
        if bench.first_picture(cap) is None:
            cap.release()
            raise SystemExit(bench.camera_help(args.camera))
        pictures = camera_pictures(cap)
    try:
        if not boxes:
            got = next(pictures, None)
            if got is None:
                raise SystemExit("There was no picture to read.")
            save_grid(got[0], grid)
            print(f"Open this picture: {grid}\nRead the boxes from its lines (percent), then run this again with --passing and --shaking.")
            return 0
        FOLDER.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(boxes), encoding="utf-8")
        if "shaking" in boxes and "still" not in boxes:
            print("No --still box: if the camera itself shakes, that counts as the ride shaking.")
        print("Watching. Press Ctrl+C to stop.", flush=True)
        if watch(pictures, boxes, table, "clip" if args.clip else "camera"):
            grid.unlink(missing_ok=True)  # the boxes work, and people can be in that picture
        return 0
    finally:
        pictures.close()
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    raise SystemExit(main())
