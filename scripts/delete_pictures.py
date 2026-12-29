#!/usr/bin/env python3
"""Deletes the pictures that the demo saved on this computer, together with its event log.

    python3 scripts/delete_pictures.py

While it runs, the demo saves small pictures of what the camera saw in data/ctd.sqlite3, and the clips that somebody
uploads in Demo controls in data/uploads. This shows what is there, asks, and deletes both. It refuses while a copy of
the app is still running, also the backup simulator: that copy keeps the file open and can go on showing the pictures,
although the file looks gone.

Not touched: the filmed clips in data/footage, the seat map, the models and the keys. It names the backup clip, also one
that was cut off, because the people in it were told that it is deleted after the demo.
"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FOOTAGE = REPO / "data" / "footage"
BACKUPS = ("backup.mp4", "backup.part.mp4")  # the clip for demo day (scripts/record.py), and one that was cut off
UPLOADED = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}-")  # how the app names an upload; other files there are not its own
COMMAND = f"{'python' if sys.platform == 'win32' else 'python3'} scripts/delete_pictures.py"
STILL_OPEN = (
    "A copy of the app is still running, so nothing was deleted. Press Ctrl+C in every Terminal window that runs it, "
    "also the one with the backup simulator. Then run this again."
)
# A copy of the app that lost its file (somebody deleted it by hand) keeps the pictures, and nothing on the disk shows it.
MAY_STILL_RUN = (
    "If a copy of the app still runs, it can hold pictures: press Ctrl+C in every window that runs it, then run this again."
)


# The app runs in backend/, so that is where a path in these two settings starts, unless it is a full one.
def database() -> Path:
    db = REPO / "backend" / (os.environ.get("CTD_DB_PATH") or REPO / "data" / "ctd.sqlite3")
    return db.resolve() if db.is_symlink() else db  # deleting a link would leave the pictures where they are


def upload_folder() -> Path:
    return REPO / "backend" / (os.environ.get("CTD_UPLOAD_DIR") or REPO / "data" / "uploads")


def parts(db: Path) -> list[Path]:
    """The database and the files that SQLite keeps beside it: the newest pictures are in "-wal" first."""
    return [p for p in (db, *(db.with_name(db.name + end) for end in ("-wal", "-shm", "-journal"))) if p.is_file()]


def in_use(db: Path) -> bool:
    """Whether another program has the database open. SQLite leaves its WAL mode only when nobody else does; the app
    switches back to it at its next start."""
    if not db.is_file():
        return False
    con = sqlite3.connect(db, timeout=2)
    try:
        con.execute("PRAGMA journal_mode=DELETE").fetchone()
    except sqlite3.OperationalError as e:
        return "locked" in str(e) or "busy" in str(e)
    except sqlite3.DatabaseError:  # damaged: nobody can use it, and it can still be deleted
        return False
    finally:
        con.close()
    return False


def count(db: Path) -> tuple[int, int]:
    """(pictures, runs)"""
    con = sqlite3.connect(db, timeout=2)
    try:
        pictures = con.execute("SELECT COUNT(*) FROM snapshots WHERE jpeg IS NOT NULL").fetchone()[0]
        return pictures, con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    finally:
        con.close()


def size(files: list[Path]) -> str:
    total = sum(p.stat().st_size for p in files) / 1e6
    return f"{total:,.0f} MB" if total >= 10 else f"{total:.1f} MB"


def some(n: int, one: str) -> str:
    return f"{n:,} {one}{'' if n == 1 else 's'}"


def in_folder(folder: Path) -> tuple[list[Path], list[Path]]:
    """The clips that somebody uploaded, and the files there that the demo did not put there."""
    files = sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
    return [p for p in files if UPLOADED.match(p.name)], [p for p in files if not UPLOADED.match(p.name)]


def saved_line() -> str | None:
    """For the launcher, when the demo stops: what is on this computer now. None when there is nothing."""
    db, damaged = database(), False
    try:
        try:
            pictures = count(db)[0] if db.is_file() else 0
        except sqlite3.OperationalError:  # in use, or no log of the app: nothing can be said about it
            pictures = 0
        except sqlite3.DatabaseError:
            pictures, damaged = 0, True
        uploads = in_folder(upload_folder())[0]
        kept = size([*(parts(db) if pictures or damaged else ()), *uploads])
    except OSError:
        return None
    what = [f"{some(pictures, 'picture')} of what the camera saw"] if pictures else []
    what += ["pictures in a damaged event log, which cannot be counted"] if damaged else []
    what += [f"{some(len(uploads), 'uploaded clip')}, not blurred"] if uploads else []
    return f"Saved on this computer: {' and '.join(what)} ({kept}). To delete them: {COMMAND}" if what else None


def look(db: Path, folder: Path) -> tuple[list[str], list[Path]]:
    """What there is to delete: the lines that say so, and the files."""
    uploads, found = in_folder(folder)[0], []
    if parts(db):
        try:
            if db.is_file():
                pictures, runs = count(db)
                inside = f"{some(pictures, 'picture')} from {some(runs, 'run')}, with the event log"
            else:  # somebody deleted the main file by hand
                inside = "the rest of an event log without its main file, so its pictures cannot be counted"
        except sqlite3.DatabaseError:
            inside = "the pictures and the event log (the file is damaged, so they cannot be counted)"
        found.append(f"  {inside}: {db} ({size(parts(db))})")
    if uploads:
        names = ", ".join(p.name for p in uploads[:5]) + (f" and {len(uploads) - 5} more" if len(uploads) > 5 else "")
        found.append(f"  {some(len(uploads), 'uploaded clip')}, not blurred: {names} in {folder} ({size(uploads)})")
    # The database itself last: if something goes wrong before, the next run still finds and names it.
    return found, [*uploads, *reversed(parts(db))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="delete without asking")
    a = ap.parse_args(argv)

    db, folder = database(), upload_folder()
    if in_use(db):
        print(STILL_OPEN, file=sys.stderr)
        return 1
    found, files = look(db, folder)
    if found:
        print("The demo has saved on this computer:", *found, sep="\n")
        while not a.yes:
            try:
                answer = input("Type yes to delete all of it for good: ")
            except (EOFError, KeyboardInterrupt):
                answer = ""
                print()
            if answer.strip().lower() != "yes":
                print("Nothing was deleted.")
                return 1
            if in_use(db):  # started while the question stood there
                print(STILL_OPEN, file=sys.stderr)
                return 1
            shown = found
            found, files = look(db, folder)
            if not found or found == shown:
                break
            print("The demo ran again in the meantime. Now there is:", *found, sep="\n")  # so "yes" was not about this
        by_hand = not db.is_file()
        for p in files:
            try:
                p.unlink()
            except FileNotFoundError:
                pass
            except OSError as e:  # Windows does not delete a file that a program has open
                print(f"Could not delete {p}: {e.strerror or e}. Close every program that uses it, then run this again.", file=sys.stderr)  # fmt: skip
                return 1
        print(f"Deleted. {MAY_STILL_RUN}" if by_hand else "Deleted.")
    else:
        print(f"No saved pictures in {db} and no uploaded clips in {folder}. {MAY_STILL_RUN}")

    if other := in_folder(folder)[1]:
        print(f"Not touched: {some(len(other), 'file')} in {folder} that the demo did not put there.")
    for name in BACKUPS:
        if (FOOTAGE / name).is_file():
            print(f"Still there: the backup clip {FOOTAGE / name}. After the demo, delete this file too.")
    clips = [p for p in FOOTAGE.iterdir() if p.suffix.lower() in (".mp4", ".mov")] if FOOTAGE.is_dir() else []
    filmed = [p for p in clips if p.name not in BACKUPS]
    if filmed:
        print(f"Not touched: {some(len(filmed), 'filmed clip')} in {FOOTAGE}. Delete those when the consent form says so.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
