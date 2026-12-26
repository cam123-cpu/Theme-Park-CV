#!/usr/bin/env python3
"""Deletes the pictures that the demo saved on this computer, together with its event log.

    python3 scripts/delete_pictures.py

While it runs, the demo saves small pictures of what the camera saw in data/ctd.sqlite3, and the clips that somebody
uploads in Demo controls in data/uploads. This shows what is there, asks, and deletes both. It refuses while a copy of
the app is still running, also the backup simulator: that copy keeps the file open and can go on showing the pictures,
although the file looks gone.

Not touched: the filmed clips in data/footage, the seat map, the models and the keys.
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
UPLOADED = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}-")  # how the app names an upload; other files there are not its own
COMMAND = f"{'python' if sys.platform == 'win32' else 'python3'} scripts/delete_pictures.py"
STILL_OPEN = (
    "A copy of the app is still running, so nothing was deleted. Press Ctrl+C in every Terminal window that runs it, "
    "also the one with the backup simulator. Then run this again."
)


# The app runs in backend/, so that is where a path in these two settings starts, unless it is a full one.
def database() -> Path:
    return REPO / "backend" / (os.environ.get("CTD_DB_PATH") or REPO / "data" / "ctd.sqlite3")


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


def saved_line() -> str | None:
    """For the launcher, when the demo stops: how many pictures are on this computer now. None when there are none."""
    db = database()
    try:
        pictures = count(db)[0] if db.is_file() else 0
        kept = size(parts(db))
    except (sqlite3.Error, OSError):
        return None
    if not pictures:
        return None
    return f"Saved on this computer: {some(pictures, 'picture')} of what the camera saw ({kept}). To delete them: {COMMAND}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="delete without asking")
    a = ap.parse_args(argv)

    db, folder = database(), upload_folder()
    inside_folder = sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
    uploads = [p for p in inside_folder if UPLOADED.match(p.name)]
    if in_use(db):
        print(STILL_OPEN, file=sys.stderr)
        return 1
    found = []
    if parts(db):
        try:
            pictures, runs = count(db) if db.is_file() else (0, 0)
            inside = f"{some(pictures, 'picture')} from {some(runs, 'run')}, with the event log"
        except sqlite3.DatabaseError:
            inside = "the pictures and the event log (the file is damaged, so they cannot be counted)"
        found.append(f"  {inside}: {db} ({size(parts(db))})")
    if uploads:
        names = ", ".join(p.name for p in uploads[:5]) + (f" and {len(uploads) - 5} more" if len(uploads) > 5 else "")
        found.append(f"  {some(len(uploads), 'uploaded clip')}, not blurred: {names} in {folder} ({size(uploads)})")
    if found:
        print("The demo has saved on this computer:", *found, sep="\n")
        if not a.yes:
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
        # The database itself last: if something goes wrong before, the next run still finds and names it.
        for p in [*uploads, *reversed(parts(db))]:
            try:
                p.unlink()
            except FileNotFoundError:
                pass
            except OSError as e:  # Windows does not delete a file that a program has open
                print(f"Could not delete {p}: {e.strerror or e}. Close every program that uses it, then run this again.", file=sys.stderr)  # fmt: skip
                return 1
        print("Deleted.")
    else:
        print("The demo has saved no pictures on this computer.")

    if other := len(inside_folder) - len(uploads):
        print(f"Not touched: {some(other, 'file')} in {folder} that the demo did not put there.")
    filmed = [p for p in FOOTAGE.iterdir() if p.suffix.lower() in (".mp4", ".mov")] if FOOTAGE.is_dir() else []
    if filmed:
        print(f"Not touched: {some(len(filmed), 'filmed clip')} in {FOOTAGE}. Delete those when the consent form says so.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
