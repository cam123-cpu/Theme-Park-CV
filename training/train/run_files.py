"""Small file helpers of train_all.py: saving run.json, one window per run, and which code is running (no torch)."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

REPLACE_WAIT_S = 10.0  # how long another program may hold run.json open


def write_json(path: Path, data: dict) -> None:
    """Swap the file in whole. On Windows that fails while another program has it open, so try for a few seconds."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False), encoding="utf-8")
    end = time.monotonic() + REPLACE_WAIT_S
    while True:
        try:
            return os.replace(tmp, path)
        except PermissionError:
            if time.monotonic() > end:
                raise SystemExit(f"{path.name} is open in another program and could not be saved. Close that program, "
                                 f"then go on with --resume {path.parent.name}") from None
            time.sleep(0.1)


@contextlib.contextmanager
def only_window(folder: Path) -> Iterator[None]:
    """One train_all.py per run: two would score the test split twice and overwrite each other's run.json. The system
    drops this lock when the process ends, however it ends, so a crash never leaves the run locked."""
    with (folder / "lock").open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f"another window is working on {folder.name}; wait until it is finished") from None
        yield


def find_git(repo: Path) -> Path | None:
    """Git from PATH, by its full path. Windows also starts a program that lies in the current folder, which is where
    downloaded data gets unpacked, so neither that folder nor anything in the repo counts."""
    here, repo = Path.cwd().resolve(), repo.resolve()
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        folder = Path(entry.strip('"'))
        if not folder.is_absolute():
            continue
        exe = (folder / ("git.exe" if os.name == "nt" else "git")).resolve()
        if exe.is_file() and folder.resolve() != here and exe.parent != here and not any(
                p.is_relative_to(repo) for p in (folder.resolve(), exe)):
            return exe
    return None


def git_commit(repo: Path) -> str:
    """Only a note in the records; code_sha256 is what identifies the code. So no Git means "unknown", not a crash."""
    exe = find_git(repo)
    if exe is None:
        return "unknown"
    try:
        r = subprocess.run([str(exe), "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return r.stdout.strip() if r.returncode == 0 else "unknown"
