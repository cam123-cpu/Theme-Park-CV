"""train_all.py --draw: draws the practice pictures of recipe.json that are not there yet (no torch).

A set is drawn into a folder of its own and gets its real name only when it is complete, so stopping at any moment leaves
nothing that looks finished. A set that is there already is never touched: when it is half drawn, or was drawn with other
settings than recipe.json asks for, that is said and a person has to move it away.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from train import data_checks as D
from train.run_files import only_window

SYNTH = Path(__file__).resolve().parents[1] / "synth"
WORKERS = 2
RENAME_WAIT_S = 10.0  # a virus scanner can hold a new picture open for a moment
HOW = "train_all.py never changes a set that is there: move or rename that folder yourself, then run train_all.py --draw"


def sets(recipe: dict, tasks) -> list[tuple[str, dict]]:
    """[(task, {out, n, seed, conditions})] of these tasks."""
    of = {"restraint": recipe.get("synth", []), "belt": recipe.get("belt", {}).get("synth", [])}
    return [(t, s) for t in tasks for s in of.get(t, [])]


def _renderer(task: str):
    if str(SYNTH) not in sys.path:
        sys.path.append(str(SYNTH))
    return importlib.import_module(f"{task}_synth")


def why_not(task: str, folder: Path, spec: dict) -> str | None:
    """Why the set in ``folder`` is not the finished set that ``spec`` asks for, or None."""
    renderer = _renderer(task)
    if (folder / renderer.IO.MARKER).exists() or not (folder / "labels.jsonl").is_file():
        return "it is only half drawn"
    try:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        n, seed, drawn = meta["n"], meta["seed"], dict(meta["conditions"])
        listed = sum(bool(x.strip()) for x in (folder / "labels.jsonl").read_text(encoding="utf-8").splitlines())
    except (OSError, ValueError, KeyError, TypeError):
        return "it has no readable meta.json, so nobody can tell how it was drawn"
    want = {**renderer.DEFAULT_COND, **spec.get("conditions", {})}
    # a setting that an older set does not name did not exist yet, which is the same as off (0, false or none)
    other = [f"{k} {drawn.get(k) or 0} instead of {want.get(k) or 0}" for k in sorted({*want, *drawn})
             if (drawn.get(k) or 0) != (want.get(k) or 0)]
    other += [f"{k} {a} instead of {b}" for k, a, b in (("n", n, spec["n"]), ("seed", seed, spec["seed"])) if a != b]
    if other:
        return f"it was drawn with other settings than recipe.json asks for ({', '.join(other)})"
    return None if listed == n else f"it lists {listed} pictures instead of {n}"


def absent(folder: Path) -> bool:
    return not folder.exists() or (folder.is_dir() and not any(folder.iterdir()))


def problem(C, task: str, spec: dict) -> str | None:
    """None when the set is not there at all: then it can be drawn."""
    folder = C.REPO / spec["out"]
    if absent(folder):
        return None
    if why := why_not(task, folder, spec):
        return why
    try:
        gone = D.check_synth(C, task, spec["out"])["missing"]
    except (SystemExit, ValueError, KeyError, TypeError) as e:  # TypeError: a line that is not a record, such as [1]
        return f"its labels.jsonl cannot be used ({e})"
    return f"{gone} of its pictures are gone" if gone else None


def _draw(C, task: str, spec: dict) -> None:
    folder = C.REPO / spec["out"]
    folder.parent.mkdir(parents=True, exist_ok=True)
    base = tmp = folder.with_name(f"{folder.name}_drawing_{time.strftime('%Y%m%d_%H%M%S')}")
    n = 1
    while tmp.exists():
        n += 1
        tmp = base.with_name(f"{base.name}_{n}")
    print(f"\ndrawing {spec['out']}: {spec['n']} pictures", flush=True)
    again = f"Finished sets are kept: run --draw again to go on. You may delete {tmp.name}, it holds the unfinished pictures"
    try:
        r = subprocess.run([sys.executable, "-u", str(SYNTH / f"{task}_synth.py"), "--n", str(spec["n"]), "--seed", str(spec["seed"]),
                            "--out", str(tmp), "--conditions", json.dumps(spec.get("conditions", {})), "--workers", str(WORKERS)],
                           cwd=C.REPO, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except KeyboardInterrupt:
        raise SystemExit(f"\nstopped while drawing {spec['out']}. {again}") from None
    if r.returncode:
        raise SystemExit(f"FAILED: drawing {spec['out']} stopped with exit code {r.returncode}. {again}")
    if why := why_not(task, tmp, spec):
        raise SystemExit(f"FAILED: the new set for {spec['out']} is not what recipe.json asks for: {why}")
    if folder.exists():
        folder.rmdir()  # only ever removes an empty folder
    end = time.monotonic() + RENAME_WAIT_S
    while True:
        try:
            return os.rename(tmp, folder)  # refuses when somebody else has put a set there meanwhile
        except OSError as e:
            if folder.exists() or time.monotonic() > end:
                raise SystemExit(f"FAILED: {tmp.name} is complete but could not be renamed to {folder.name} "
                                 f"({type(e).__name__}). Rename it yourself") from None
            time.sleep(0.2)


def draw(C, recipe: dict, tasks) -> None:
    """Draws every set of these tasks that is not there. Ends with an error when one that is there cannot be used."""
    todo, bad = [], []
    if not (specs := sets(recipe, tasks)):
        print("nothing to draw: these tasks use no drawn pictures", flush=True)
        return
    root = C.REPO / "data" / "synth"
    root.mkdir(parents=True, exist_ok=True)
    with only_window(root):
        for task, s in specs:
            folder = C.REPO / s["out"]
            for old in sorted(folder.parent.glob(f"{folder.name}_drawing_*")):
                print(f"note: {old.name} was left by a drawing that was stopped; it is not used and you may delete it", flush=True)
            if absent(folder):
                todo.append((task, s))
                print(f"{s['out']}: not there, will be drawn", flush=True)
            elif why := problem(C, task, s):
                bad.append(f"{s['out']}: {why}")
                print(f"{s['out']}: CANNOT BE USED, {why}", flush=True)
            else:
                print(f"{s['out']}: already there", flush=True)
        for task, s in todo:
            _draw(C, task, s)
    if bad:
        raise SystemExit(f"\nSTOPPED: {len(todo)} sets were drawn, but these cannot be used:\n  " + "\n  ".join(bad) + f"\n{HOW}")
    print(f"\nall {len(specs)} drawn sets are there ({len(todo)} new). Next: train_all.py --check-only", flush=True)
