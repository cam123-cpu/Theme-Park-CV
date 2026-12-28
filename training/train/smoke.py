"""train_all.py --smoke: the real command, unchanged, in a temporary copy of the code with a few drawn pictures.

Working in a copy is what keeps the real history.jsonl, gate.json, reports, manifests, runs and models untouched. The
drawn pictures stand in for real ones there, so the scores mean nothing. The pictures of the test split are damaged on
purpose: if anything opened one, its hash would not match and the smoke run would fail.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
SMOKE_MARK = "SMOKE_ONLY.txt"
CODE = ("training/train", "training/eval", "training/synth", "backend/app")
TINY = ["--epochs", "1", "--samples-per-epoch", "96", "--bs", "16", "--workers", "0"]
EASY_BELTS = {"dark": 0, "blur": 0, "occluded": 0, "side": 0, "bag": 0, "lapbar": 0, "lowres": 0, "buckled": 2.5}
MANIFEST_LABEL = {"CLOSED": "CLOSED_UNVERIFIED", "NOT_VISIBLE": {"restraint": "no_restraint_visible", "belt": "no_belt_visible"}}

RECIPE = {
    "synth": [{"out": "data/synth/restraint/smoke", "n": 200, "seed": 71, "conditions": {}}],
    "restraint_stages": [
        {"name": "s1", "args": ["--name", "s1", "--synth", "data/synth/restraint/smoke", *TINY]},
        {"name": "s2", "args": ["--name", "s2", "--synth", "data/synth/restraint/smoke", "--real", "--init",
                                "data/runs/s1/best.pt", *TINY]},
    ],
    "phone": {"args": ["--name", "s", *TINY]},
    "belt": {"synth": [{"out": "data/synth/belt/smoke", "n": 200, "seed": 72, "conditions": EASY_BELTS}],
             "args": ["--synth", "data/synth/belt/smoke", *TINY], "synth_test": "data/synth/belt/stand_in"},
}


def draw_phone(rng: np.random.Generator, phone: bool) -> np.ndarray:
    """A blurred blot like a hand on noise, with or without a dark box with a bright screen."""
    img = np.full((120, 120, 3), rng.integers(40, 200, 3), np.uint8)
    img = np.clip(img + rng.normal(0, 25, img.shape), 0, 255).astype(np.uint8)
    x, y = (int(v) for v in rng.integers(40, 80, 2))
    cv2.ellipse(img, (x, y), (26, 18), float(rng.uniform(0, 180)), 0, 360, (110, 150, 200), -1)
    if phone:
        box = cv2.boxPoints(((x, y), (22, 42), float(rng.uniform(-40, 40)))).astype(np.int32)
        cv2.fillPoly(img, [box], (20, 20, 20))
        cv2.polylines(img, [box], True, (230, 230, 230), 2)
    return img


def stand_in(root: Path, task: str, pictures: list[tuple[str, bytes]]) -> None:
    """Write (label, jpg) pictures as if they were real: files under data/train and a manifest. Per class every 4th is
    val and every 8th is a DAMAGED test picture. Never marked human."""
    folder = root / "data" / "train" / task
    folder.mkdir(parents=True)
    seen: dict[str, int] = {}
    recs = []
    for i, (label, data) in enumerate(pictures):
        j = seen[label] = seen.get(label, -1) + 1
        split = "val" if j % 4 == 0 else "test" if j % 8 == 3 else "train"
        name = f"{i:04d}.jpg"
        (folder / name).write_bytes(b"a test picture that must not be opened" if split == "test" else data)
        recs.append({"id": f"smoke-{task}-{i}", "path": f"data/train/{task}/{name}", "task": task, "label": label,
                     "label_source": "ai_assisted", "split": split, "group_id": f"smoke-{split}",
                     "crop_method": "wrist (drawn)", "sha256": hashlib.sha256(data).hexdigest()})
    (root / "training" / "data" / f"{task}_manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def drawn(root: Path, task: str) -> list[tuple[str, bytes]]:
    d = root / "data" / "synth" / task / "stand_in"
    out = []
    for r in map(json.loads, (d / "labels.jsonl").read_text(encoding="utf-8").splitlines()):
        label = MANIFEST_LABEL.get(r["label"], r["label"])
        out.append((label if isinstance(label, str) else label[task], (d / r["path"]).read_bytes()))
    return out


def copy_code(root: Path) -> None:
    for d in CODE:
        shutil.copytree(REPO / d, root / d, ignore=shutil.ignore_patterns(
            "__pycache__", "reports", "history.jsonl", "gate.json*", "*.png", "*.onnx", "*.pt"))
    (root / "training" / "data").mkdir()
    (root / SMOKE_MARK).write_text("Drawn pictures only. Nothing here is a result.\n", encoding="utf-8")
    (root / "training" / "train" / "recipe.json").write_text(json.dumps(RECIPE), encoding="utf-8")


def _run(root: Path, script: str, *args: str) -> None:
    subprocess.run([sys.executable, "-u", str(root / script), *args], cwd=root, check=True,
                   env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def make_data(root: Path) -> None:
    for task, n, seed, cond in (("restraint", 240, 81, {}), ("belt", 240, 82, EASY_BELTS)):
        sets = RECIPE["synth"] if task == "restraint" else RECIPE["belt"]["synth"]
        for s in [*sets, {"out": f"data/synth/{task}/stand_in", "n": n, "seed": seed, "conditions": cond}]:
            _run(root, f"training/synth/{task}_synth.py", "--n", str(s["n"]), "--seed", str(s["seed"]), "--out",
                 str(root / s["out"]), "--conditions", json.dumps(s["conditions"]), "--workers", "1")
        stand_in(root, task, drawn(root, task))
    rng = np.random.default_rng(83)
    stand_in(root, "phone", [("phone" if i % 3 == 0 else "no_phone", cv2.imencode(".jpg", draw_phone(rng, i % 3 == 0))[1].tobytes())
                             for i in range(160)])


def require_all_ran(root: Path) -> None:
    """No failed step is not enough: a skipped task would also end without an error."""
    runs = list((root / "data" / "runs").glob("t4_*/run.json"))
    if len(runs) != 1:
        raise SystemExit(f"SMOKE RUN FAILED: {len(runs)} runs instead of 1. Everything it made is kept in {root}")
    state = json.loads(runs[0].read_text(encoding="utf-8"))
    want = [f"train:restraint:{s['name']}" for s in RECIPE["restraint_stages"]] + ["train:belt", "train:phone"]
    want += [f"eval:{t}:val:" for t in ("restraint", "belt", "phone")]
    lost = [w for w in want if not any(k == w or (w[-1] == ":" and k.startswith(w)) for k in state["steps"])]
    if lost or not (runs[0].parent / "table_val.txt").is_file():
        why = {t: d["skipped"] for t, d in state["data"].items() if d["skipped"]}
        raise SystemExit(f"SMOKE RUN FAILED: not run: {', '.join(lost) or 'the table'}. Skipped: {why or 'nothing'}. "
                         f"Everything it made is kept in {root}")


def run_smoke() -> None:
    root = Path(tempfile.mkdtemp(prefix="ctd_smoke_")).resolve()
    print(f"temporary copy: {root}", flush=True)
    try:
        copy_code(root)
        make_data(root)
        _run(root, "training/train/train_all.py")
        require_all_ran(root)
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"SMOKE RUN FAILED (exit code {e.returncode}). Everything it made is kept in {root}") from e
    except (Exception, KeyboardInterrupt):
        print(f"SMOKE RUN FAILED. Everything it made is kept in {root}", file=sys.stderr, flush=True)
        raise
    shutil.rmtree(root)
    print("smoke run finished: check, train, export and score all ran. The temporary copy was deleted.", flush=True)
