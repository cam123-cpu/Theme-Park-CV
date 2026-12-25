"""Checks before training: is every listed picture on this disk, and is there enough data? (no torch)

``C`` is training/train/common.py. The pictures of the test split are never opened here unless "test" is in
``opened``; it is only looked up whether the files exist.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

MIN_TRAIN_PER_CLASS = 20  # drawn and real pictures together
MIN_VAL = 10
#: The lap-bar label LOCKED can seldom be seen on a photo, so real data may have none. Every other class is needed.
OPTIONAL = {"restraint": {"LOCKED"}, "belt": set(), "phone": set()}
DARK_MEAN, BLUR_VAR, TINY_SIDE = 25.0, 15.0, 24  # warnings only


def summary(samples: list, classes: tuple[str, ...]) -> dict:
    """Per class: pictures, how many a person labelled, and how many independent groups (filming days, photos)."""
    out = {}
    for y, c in enumerate(classes):
        s = [x for x in samples if x.y == y]
        out[c] = {"n": len(s), "human": sum(x.label_source == "human" for x in s), "groups": len({x.group for x in s})}
    return out


def test_files(C, task: str, raw: bytes) -> dict:
    """{listed, found, missing} of the test split, from the file names alone: no test picture is opened."""
    skipped: dict = {s: {} for s in (*C.SPLITS, "no split")}
    n = {"listed": 0, "found": 0, "missing": 0}
    for r in C._checked_records(task, raw, C.TASKS[task].label_map, skipped):
        if r["split"] == "test":
            n["listed"] += 1
            try:
                there = C.safe_data_path(r["path"], [C.DATA_TRAIN], base=C.REPO).is_file()
            except C.UnsafeData as e:
                raise SystemExit(f"{task} manifest, record {r['id']!r}: {e}; refusing to use this data") from e
            n["found" if there else "missing"] += 1
    return n


def picture_warnings(C, samples: list) -> dict[str, list[str]]:
    """Ids of dark, blurry or tiny pictures. Only a warning: the camera makes such pictures too."""
    out: dict[str, list[str]] = {"dark": [], "blurry": [], "tiny": []}
    for s in samples:
        try:
            g = cv2.cvtColor(C.read_image(s), cv2.COLOR_BGR2GRAY)
        except C.UnsafeData as e:
            raise SystemExit(f"record {s.rid!r}: {e}; refusing to use this data") from e
        if g.mean() < DARK_MEAN:
            out["dark"].append(str(s.rid))
        if min(g.shape) < TINY_SIDE:
            out["tiny"].append(str(s.rid))
        elif cv2.Laplacian(g, cv2.CV_64F).var() < BLUR_VAR:
            out["blurry"].append(str(s.rid))
    return out


def check_real(C, task: str, opened: Iterable[str]) -> dict:
    """Everything about the real pictures of one task. ``files`` has listed / found / missing for all three splits."""
    classes, path = C.TASKS[task].classes, C.MANIFESTS / f"{task}_manifest.jsonl"
    empty = {s: {"listed": 0, "found": 0, "missing": 0} for s in C.SPLITS}
    if not path.is_file():
        return {"manifest_sha256": None, "files": empty, "classes": {s: summary([], classes) for s in C.SPLITS},
                "samples": {s: [] for s in C.SPLITS}}
    opened = tuple(opened)
    raw, stats = path.read_bytes(), {}
    real = C.load_real(task, splits=opened, stats=stats)
    sha = hashlib.sha256(raw).hexdigest()
    if stats["manifest"]["sha256"] != sha:
        raise SystemExit(f"{path.name} changed while it was being read; run this again")
    files = {s: stats[s] if s in opened else test_files(C, task, raw) for s in C.SPLITS}
    return {"manifest_sha256": sha, "files": files, "classes": {s: summary(real[s], classes) for s in C.SPLITS},
            "samples": real}


def check_synth(C, task: str, folder: str) -> dict:
    """Drawn pictures of one folder: every listed file must be there, and every class name must be known."""
    d = C.REPO / folder
    labels = d / "labels.jsonl"
    if not labels.is_file():
        raise SystemExit(f"{task}: the drawn pictures in {folder} are missing ({folder}/labels.jsonl). Copy that folder, "
                         "make it again (training/train/recipe.json lists how), or leave this task out with --tasks")
    n: Counter = Counter()
    missing = 0
    raw = labels.read_bytes()
    for r in map(json.loads, raw.decode("utf-8").splitlines()):
        if r["label"] not in C.TASKS[task].classes:
            raise SystemExit(f"{folder}: unknown label {r['label']!r}; refusing to use this data")
        n[r["label"]] += 1
        try:
            missing += not C.safe_data_path(r["path"], [d], base=d).is_file()
        except C.UnsafeData as e:
            raise SystemExit(f"{folder}: {e}; refusing to use this data") from e
    return {"labels_sha256": hashlib.sha256(raw).hexdigest(), "listed": sum(n.values()),
            "found": sum(n.values()) - missing, "missing": missing, "classes": dict(n)}


def not_enough(task: str, spec, real: dict, drawn: dict[str, int], drawn_only: bool = False) -> str | None:
    """Why this task cannot be trained and scored, or None. ``drawn_only``: scored on drawn pictures, not on real val."""
    train, val = real["classes"]["train"], real["classes"]["val"]
    short = [f"{c} has {train[c]['n'] + drawn.get(c, 0)}" for c in spec.classes
             if c not in OPTIONAL[task] and train[c]["n"] + drawn.get(c, 0) < MIN_TRAIN_PER_CLASS]
    if short:
        return f"fewer than {MIN_TRAIN_PER_CLASS} training pictures: " + ", ".join(short)
    if drawn_only:
        return None
    n = sum(v["n"] for v in val.values())
    if n < MIN_VAL:
        return f"only {n} val pictures, at least {MIN_VAL} are needed"
    if not any(val[spec.classes[y]]["n"] for y in spec.unsafe):
        return f"val has no {' or '.join(spec.classes[y] for y in spec.unsafe)} picture, so the dangerous mistake cannot be measured"
    return None


def used_pictures(real: dict) -> dict:
    """What a model of this run has seen: hashes and groups of train and val (checked again before a final test)."""
    seen = real["samples"]["train"] + real["samples"]["val"]
    return {"sha256": sorted({s.sha256.lower() for s in seen}), "groups": sorted({s.group for s in seen})}


def require_unseen(task: str, test: list, used: dict) -> None:
    sha, groups = set(used["sha256"]), set(used["groups"])
    if bad := [s.rid for s in test if s.sha256.lower() in sha or s.group in groups]:
        raise SystemExit(f"{task}: {len(bad)} test pictures, or others of their filming day, were train or val pictures when "
                         f"this model was made (e.g. {bad[0]!r}); its test score would not be honest")


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()
