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

MIN_TRAIN_PER_CLASS = 20  # drawn and real pictures together
MIN_VAL = 10
#: The lap-bar label LOCKED can seldom be seen on a photo, so real data may have none. Every other class is needed.
OPTIONAL = {"restraint": {"LOCKED"}, "belt": set(), "phone": set()}
OWN_FOLDER = {"belt": "restraint"}  # belt and lap-bar labels are about the same seat pictures (import_footage.py)
PICTURES = (".png", ".jpg", ".jpeg")
DARK_MEAN, BLUR_VAR, TINY_SIDE = 25.0, 15.0, 24  # warnings only


def summary(samples: list, classes: tuple[str, ...]) -> dict:
    """Per class: pictures, how many a person labelled, and how many independent groups (filming days, photos)."""
    out = {}
    for y, c in enumerate(classes):
        s = [x for x in samples if x.y == y]
        out[c] = {"n": len(s), "human": sum(x.label_source == "human" for x in s), "groups": len({x.group for x in s})}
    return out


def test_files(C, task: str, raw: bytes) -> dict:
    """{listed, found, missing} of the test split, from the file names alone: no test picture is opened. A public picture
    that may be left out is counted apart, as in ``load_real``."""
    skipped: dict = {s: {} for s in (*C.SPLITS, "no split")}
    n = {"listed": 0, "found": 0, "missing": 0}
    for r in C._checked_records(task, raw, C.TASKS[task].label_map, skipped):
        if r["split"] == "test":
            n["listed"] += 1
            try:
                there = C.safe_data_path(r["path"], [C.DATA_TRAIN], base=C.REPO).is_file()
            except C.UnsafeData as e:
                raise SystemExit(f"{task} manifest, record {r['id']!r}: {e}; refusing to use this data") from e
            if there:
                n["found"] += 1
            else:
                C.count_absent(r, n)
    return n


def own_footage(C, task: str) -> dict:
    """{listed, found, folder, unlisted} of our own pictures, from the file names alone. ``unlisted``: pictures in our own
    folder that no record of this task names, so nobody trains on them and no "0 missing" shows it."""
    folder = f"data/train/{OWN_FOLDER.get(task, task)}/own"
    p = C.MANIFESTS / f"{task}_manifest.jsonl"
    raw = p.read_bytes() if p.is_file() else b""
    usable = [r for r in C._checked_records(task, raw, C.TASKS[task].label_map, {s: {} for s in (*C.SPLITS, "no split")})
              if r.get("source") == "own_footage"]
    named = {str(r.get("path")).casefold() for r in C.json_records(raw, p.name)}  # also those without a usable label yet
    d = C.REPO / folder
    on_disk = [f.relative_to(C.REPO).as_posix() for f in d.rglob("*") if f.suffix.lower() in PICTURES] if d.is_dir() else []
    return {"listed": len(usable), "found": sum((C.REPO / r["path"]).is_file() for r in usable), "folder": folder,
            "unlisted": sorted(f for f in on_disk if f.casefold() not in named)}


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
                "samples": {s: [] for s in C.SPLITS}, "left_out": {}}
    opened = tuple(opened)
    raw, stats = path.read_bytes(), {}
    real = C.load_real(task, splits=opened, stats=stats)
    sha = hashlib.sha256(raw).hexdigest()
    if stats["manifest"]["sha256"] != sha:
        raise SystemExit(f"{path.name} changed while it was being read; run this again")
    files = {s: stats[s] if s in opened else test_files(C, task, raw) for s in C.SPLITS}
    return {"manifest_sha256": sha, "files": files, "classes": {s: summary(real[s], classes) for s in C.SPLITS},
            "samples": real, "left_out": stats["manifest"]["skipped_by_split"]}


def check_synth(C, task: str, folder: str) -> dict:
    """Drawn pictures of one folder: every listed file must be there, and every class name must be known. ``trained``
    is filled by ``check_usable``."""
    d = C.REPO / folder
    labels = d / "labels.jsonl"
    if not labels.is_file():
        raise SystemExit(f"{task}: the drawn pictures in {folder} are missing ({folder}/labels.jsonl). Draw them "
                         "with train_all.py --draw, copy that folder, or leave this task out with --tasks")
    n: Counter = Counter()
    missing = 0
    raw = labels.read_bytes()
    try:
        rows = C.json_records(raw, f"{folder}/labels.jsonl")
    except C.UnsafeData as e:
        raise SystemExit(f"{e}; refusing to use this data") from None
    for r in rows:
        if r["label"] not in C.TASKS[task].classes:
            raise SystemExit(f"{folder}: unknown label {r['label']!r}; refusing to use this data")
        n[r["label"]] += 1
        try:
            missing += not C.safe_data_path(r["path"], [d], base=d).is_file()
        except C.UnsafeData as e:
            raise SystemExit(f"{folder}: {e}; refusing to use this data") from e
    return {"labels_sha256": hashlib.sha256(raw).hexdigest(), "listed": sum(n.values()),
            "found": sum(n.values()) - missing, "missing": missing, "trained": {}}


def check_usable(C, task: str, synth: dict[str, dict], scored_only: str | None, val_frac: float) -> None:
    """Would the trainer and the evaluation accept these drawn pictures? By the trainer's own loader, and by opening
    every one, so a bad picture is found now and not after hours of training other tasks. ``scored_only`` is the folder
    that is not trained on. Fills ``trained``: pictures per class, without those the trainer holds out for choosing."""
    classes, need = C.TASKS[task].classes, task == "belt"
    tr, va = C.load_synth([C.REPO / f for f in synth], val_frac=val_frac, classes=classes, need_sha256=need)
    for s in tr + va:
        try:
            C.read_image(s)
        except C.UnsafeData as e:
            raise SystemExit(f"{task} drawn pictures: {e}; refusing to use this data") from e
    for folder, info in synth.items():
        if folder != scored_only:
            here = (C.REPO / folder).resolve()
            n = Counter(s.y for s in tr if Path(s.path).is_relative_to(here))
            info["trained"] = {c: n[y] for y, c in enumerate(classes) if n[y]}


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
    """What a model of this run has seen: hashes, groups and photos of train and val, and val by itself (all checked
    again before a final test)."""
    seen = real["samples"]["train"] + real["samples"]["val"]
    return {"sha256": sorted({s.sha256.lower() for s in seen}), "groups": sorted({s.group for s in seen}),
            "parents": sorted({s.parent for s in seen if s.parent is not None}), "val": labels_of(real["samples"]["val"])}


def labels_of(samples: list) -> dict[str, list]:
    """{sha256: [id, class number]}"""
    return {s.sha256.lower(): [s.rid, s.y] for s in samples}


def test_identity(samples: list) -> str:
    """The same for the same test pictures with the same labels, whatever else changed in the lists. Who labelled a picture and
    its group count too: the report says how many a person labelled and how many groups there are."""
    rows = sorted([s.sha256.lower(), s.y, str(s.label_source), str(s.group)] for s in samples)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


def shown(ids: list) -> str:
    """The first ids, for the terminal and the table. They are free text from another person: a line break or an
    escape code in one must not forge or hide a line."""
    return ", ".join(ascii(str(i))[:80] for i in ids[:5])


def require_unseen(task: str, test: list, used: dict, split: str = "test") -> None:
    sha, groups, parents = set(used["sha256"]), set(used["groups"]), set(used["parents"])
    if bad := [s.rid for s in test if s.sha256.lower() in sha or s.group in groups or s.parent in parents]:
        raise SystemExit(f"{task}: {len(bad)} {split} pictures, or others of their filming day or photo, were train"
                         f"{' or val' if split == 'test' else ''} pictures when this model was made (e.g. {bad[0]!r}); its {split} score would not be honest")


def require_same_pictures(task: str, real: dict, used: dict) -> None:
    """Before a run goes on with training or scoring: the lists can be the same while a public picture went away or came
    back. The model would then learn a picture that the run does not count as seen, or be chosen and scored on different val pictures."""
    if (now := used_pictures(real)) != used:
        new, old = set(now["sha256"]), set(used["sha256"])
        raise SystemExit(f"cannot go on with this run: the {task} train and val pictures on this disk are not the ones it started with "
                         f"({len(old - new)} are gone, {len(new - old)} came back). Start a new run")


def many_left_out(files: dict, share: float) -> str:
    """'; WARNING...' when more than this share of the listed pictures of any split was left out."""
    return "; WARNING: that is many, were they downloaded at all?" if any(
        f.get("public_missing", 0) > share * f["listed"] for f in files.values()) else ""


def pixels_sha256(img) -> str:
    """The same for a picture and for a copy of it that was saved again without loss."""
    return hashlib.sha256(repr(img.shape).encode() + img.tobytes()).hexdigest()


def require_same_val(task: str, val: list, used: dict) -> None:
    """The final test chooses the limit on val again, so val must still be what it was: pictures the model was fitted to
    would give a limit that looks safe and is not."""
    new, old = labels_of(val), used["val"]
    if bad := [v[0] for s, v in (old | new).items() if s not in old or s not in new or old[s][1] != new[s][1]]:
        raise SystemExit(f"{task}: the val pictures are not the ones this run started with ({len(bad)} differ, e.g. "
                         f"{shown(bad[:1])}; one that is not on this disk now, or was not then, differs too), so its limit would be chosen on other pictures; start a new run")


def changed_since(earlier: list[dict], now: list) -> list[str]:
    """Ids of pictures that an earlier final test scored and that are now gone from the test split or labelled otherwise."""
    new, bad = labels_of(now), {}
    for test in earlier:
        bad |= {s: rid for s, (rid, y) in test["pictures"].items() if s not in new or new[s][1] != y}
    return sorted(map(str, bad.values()))


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()
