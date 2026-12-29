"""Zip our own image crops for the team's private drive, so Cam can train on them.

    .venv/bin/python training/data/zip_images.py [--out data/handoff/own_images.zip]

(Windows: .venv\\Scripts\\python.) Labels travel through GitHub (the manifests); images cannot, because the repository
is public. This puts the images in one zip. Cam keeps the zip in data/handoff/ or outside the project, and extracts only
the pictures into the project folder: each file is stored under its manifest path (data/train/...), so it lands where
the manifests say.

What goes in:
  * Only our own footage (source "own_footage"), from the restraint, belt and phone manifests.
  * Never an excluded picture, nor the phone picture cut out of an excluded seat picture.
  * A picture listed in more than one manifest (the bar and the belt share each seat crop) goes in once.

It refuses, and writes nothing, if a seat picture is excluded in the bar or the belt list only, if any listed image is
missing, does not match its sha256, or lies outside data/train/, and if the zip would land where git could commit it.
After a refusal it says which old zip is still there. It never deletes one: a person does that.

It also prints the excluded pictures as a delete list for Cam, and how many records Cam's check should list.
It only reads the manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[2]
TASKS = ("restraint", "belt", "phone")
SPLITS = ("train", "val", "test")
OWN = "own_footage"
IMAGE_ROOT = "data/train/"
DEFAULT_OUT = Path("data") / "handoff" / "own_images.zip"  # data/ is git-ignored
SHOW = 20


class Refused(Exception):
    pass


def read(manifest_dir: Path, task: str) -> list[dict] | None:
    """Records of one manifest (read only), or None if the file does not exist."""
    p = manifest_dir / f"{task}_manifest.jsonl"
    if not p.is_file():
        return None
    out = []
    with p.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise Refused(f"{p.name} line {n} is not valid JSON") from e
            if not isinstance(r, dict):
                raise Refused(f"{p.name} line {n} is not a record")
            out.append(r)
    return out


def safe_path(path: object) -> bool:
    if not isinstance(path, str) or "\\" in path:
        return False
    p = PurePosixPath(path)
    return path.startswith(IMAGE_ROOT) and not p.is_absolute() and ".." not in p.parts


def cam_lists(r: dict) -> bool:
    """Does Cam's check count this record as "listed"? The rule of _checked_records in training/train/common.py."""
    return (not r.get("excluded") and r.get("label") not in (None, "", "unsure")
            and r.get("label_source") != "staged" and r.get("split") in SPLITS)  # fmt: skip


def collect(manifest_dir: Path) -> tuple[dict[str, str | None], Counter, set[str], list[str], dict[str, dict]]:
    """(path -> sha256 of the images to zip, images per task, excluded paths left out, notes,
    task -> {split: records Cam's check lists, "not in zip": how many of them are left out})."""
    wanted: dict[str, str | None] = {}
    per_task: Counter = Counter()
    excluded: set[str] = set()
    notes: list[str] = []
    problems: list[str] = []
    own: dict[str, list[dict]] = {}
    for task in TASKS:
        recs = read(manifest_dir, task)
        if recs is None:
            notes.append(f"{task}_manifest.jsonl not found; nothing from it")
            continue
        own[task] = [r for r in recs if r.get("source") == OWN]
        excluded |= {r.get("path") for r in own[task] if "excluded" in r and isinstance(r.get("path"), str)}
    # Someone took back their consent, but one list does not know it yet: a person must settle that first.
    out_of = {t: {r.get("path"): "excluded" in r for r in own.get(t, [])} for t in ("restraint", "belt")}
    if half := sorted(str(p) for p, x in out_of["restraint"].items() if out_of["belt"].get(p, x) != x):
        raise Refused(listing("pictures are excluded in the bar or the belt list only", half)
                      + "\nOpen the label tool, find each one in the list where it is not excluded, and press x.")  # fmt: skip
    gone_seats = {r.get("id") for t in ("restraint", "belt") for r in own.get(t, []) if "excluded" in r}
    cut_from_gone = [r for r in own.get("phone", []) if "excluded" not in r and r.get("seat_crop_id") in gone_seats]
    if cut_from_gone:
        excluded |= {r["path"] for r in cut_from_gone if isinstance(r.get("path"), str)}
        notes.append(f"{len(cut_from_gone)} phone pictures left out, because their seat picture is excluded. Press x on "
                     "them in the phone list too, or Cam's training calls them missing:")  # fmt: skip
        notes += [f"  {r.get('id')}" for r in cut_from_gone]
    for task, recs in own.items():
        for r in recs:
            path = r.get("path")
            if "excluded" in r or path in excluded:
                continue
            if not safe_path(path):
                problems.append(f"{task} {r.get('id')}: path {path!r} is not under {IMAGE_ROOT}")
                continue
            sha = r.get("sha256")
            if path in wanted and sha and wanted[path] and wanted[path] != sha:
                problems.append(f"{path}: two manifests give different sha256")
            wanted[path] = wanted.get(path) or sha
            per_task[task] += 1
    if problems:
        raise Refused(listing("records are not safe to zip", problems))
    cam = {}
    for task, recs in own.items():
        listed = [r for r in recs if cam_lists(r)]
        cam[task] = {split: sum(r["split"] == split for r in listed) for split in SPLITS}
        cam[task]["not in zip"] = sum(r.get("path") not in wanted for r in listed)
    return wanted, per_task, excluded, notes, cam


def check_files(wanted: dict[str, str | None], root: Path) -> None:
    missing, changed = [], []
    for path, sha in sorted(wanted.items()):
        f = root / path
        if not f.is_file():
            missing.append(path)
        elif sha and hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            changed.append(path)
    if missing:
        raise Refused(listing("images are listed but missing", missing))
    if changed:
        raise Refused(listing("images do not match their sha256 in the manifest", changed))


def listing(what: str, items: list[str]) -> str:
    lines = [f"{len(items)} {what}:"] + [f"  {i}" for i in items[:SHOW]]
    if len(items) > SHOW:
        lines.append(f"  ... and {len(items) - SHOW} more")
    return "\n".join(lines)


def delete_list(excluded: set[str]) -> str:
    """Every excluded picture, never cut short. Only paths under data/train/: Cam deletes what stands here."""
    paths = sorted(p for p in excluded if safe_path(p))
    if not paths:
        return ""
    return "\n".join([
        f"DELETE LIST FOR CAM: {len(paths)} excluded pictures. An older zip, and Cam's disk, can still hold them:",
        *(f"  {p}" for p in paths),
        "Pictures of an import that was undone are in no list any more, so they are not named here. To be sure, Cam deletes "
        "data/train/restraint/own, data/train/phone/own and every older zip before unzipping the new one.",
    ])  # fmt: skip


def cam_numbers(cam: dict[str, dict]) -> str:
    lines = ["Our own records that Cam's check should list (labelled, not unsure, not only suggested):"]
    for task, n in cam.items():
        total = sum(n[s] for s in SPLITS)
        line = f"  {task}: listed={total} (" + " ".join(f"{s}={n[s]}" for s in SPLITS) + ")"
        if n["not in zip"]:
            line += f", but {n['not in zip']} of them not in this zip, so Cam's check calls them missing"
        lines.append(line)
    lines.append("Until Cam's check counts our footage apart, its numbers for restraint and phone also hold public pictures.")
    return "\n".join(lines)


def old_zips(out: Path, root: Path) -> list[Path]:
    """Zips of an earlier run: where this one was going, and in the usual place."""
    places = [out if out.is_absolute() else root / out, root / DEFAULT_OUT]
    return [p for p in dict.fromkeys(places) if p.suffix.lower() == ".zip" and p.is_file()]


def git_could_commit(out: Path) -> bool:
    """False only if git ignores ``out``, or if ``out`` is in no git repository at all. Any failure of git counts as
    True: the repository is public. The repository that is asked is the one the zip goes to."""
    folder = out.parent.resolve()
    target = folder / out.name  # not out.resolve(): a link is replaced itself, not the file it points to
    while not folder.is_dir():
        folder = folder.parent
    # GIT_DIR and the like would send the question to another repository; LC_ALL keeps the answer in English
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {"LC_ALL": "C"}

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, errors="replace", env=env)

    try:
        inside = git("rev-parse", "--is-inside-work-tree")
        if inside.returncode == 0:
            return inside.stdout.strip() != "true" or git("check-ignore", "-q", str(target)).returncode != 0
    except OSError:  # git is not installed or cannot start
        return True
    # A damaged repository gives the same message, but its .git is still there.
    no_repo = "not a git repository (or any" in inside.stderr
    return not no_repo or any(os.path.lexists(d / ".git") for d in (folder, *folder.parents))


def make_zip(manifest_dir: Path, root: Path, out: Path) -> dict:
    out = out if out.is_absolute() else root / out
    if out.suffix.lower() != ".zip":
        raise Refused(f"{out} must end in .zip")
    if git_could_commit(out):
        raise Refused(f"{out} could be committed to git, or git could not say (this repository is public). Use a git-ignored folder "
                      f"such as {DEFAULT_OUT.parent.as_posix()}/ or a folder outside the project.")  # fmt: skip
    wanted, per_task, excluded, notes, cam = collect(manifest_dir)
    if not wanted:
        raise Refused("\n".join(filter(None, ["no own-footage images to zip", delete_list(excluded)])))
    check_files(wanted, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:  # PNG/JPEG are already compressed
            for path in sorted(wanted):
                z.write(root / path, arcname=path)
        with zipfile.ZipFile(part) as z:
            if z.testzip() is not None or len(z.namelist()) != len(wanted):
                raise Refused("the zip did not read back correctly")
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    return {
        "out": out,
        "images": len(wanted),
        "per_task": per_task,
        "excluded": excluded,
        "notes": notes,
        "cam": cam,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help=f"zip to write (default {DEFAULT_OUT.as_posix()})"
    )
    ap.add_argument("--manifest-dir", type=Path, default=REPO / "training" / "data")
    ap.add_argument(
        "--root", type=Path, default=REPO, help="project folder the manifest paths are relative to"
    )
    a = ap.parse_args(argv)
    try:
        res = make_zip(a.manifest_dir, a.root, a.out)
    except (Refused, OSError) as e:
        print(f"REFUSED, nothing written. {e}", file=sys.stderr)
        for old in old_zips(a.out, a.root):
            print(f"\nThe OLD zip is still there: {old}\nIt can hold pictures that were taken out since. Delete it, and "
                  "the copy on the private drive. This program never deletes it for you.", file=sys.stderr)  # fmt: skip
        return 1
    for n in res["notes"]:
        print(f"note: {n}")
    listed = ", ".join(f"{t} {res['per_task'][t]}" for t in TASKS if res["per_task"][t])
    print(
        f"{res['images']} images in {res['out']} (listed in: {listed}; a picture in two lists is stored once)."
    )
    print(f"{len(res['excluded'])} excluded pictures left out.")
    print("\n" + cam_numbers(res["cam"]))
    if res["excluded"]:
        print("\n" + delete_list(res["excluded"]))
    print("\nPut the zip on the private drive, in place of the old one. Cam keeps the zip itself in data/handoff/ or outside "
          "the project. Only the pictures are extracted into the project folder. Never commit it.")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
