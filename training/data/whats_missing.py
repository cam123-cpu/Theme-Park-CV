"""What is still missing after a filming day? Counts combinations, such as "bar halfway, belt off, dark".

    .venv/bin/python training/data/whats_missing.py

(Windows: .venv\\Scripts\\python.) It only READS the lists and the pictures. It changes nothing.

check_data.py counts labels. It does not notice when every halfway bar was filmed in bright light. For each split this
counts bar x belt x light, and for phones: phone or no phone x light. It ends with the five emptiest combinations.

What counts:
  * Only our own footage, without excluded pictures (nor the phone picture of an excluded seat picture).
  * "Confirmed": a person confirmed the label (label_source "human"); for a seat picture both the bar and the belt.
    "Suggested": every other label, such as "staged" from the import. The two are always shown apart.
  * The five emptiest go by confirmed + suggested: what is filmed but not confirmed needs a label, not another film.
  * Only combinations that docs/FILMING.md films are ranked, and only for days that have footage.
  * A picture without a label, marked "unsure", or not on this computer cannot be counted. The report says how many.

Light is the average brightness of the picture, from 0 (black) to 255 (white). The two limits below are a first guess,
made before any filming: dark clothes also make a picture darker. Look at some pictures before you trust them.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from check_data import SPLITS, TASKS, is_confirmed, is_excluded, is_own, load, without_gone_seats

REPO = Path(__file__).resolve().parents[2]
DARK_BELOW, BRIGHT_FROM = 80, 160
LIGHTS = ("dark", "normal", "bright")
DAY = {"train": 1, "val": 2, "test": 3}
BAR = {"OPEN": "up", "PARTIAL": "halfway", "CLOSED_UNVERIFIED": "down", "LOCKED": "down", "no_restraint_visible": "covered"}
BELT = {"UNBUCKLED": "off", "BUCKLED": "on", "no_belt_visible": "covered"}
PHONE = {"phone": "phone in hand", "no_phone": "no phone"}
# The clips of docs/FILMING.md. Nobody films the other four (such as bar covered, belt on), so they are never a gap.
PLANNED = [(bar, belt) for bar in ("up", "halfway", "down") for belt in ("off", "on")] + [
    ("down", "covered"), ("covered", "covered")]  # fmt: skip
SEAT_ROWS = [f"bar {bar}, belt {belt}" for bar in dict.fromkeys(BAR.values()) for belt in BELT.values()]
PLANNED_ROWS = [f"bar {bar}, belt {belt}" for bar, belt in PLANNED] + list(PHONE.values())
SHOW = 5


def light_of(path: Path) -> str | None:
    """dark, normal or bright; None if there is no readable picture."""
    try:
        data = np.frombuffer(path.read_bytes(), np.uint8)
    except OSError:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if img is None:
        return None
    mean = float(img.mean())
    return "dark" if mean < DARK_BELOW else "bright" if mean >= BRIGHT_FROM else "normal"


def pictures(loaded: dict[str, tuple[list[dict], str | None]]) -> list[tuple[str, dict, str | None, bool]]:
    """(kind, record, table row or None without a usable label, confirmed) for every picture of ours that is not excluded.
    A seat picture stands in the bar and the belt list under one id: here it is one picture."""
    without_gone_seats(loaded)
    bar, belt = ({r.get("id"): r for r in loaded[t][0] if is_own(r)} for t in ("restraint", "belt"))
    out = []
    for rid in dict.fromkeys([*bar, *belt]):
        both = [r for r in (bar.get(rid), belt.get(rid)) if r]
        if any(map(is_excluded, both)):
            continue
        a, b = (BAR.get(bar.get(rid, {}).get("label")), BELT.get(belt.get(rid, {}).get("label")))
        out.append(("seat", both[0], f"bar {a}, belt {b}" if a and b else None, all(map(is_confirmed, both))))
    out += [("phone", r, PHONE.get(r.get("label")), is_confirmed(r))
            for r in loaded["phone"][0] if is_own(r) and not is_excluded(r)]  # fmt: skip
    return out


def count(pics: list[tuple[str, dict, str | None, bool]], root: Path) -> dict:
    """cells[split, row, light, confirmed] -> pictures, and how many could not be counted, with the reason."""
    res = {"cells": Counter(), "filmed": Counter(), "no_label": Counter(), "no_picture": 0, "no_split": 0}
    for kind, r, row, confirmed in pics:
        if r.get("split") not in SPLITS:
            res["no_split"] += 1
            continue
        res["filmed"][r["split"], kind] += 1
        if row is None:
            res["no_label"][kind] += 1
            continue
        path = r.get("path")
        light = light_of(root / path) if isinstance(path, str) and path else None
        if light is None:
            res["no_picture"] += 1
            continue
        res["cells"][r["split"], row, light, confirmed] += 1
    return res


def table(res: dict, split: str) -> list[str]:
    lines = [f"== {split} (filming day {DAY[split]}) =="]
    seats, phones = res["filmed"][split, "seat"], res["filmed"][split, "phone"]
    if not seats + phones:
        return [*lines, "No footage of our own yet."]
    lines += [f"{seats} seat pictures, {phones} phone pictures. Each cell: confirmed + suggested.",
              f"{'':<28}" + "".join(f"{x:<12}" for x in LIGHTS).rstrip()]  # fmt: skip
    for row in [*SEAT_ROWS, *PHONE.values()]:
        cells = [f"{res['cells'][split, row, x, True]} + {res['cells'][split, row, x, False]}" for x in LIGHTS]
        note = "" if row in PLANNED_ROWS else "(not in the filming plan)"
        lines.append((f"{row:<28}" + "".join(f"{c:<12}" for c in cells) + note).rstrip())
    return lines


def emptiest(res: dict) -> list[str]:
    """The last part of the report. Ties: the latest filming day first, because that is the one to repair now."""
    cells = res["cells"]
    if not cells:
        return ["No picture could be counted, so nothing can be said about what is missing."]
    filmed = [s for s in reversed(SPLITS) if any(res["filmed"][s, kind] for kind in ("seat", "phone"))]
    ranked = sorted(((cells[s, row, x, True] + cells[s, row, x, False], cells[s, row, x, True], s, row, x)
                     for s in filmed for row in PLANNED_ROWS for x in LIGHTS), key=lambda c: c[:2])  # fmt: skip
    lines = [f"THE EMPTIEST {SHOW} COMBINATIONS (of the clips in docs/FILMING.md, on days with footage):"]
    if res["no_label"]:
        lines.append("Label them first: pictures without a label are not counted here, so this list can ask for clips you "
                     "already have.")  # fmt: skip
    if res["no_picture"]:
        lines.append("Pictures are missing on this computer, so this list can be wrong.")
    for n, (total, sure, split, row, light) in enumerate(ranked[:SHOW], 1):
        words = "normal light" if light == "normal" else light
        lines.append(f"{n}. film more: {row}, {words} ({split}: {sure} confirmed, {total - sure} suggested)")
    last = ranked[SHOW - 1][:2]
    if more := sum(c[:2] == last for c in ranked[SHOW:]):
        lines.append(f"{more} more are just as empty as number {SHOW}: see the tables.")
    return lines


def report(manifest_dir: Path, root: Path) -> tuple[str, int]:
    loaded = {t: load(manifest_dir, t) for t in TASKS}
    exists = {t: (manifest_dir / f"{t}_manifest.jsonl").is_file() for t in TASKS}
    if broken := [problem for t, (_, problem) in loaded.items() if problem and exists[t]]:
        return "\n".join([*broken, "Repair the list first. Nothing was counted."]), 1
    pics = pictures(loaded)
    if not pics:
        return "No footage of our own yet, so nothing can be said about what is missing.", 0
    res = count(pics, root)
    parts = [[f"Light is the average brightness of a picture (0 to 255): dark below {DARK_BELOW}, bright from {BRIGHT_FROM}. "
              "These limits are a first guess."]]  # fmt: skip
    parts += [table(res, s) for s in SPLITS]
    notes = [f"{t}_manifest.jsonl does not exist." for t in TASKS if not exists[t]]
    if res["no_label"]:
        notes.append(f"{res['no_label']['seat']} seat pictures and {res['no_label']['phone']} phone pictures are not counted: "
                     'no label yet, or "unsure" (a seat picture needs a bar and a belt label).')  # fmt: skip
    if res["no_picture"]:
        notes.append(f"{res['no_picture']} pictures are not counted: missing on this computer, or not readable.")
    if res["no_split"]:
        notes.append(f"{res['no_split']} pictures have no train, val or test split, and are not counted.")
    parts += [notes] if notes else []
    parts.append(emptiest(res))
    return "\n\n".join("\n".join(p) for p in parts), 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest-dir", type=Path, default=REPO / "training" / "data")
    ap.add_argument("--root", type=Path, default=REPO, help="folder the manifest paths are relative to")
    a = ap.parse_args(argv)
    text, code = report(a.manifest_dir, a.root)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
