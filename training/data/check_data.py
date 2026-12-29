"""The data check: do we have enough of OUR OWN labelled images to train and test, before Cam spends hours training?

    .venv/bin/python training/data/check_data.py

(Windows: .venv\\Scripts\\python.) It only READS the manifests; it never changes them.

For each task (restraint = lap bar, belt, phone) it prints:
  1. our own images per label and split, and how many a person confirmed
  2. the filming days, clips and cameras in each split
  3. images listed in the manifest but missing on disk
  4. pictures listed twice (Cam's training refuses such a list)
  5. READY, or NOT READY with every reason

What counts:
  * Only our own footage (source "own_footage"). Internet pictures are also in the manifests; they are
    shown as a single number and never count towards READY.
  * Only labels with label_source "human" count as confirmed. "staged" (a suggestion at import) and
    "ai_assisted" do not: a safety gate needs a person (docs/team/CONTRACTS.md, section 1).
  * A record with an "excluded" key never counts, whatever its value. Nor does a phone picture whose seat picture is
    excluded: zip_images.py leaves it out, so Cam never gets it.

READY needs a train, a val and a test day with confirmed images, no day in two splits, no picture listed twice,
none of our own images missing, and on the test day at least the numbers in TEST_DAY_NEEDS. Fewer than the numbers in
TEST_DAY_WARN_BELOW gives a WARNING but can still be READY. A missing or unreadable
manifest is NOT READY. Exit code 0 only when every task is READY.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TASKS = ("restraint", "belt", "phone")
SPLITS = ("train", "val", "test")
OWN = "own_footage"
CONFIRMED_BY = "human"
# Label vocabularies, as in docs/team/CONTRACTS.md section 1 (and common.py).
LABELS = {
    "restraint": ("OPEN", "PARTIAL", "CLOSED_UNVERIFIED", "LOCKED", "no_restraint_visible", "unsure"),
    "belt": ("UNBUCKLED", "BUCKLED", "no_belt_visible", "unsure"),
    "phone": ("phone", "no_phone", "unsure"),
}
# The test day needs at least this many confirmed images: (what, labels that count, how many).
TEST_DAY_NEEDS = {
    "restraint": [("OPEN or PARTIAL", ("OPEN", "PARTIAL"), 200)],
    # Without a hidden belt on the test day, the belt gate (training/eval/eval_belt.py) gives the model no threshold.
    "belt": [("UNBUCKLED", ("UNBUCKLED",), 200), ("no_belt_visible (hidden belt)", ("no_belt_visible",), 1)],
    "phone": [("wrist crops (phone or no_phone)", ("phone", "no_phone"), 200), ("phone", ("phone",), 50)],
}
# Enough to be READY, but risky below this number: (what, labels that count, how many, why).
TEST_DAY_WARN_BELOW = {
    "belt": [("no_belt_visible (hidden belt)", ("no_belt_visible",), 200,
              "with fewer, a single wrong answer fails the belt gate")],
}  # fmt: skip
NO_LABEL = "(no label)"
SHOW_MISSING = 10


def manifest_file(manifest_dir: Path, task: str) -> Path:
    return manifest_dir / f"{task}_manifest.jsonl"


def load(manifest_dir: Path, task: str) -> tuple[list[dict], str | None]:
    """Records of one manifest, read only. Returns (records, problem); a problem means NOT READY."""
    p = manifest_file(manifest_dir, task)
    if not p.is_file():
        return [], f"{p.name} does not exist"
    out = []
    with p.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                return [], f"{p.name} line {n} is not valid JSON"
            if not isinstance(r, dict):
                return [], f"{p.name} line {n} is not a record"
            out.append(r)
    return out, None


def is_own(r: dict) -> bool:
    return r.get("source") == OWN


def is_excluded(r: dict) -> bool:
    return "excluded" in r


def without_gone_seats(loaded: dict[str, tuple[list[dict], str | None]]) -> int:
    """Treat a phone picture as excluded when its seat picture is (as zip_images.py does). Only in memory.
    Returns how many were not excluded themselves."""
    gone = {r.get("id") for t in ("restraint", "belt") for r in loaded[t][0] if is_own(r) and is_excluded(r)} - {None}
    recs, problem = loaded["phone"]
    cut = [is_own(r) and not is_excluded(r) and r.get("seat_crop_id") in gone for r in recs]
    loaded["phone"] = [{**r, "excluded": "seat_excluded"} if c else r for r, c in zip(recs, cut, strict=True)], problem
    return sum(cut)


def is_confirmed(r: dict) -> bool:
    return r.get("label_source") == CONFIRMED_BY and r.get("label") not in (None, "", "unsure")


def day_of(r: dict) -> str:
    return str(r.get("group_id") or r.get("capture_day") or "(no day)")


def days_in_two_splits(all_records: dict[str, list[dict]]) -> dict[str, list[str]]:
    """Own-footage days found in more than one split, across ALL manifests (excluded records included)."""
    seen: dict[str, set[str]] = defaultdict(set)
    for recs in all_records.values():
        for r in recs:
            if is_own(r):
                seen[day_of(r)].add(str(r.get("split")))
    return {day: sorted(s) for day, s in sorted(seen.items()) if len(s) > 1}


def missing_on_disk(recs: list[dict], root: Path) -> tuple[list[str], int]:
    """(own images not excluded but missing, number of other images missing)."""
    own, other = [], 0
    for r in recs:
        path = r.get("path")
        if is_excluded(r) or (path and (root / path).is_file()):
            continue
        if is_own(r):
            own.append(str(path or f"(no path) {r.get('id')}"))
        else:
            other += 1
    return sorted(set(own)), other


def listed_twice(recs: list[dict]) -> list[list[str]]:
    """Ids of records (not excluded, any source) that hold the very same picture."""
    ids: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        if not is_excluded(r) and r.get("sha256"):
            ids[str(r["sha256"]).lower()].append(str(r.get("id")))
    return [i for i in ids.values() if len(i) > 1]


def check_task(
    task: str, recs: list[dict], problem: str | None, leaks: dict[str, list[str]], root: Path
) -> dict:
    """Everything printed for one task, and the reasons it is not ready (empty list = READY)."""
    reasons = [problem] if problem else []
    own = [r for r in recs if is_own(r)]
    live = [r for r in own if not is_excluded(r)]
    counts = Counter((str(r.get("label") or NO_LABEL), str(r.get("split"))) for r in live)
    confirmed = Counter((str(r["label"]), str(r.get("split"))) for r in live if is_confirmed(r))
    bad_split = [r for r in live if r.get("split") not in SPLITS]

    per_split = {}
    for s in SPLITS:
        rs = [r for r in live if r.get("split") == s]
        per_split[s] = {
            "days": sorted({day_of(r) for r in rs}),
            "confirmed_days": sorted({day_of(r) for r in rs if is_confirmed(r)}),
            "clips": len({r.get("clip_id") for r in rs if r.get("clip_id")}),
            "cameras": sorted({str(r.get("camera_id")) for r in rs if r.get("camera_id")}),
        }
        if not problem and not per_split[s]["confirmed_days"]:
            reasons.append(f"no {s} day with images a person confirmed")
    if bad_split:
        reasons.append(f"{len(bad_split)} of our images have no train, val or test split")
    for day, splits in leaks.items():
        reasons.append(
            f"day {day} is in {len(splits)} splits ({', '.join(splits)}); one day must be in one split"
        )

    test_needs = []
    for what, labels, need in TEST_DAY_NEEDS[task]:
        have = sum(confirmed.get((lab, "test"), 0) for lab in labels)
        test_needs.append((what, have, need))
        if not problem and have < need:
            reasons.append(f"the test day has {have} confirmed {what}, needs at least {need}")

    warnings = []
    for what, labels, enough, why in TEST_DAY_WARN_BELOW.get(task, []):
        have = sum(confirmed.get((lab, "test"), 0) for lab in labels)
        if 0 < have < enough:  # 0 is already a reason above
            warnings.append(f"the test day has {have} confirmed {what}; aim for {enough}: {why}")

    if twice := listed_twice(recs):
        reasons.append(f"{len(twice)} pictures are listed twice, for example {' and '.join(twice[0][:2])}. "
                       "Exclude the extra ones with x in the label tool")  # fmt: skip

    missing_own, missing_other = missing_on_disk(recs, root)
    if missing_own:
        reasons.append(f"{len(missing_own)} of our images are listed but missing on disk")

    return {
        "task": task, "own": len(own), "excluded": len(own) - len(live), "other": len(recs) - len(own),
        "counts": counts, "confirmed": confirmed, "per_split": per_split, "test_needs": test_needs,
        "missing_own": missing_own, "missing_other": missing_other, "reasons": reasons,
        "warnings": warnings,
    }  # fmt: skip


def check(manifest_dir: Path, root: Path) -> list[dict]:
    loaded = {t: load(manifest_dir, t) for t in TASKS}
    cut = without_gone_seats(loaded)
    leaks = days_in_two_splits({t: recs for t, (recs, _) in loaded.items()})
    results = [check_task(t, recs, problem, leaks, root) for t, (recs, problem) in loaded.items()]
    if cut:
        results[TASKS.index("phone")]["warnings"].append(
            f"{cut} phone pictures are not counted, because their seat picture is excluded. Press x on them in the phone "
            "list too, or Cam's training calls them missing")  # fmt: skip
    return results


def report(res: dict) -> str:
    task = res["task"]
    lines = [f"== {task} ==", f"Our own images: {res['own']} ({res['excluded']} excluded, not counted). "
             f"Internet images: {res['other']} (never counted for READY)."]  # fmt: skip
    lines.append("Each cell: confirmed by a person / all.")
    lines.append(f"{'label':<22}" + "".join(f"{s:>14}" for s in SPLITS))
    known = list(LABELS[task])
    extra = sorted({lab for lab, _ in res["counts"]} - set(known) - {NO_LABEL})
    for lab in [*known, *extra, NO_LABEL]:
        cells = [f"{res['confirmed'].get((lab, s), 0)} / {res['counts'].get((lab, s), 0)}" for s in SPLITS]
        lines.append(f"{lab:<22}" + "".join(f"{c:>14}" for c in cells))
    lines.append("Days in each split (setups are not recorded in the manifest; clips are):")
    for s in SPLITS:
        d = res["per_split"][s]
        days = ", ".join(d["days"]) or "none"
        lines.append(f"  {s:<5}: {len(d['days'])} day(s) [{days}], {d['clips']} clip(s), "
                     f"camera(s): {', '.join(d['cameras']) or 'none'}")  # fmt: skip
    lines.append("Test day needs: " + "; ".join(f"{w} {have}/{need}" for w, have, need in res["test_needs"]))
    lines.append(f"Missing on disk: {len(res['missing_own'])} of our images")
    lines += [f"  {p}" for p in res["missing_own"][:SHOW_MISSING]]
    if len(res["missing_own"]) > SHOW_MISSING:
        lines.append(f"  ... and {len(res['missing_own']) - SHOW_MISSING} more")
    if res["missing_other"]:
        lines.append(f"  ({res['missing_other']} internet images are not on this computer; not counted)")
    lines += [f"WARNING: {w}" for w in res["warnings"]]
    if res["reasons"]:
        lines.append("NOT READY, because:")
        lines += [f"  - {r}" for r in res["reasons"]]
    else:
        lines.append("READY")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest-dir", type=Path, default=REPO / "training" / "data")
    ap.add_argument("--root", type=Path, default=REPO, help="folder the manifest paths are relative to")
    a = ap.parse_args(argv)
    results = check(a.manifest_dir, a.root)
    print("\n\n".join(report(r) for r in results))
    not_ready = [r["task"] for r in results if r["reasons"]]
    print("\nOverall: " + ("READY" if not not_ready else f"NOT READY ({', '.join(not_ready)})"))
    return 1 if not_ready else 0


if __name__ == "__main__":
    sys.exit(main())
