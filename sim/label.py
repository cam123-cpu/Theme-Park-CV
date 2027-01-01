"""Confirms the labels of simulated pictures. For real pictures a person must do that; here the simulator knows the truth.

    .venv/bin/python -m sim.label --project <a practice copy of the project>

It only works in a practice copy: one that holds a file SIMULATION_ONLY.txt. So it can never confirm real pictures."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from .film import states

MARK = "SIMULATION_ONLY.txt"
BAR = {"up": "OPEN", "halfway": "PARTIAL", "down": "CLOSED_UNVERIFIED"}
BELT = {"on": "BUCKLED", "off": "UNBUCKLED", "covered": "no_belt_visible"}


def truth(shot: str, seat: int, seconds: float) -> dict[str, str]:
    """What the simulator drew for this seat (0 or 1) at this moment of the clip."""
    st = states(shot, round(seconds * 10))[seat]
    return {
        "restraint": "no_restraint_visible" if st.lap_covered else BAR[st.bar],
        "belt": BELT[st.belt],
        "phone": "phone" if st.hands.startswith("phone") else "no_phone",
    }


def confirm(project: Path) -> Counter:
    if not (project / MARK).is_file():
        raise SystemExit(f"{project} is not a practice copy: it has no {MARK}. Labels of real pictures need a person")
    clips = {hashlib.sha256(p.read_bytes()).hexdigest()[:10]: p.stem.split("_", 2)[2] for p in (project / "data" / "footage").glob("day*.mp4")}
    done: Counter = Counter()
    for task in ("restraint", "belt", "phone"):
        path = project / "training" / "data" / f"{task}_manifest.jsonl"
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in rows:
            if r.get("source") == "own_footage" and r["clip_id"] in clips:
                r["label"] = truth(clips[r["clip_id"]], int(r["seat_id"][-1]) - 1, r["clip_time_s"])[task]
                r["label_source"], r["labeled_at"] = "human", datetime.now(UTC).isoformat(timespec="seconds")
                done[task, r["split"], r["label"]] += 1
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=Path, required=True)
    for (task, split, label), n in sorted(confirm(ap.parse_args().project.resolve()).items()):
        print(f"{task:10} {split:6} {label:22} {n}")


if __name__ == "__main__":
    main()
