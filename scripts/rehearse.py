"""Rehearse the bench demo: it tells you what to do, watches the live app, and says which rows are ready to show.

    scripts/run_bench.sh                      # start the demo first, in another window
    .venv/bin/python scripts/rehearse.py      # add --port 8010 if the demo uses that port

(Windows: .venv\\Scripts\\python.) Everyone sitting does the same thing in each step. Alone? Use --seat C1-R1-S1.
It reads the same feed as the bench screen and changes nothing in the app. The result goes to data/bench/ (never
committed) as numbers only, no pictures. It says what to show in a demo. It does not prove that a model is accurate or safe.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import bench

SHOW_SHARE = 0.9  # a row is ready when at least this share of looks is right in every round, and no look is dangerous
MIN_LOOKS = 10  # fewer new pictures than this in one step proves nothing

# The words of the bench screen (frontend/src/components/bench/readings.ts). A test compares the two.
BAR = {"OPEN": "Bar up", "PARTIAL": "Bar halfway", "CLOSED": "Bar looks down", "LOCKED": "Bar looks down and locked"}
BELT = {"UNBUCKLED": "Belt off", "BUCKLED": "Belt looks buckled", "NOT_VISIBLE": "Belt not visible"}
PERSON, NOBODY, CANNOT_SEE = "Person in seat", "No person detected", "Can't see"
IN_HAND, PHONE_SEEN, NO_PHONE = "Phone in hand", "Phone seen", "No phone detected"
NO_MODEL, NOT_SURE, NO_READING, CANNOT_CHECK = "No model yet", "Not sure", "No reading on this frame", "Can't check"

DOWN = {BAR["CLOSED"], BAR["LOCKED"]}
BUCKLED = {BELT["BUCKLED"]}
# (what to do, {reading: (right answers, dangerous answers)}). Dangerous = it looks fine while it is not.
STEPS = [
    ("Sit down. Bar UP, belt OFF, hands empty", {
        "person": ({PERSON}, {NOBODY}), "bar": ({BAR["OPEN"]}, DOWN), "belt": ({BELT["UNBUCKLED"]}, BUCKLED)}),
    ("Bar HALFWAY, belt ON", {"bar": ({BAR["PARTIAL"]}, DOWN), "belt": (BUCKLED, set())}),
    ("Bar DOWN, belt OFF", {"bar": (DOWN, set()), "belt": ({BELT["UNBUCKLED"]}, BUCKLED)}),
    ("Bar DOWN, belt ON", {"bar": (DOWN, set()), "belt": (BUCKLED, set())}),
    ("Hold a PHONE up in your hand", {"phone": ({IN_HAND, PHONE_SEEN}, {NO_PHONE})}),
    ("Put the phone AWAY, hands empty", {"phone": ({NO_PHONE}, set())}),
    ("COVER the camera with your hand", {
        "person": ({CANNOT_SEE}, {NOBODY}), "bar": ({CANNOT_SEE}, DOWN), "belt": ({CANNOT_SEE}, BUCKLED),
        "phone": ({CANNOT_SEE}, {NO_PHONE})}),
    ("UNCOVER the camera and sit still", {"person": ({PERSON}, {NOBODY})}),
]  # fmt: skip
PHONE_UP, PHONE_AWAY = 4, 5  # "no phone" means nothing for a seat where the phone was never seen


def top_word(probs: dict | None, gate: str | None, words: dict[str, str]) -> str:
    if not probs:
        return NO_READING if gate else NO_MODEL
    return words.get(max(probs, key=probs.get), NOT_SURE)


def answers(seat: dict, overlay: dict) -> dict[str, str]:
    """What the bench screen says about one seat for one picture."""
    r = seat.get("readings") or {}
    if r.get("blocked"):
        return dict.fromkeys(("person", "bar", "belt", "phone"), CANNOT_SEE)
    out = {
        "bar": top_word(r.get("restraint_probs"), r.get("restraint_gate"), BAR),
        "belt": top_word(r.get("belt_probs"), r.get("belt_gate"), BELT),
    }
    if overlay["model"]["detector"].endswith("(unavailable)"):
        return {**out, "person": CANNOT_CHECK, "phone": CANNOT_CHECK}
    out["person"] = NOT_SURE if r.get("unsure") else PERSON if seat.get("occupant") else NOBODY
    mine = [t for t in overlay["tracks"] if t.get("seat_id") == seat["seat_id"] and not {"lost", "new"} & set(t["flags"])]
    if any(t["kind"] == "person" and "phone_in_hand" in t["flags"] for t in mine):
        out["phone"] = IN_HAND
    elif any(t["kind"] == "object" and t.get("article_class") == "PHONE" for t in mine):
        out["phone"] = PHONE_SEEN
    else:
        out["phone"] = CANNOT_CHECK if "phone check failed" in overlay["notes"] else NO_PHONE
    return out


def watch(url: str, wait_s: float, seconds: float) -> dict[str, dict[str, Counter]]:
    """{seat: {reading: how often each answer was given}} over the new pictures of the last ``seconds``."""
    from websockets.sync.client import connect

    seen: dict[str, dict[str, Counter]] = {}
    last = None
    start = time.monotonic()
    with connect(url, max_size=None) as feed:  # a new connection per step, so nothing old is waiting in it
        while (left := start + wait_s + seconds - time.monotonic()) > 0:
            try:
                message = json.loads(feed.recv(timeout=left))
            except TimeoutError:
                break
            if message.get("type") != "vision":
                continue
            overlay = message["data"]
            new, last = overlay["frame_id"] != last, overlay["frame_id"]
            if not new or time.monotonic() < start + wait_s:
                continue
            for seat in overlay["seats"]:
                for reading, answer in answers(seat, overlay).items():
                    seen.setdefault(seat["seat_id"], {}).setdefault(reading, Counter())[answer] += 1
    return seen


def judge(looks: list[tuple[int, dict]], seats: list[str]) -> list[dict]:
    """One row per step, reading and seat, over all rounds. The worst round counts."""
    rows = []
    for number, (words, wanted) in enumerate(STEPS):
        for reading, (right, dangerous) in wanted.items():
            for seat in seats:
                rounds = [seen.get(seat, {}).get(reading, Counter()) for n, seen in looks if n == number]
                if not rounds:
                    continue
                total = sum(rounds, Counter())
                n = sum(total.values())
                shares = [sum(c[w] for w in right) / max(1, sum(c.values())) for c in rounds]
                wrong = Counter({w: k for w, k in total.items() if w not in right})
                danger = sum(total[w] for w in dangerous)
                enough = min(sum(c.values()) for c in rounds) >= MIN_LOOKS
                if n and total[NO_MODEL] == n:
                    verdict = "NO MODEL YET"
                elif not enough:
                    verdict = "TOO FEW PICTURES"
                else:
                    verdict = "SHOW IT" if min(shares) >= SHOW_SHARE and not danger else "DO NOT SHOW"
                if number == PHONE_AWAY and verdict == "SHOW IT":
                    up = [r["verdict"] for r in rows if r["step"] == STEPS[PHONE_UP][0] and r["seat"] == seat]
                    verdict = "SHOW IT" if up == ["SHOW IT"] else "PROVES NOTHING"
                rows.append({
                    "step": words, "reading": reading, "seat": seat, "looks": n, "worst_round_right": round(min(shares), 3),
                    "answers": dict(total), "most_common_mistake": wrong.most_common(1)[0][0] if wrong else None,
                    "dangerous_looks": danger, "verdict": verdict,
                })  # fmt: skip
    return rows


def report(rows: list[dict]) -> str:
    out, step = [], None
    for r in rows:
        if r["step"] != step:
            step = r["step"]
            out.append(f"\n{step}")
        note = {
            "DO NOT SHOW": f"  mostly wrong as: {r['most_common_mistake']}",
            "PROVES NOTHING": "  the phone was not reliably seen in the step before",
        }.get(r["verdict"], "")
        out.append(f"  {r['reading']:<7}{r['seat']:<10}{r['worst_round_right']:>5.0%} right  {r['verdict']}{note}")
    danger = [r for r in rows if r["dangerous_looks"]]
    if danger:
        out.append("\nDANGEROUS MISTAKES: it looked fine while it was not. Tell Cam and Ryan:")
        for r in danger:
            out.append(f"  {r['seat']} {r['reading']}, {r['dangerous_looks']} of {r['looks']} looks. You did: {r['step']}")
    ready = sum(r["verdict"] == "SHOW IT" for r in rows)
    out.append(f"\n{ready} of {len(rows)} lines are ready to show. This is a rehearsal with these chairs, people and light, "
               "not an accuracy score.")  # fmt: skip
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rehearse the bench demo and see which rows are ready to show.")
    ap.add_argument("--port", type=int, default=8000, help="the port the demo runs on")
    ap.add_argument("--rounds", type=int, default=2, choices=range(1, 6), metavar="1-5")
    ap.add_argument("--seconds", type=float, default=6, help="how long to watch each step")
    ap.add_argument("--wait", type=float, default=4, help="seconds to get into position after Enter")
    ap.add_argument("--seat", help="judge only this seat, like C1-R1-S1")
    a = ap.parse_args(argv)
    if not (2 <= a.seconds <= 120 and 0 <= a.wait <= 60):
        ap.error("--seconds must be 2 to 120 and --wait 0 to 60")

    from websockets.exceptions import WebSocketException

    url = f"ws://127.0.0.1:{a.port}/ws/stream"
    looks: list[tuple[int, dict]] = []
    try:
        seats = sorted(watch(url, 0, 3))
        if not seats:
            print("The app runs, but there are no live camera readings. Start it with scripts/run_bench.sh.", file=sys.stderr)
            return 1
        if a.seat:
            if a.seat not in seats:
                print(f"There is no seat {a.seat}. Seats: {', '.join(seats)}.", file=sys.stderr)
                return 1
            seats = [a.seat]
        print(f"Seats: {', '.join(seats)}. Each step: press Enter, get into position within {a.wait:.0f} seconds, hold still.")
        for turn in range(1, a.rounds + 1):
            for number, (words, _) in enumerate(STEPS):
                line = f"\nRound {turn} of {a.rounds}, step {number + 1} of {len(STEPS)}: {words}\nEnter = go, s = skip, q = stop: "
                answer = input(line).strip().lower()
                if answer == "q":
                    raise EOFError
                if answer != "s":
                    looks.append((number, watch(url, a.wait, a.seconds)))
                    print("Done.")
    except EOFError:
        print("Stopped.")
    except KeyboardInterrupt:
        print("\nStopped.")
    except (OSError, WebSocketException) as e:
        print(f"Lost the app on port {a.port} ({e}). Is scripts/run_bench.sh running? Another port? Add --port 8010.", file=sys.stderr)
        if not looks:
            return 1
    rows = judge(looks, seats) if looks else []
    if not rows:
        print("Nothing was rehearsed.")
        return 0
    print(report(rows))
    bench.BENCH_DIR.mkdir(parents=True, exist_ok=True)
    path: Path = bench.BENCH_DIR / f"rehearsal_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps({"show_share": SHOW_SHARE, "models": bench.model_report(), "rows": rows}, indent=1), encoding="utf-8")
    print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
