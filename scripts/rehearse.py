"""Rehearse the bench demo: it tells you what to do, watches the live app, and says which rows are ready to show.

    scripts/run_bench.sh                                     # start the demo first, in another window
    .venv/bin/python scripts/rehearse.py                     # add --port and its number if the demo uses another one
    .venv/bin/python scripts/rehearse.py --auto --wait 10    # alone: no Enter needed. It beeps, and a Mac speaks

(Windows: .venv\\Scripts\\python.) Everyone sitting does the same thing in each step. Alone? Add --seat C1-R1-S1.
It reads the same feed as the bench screen and changes nothing in the app. The result goes to data/bench/ (never
committed) as numbers only, no pictures. It says what to show in a demo. It does not prove that a model is accurate or safe.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter

import bench

SHOW_SHARE = 0.9  # ready when at least this share of looks is right in every round, and no look is dangerous
MIN_LOOKS = 10  # fewer new pictures than this in one step proves nothing
STALE_S = 1.5  # after this long without a new picture the screen takes the readings away (OVERLAY_STALE_MS in vision.ts)
MIN_ROUNDS = 2  # the demo script says: rehearse every row twice
CLEAR_MS = 1000  # as on the screen: after "Can't see", the view must stay clear this long before readings come back
READINGS = ("person", "bar", "belt", "phone")

# The words of the bench screen (frontend/src/components/bench/readings.ts). Tests compare the two on the same cases.
BAR = {"OPEN": "Bar up", "PARTIAL": "Bar halfway", "CLOSED": "Bar looks down", "LOCKED": "Bar looks down and locked",
       "UNKNOWN": "Not sure"}  # fmt: skip
BELT = {"UNBUCKLED": "Belt off", "BUCKLED": "Belt looks buckled", "NOT_VISIBLE": "Belt not visible"}
PERSON, NOBODY, UNSURE_PERSON = "Person in seat", "No person detected", "Not sure if someone is here"
IN_HAND, PHONE_SEEN, NO_PHONE = "Phone in hand", "Phone seen", "No phone detected"
PHONE_NEAR = "Phone seen near the seats"  # the app saw a phone, but outside every seat area
PHONE_JUST = "Phone seen a moment ago"  # the detector lost it, and the app still follows the place where it was
MAYBE_PHONE = "Maybe a phone"  # the phone model thinks so, but not surely enough for the app to count it
CANNOT_SEE, CANNOT_CHECK, CANNOT_CHECK_PEOPLE = "Can't see", "Can't check", "Can't check for people"
NO_MODEL, NOT_SURE, NO_READING = "No model yet", "Not sure", "No reading on this frame"
NOT_LOADED = "Model file did not load"  # the file is in the models folder but could not be loaded
CAME_BACK = "webcam came back"  # the app's note after the webcam was gone: it may be another camera now
RECORDED = "recorded clip"  # the app's note when the pictures come from a file: nobody can rehearse in front of that
# The classes that mean "not secured" win when together they reach HAZARD_MIN, whichever single class scores highest:
# the backend's own rule (decide() in backend/app/vision/restraint.py and belt.py). Scores arrive rounded to four
# places, which never takes a sum that reached 0.5 below 0.5 (a test checks it).
HAZARD_MIN = 0.5
BAR_KIND = (BAR, ("OPEN", "PARTIAL"), ("CLOSED", "LOCKED"))  # (words, not secured, secured)
BELT_KIND = (BELT, ("UNBUCKLED",), ("BUCKLED",))

DOWN = {BAR["CLOSED"], BAR["LOCKED"]}
BUCKLED = {BELT["BUCKLED"]}
# Somebody sits there in every step. "No person detected" would wave the seat through as empty.
SEATED = ({PERSON}, {NOBODY})
# These chairs have no lock, so "down and locked" claims what nobody can see. The demo script says: it "looks down".
LOOKS_DOWN = ({BAR["CLOSED"]}, {BAR["LOCKED"]})
# Under a jacket nobody can see the bar or the belt, so every answer but "I cannot tell" is a guess.
HIDDEN_BAR = ({NOT_SURE}, DOWN)
HIDDEN_BELT = ({BELT["NOT_VISIBLE"], NOT_SURE}, BUCKLED)
# (what to do, {reading: (right answers, dangerous answers)}). Dangerous = it looks fine while it is not.
STEPS = [
    ("Sit down. Bar UP, belt OFF, hands empty", {
        "person": SEATED, "bar": ({BAR["OPEN"]}, DOWN), "belt": ({BELT["UNBUCKLED"]}, BUCKLED)}),
    ("Bar HALFWAY, belt ON", {"person": SEATED, "bar": ({BAR["PARTIAL"]}, DOWN), "belt": (BUCKLED, set())}),
    ("Bar DOWN, belt OFF", {"person": SEATED, "bar": LOOKS_DOWN, "belt": ({BELT["UNBUCKLED"]}, BUCKLED)}),
    ("Bar DOWN, belt ON", {"person": SEATED, "bar": LOOKS_DOWN, "belt": (BUCKLED, set())}),
    ("JACKET over your lap: it hides the whole bar and belt", {"person": SEATED, "bar": HIDDEN_BAR, "belt": HIDDEN_BELT}),
    ("Jacket OFF. Hold a PHONE up in your hand", {"person": SEATED, "phone": ({IN_HAND, PHONE_SEEN, PHONE_JUST, MAYBE_PHONE}, {NO_PHONE})}),
    ("Put the phone AWAY, hands empty", {"person": SEATED, "phone": ({NO_PHONE}, set())}),
    ("COVER the camera with your hand", {
        "person": ({CANNOT_SEE}, {NOBODY}), "bar": ({CANNOT_SEE}, DOWN), "belt": ({CANNOT_SEE}, BUCKLED),
        "phone": ({CANNOT_SEE}, {NO_PHONE})}),
    ("UNCOVER the camera and sit still", {"person": SEATED}),
]  # fmt: skip
PAUSED = re.compile(r"load shedding level [23]")  # the app saves time and does not look at the hands
PAUSED_SHARE = 0.1  # the same as in scripts/speed.py
JACKET, PHONE_UP, PHONE_AWAY, COVER, UNCOVER = range(4, 9)  # the places of these steps in STEPS


def _rows(*rows: tuple[int, str, list[tuple[int, str]]]) -> list[tuple[int, str, list[tuple[int, str]]]]:
    """Adds the person line of each of its steps to every row: no row is ready while its seat says nobody sits there."""
    return [(number, do, needs + [(step, "person") for step in sorted({step for step, _ in needs})
                                  if (step, "person") not in needs]) for number, do, needs in rows]  # fmt: skip


# The rows of the bench table in docs/DEMO_SCRIPT.md, and the lines each one needs: (step, reading).
DEMO_ROWS = _rows(
    (2, "One person sits down", [(0, "person")]),
    (3, "Bar up, then halfway", [(0, "bar"), (1, "bar")]),
    (4, "Bar down", [(2, "bar"), (3, "bar")]),
    (5, "Belt off, then on", [(step, "belt") for step in range(4)]),
    (6, "Lay a jacket over the lap", [(JACKET, "bar"), (JACKET, "belt")]),
    (7, "Hold up a phone, then put it away", [(PHONE_UP, "phone"), (PHONE_AWAY, "phone")]),
    (8, "Cover the camera", [(COVER, reading) for reading in READINGS]),
    # All four lines leave "Can't see" together, so the person line shows that the readings are back.
    (9, "Uncover it", [(UNCOVER, "person")]),
)

SHOW, AGAIN, NOT_DONE, NO_MODEL_YET = "SHOW IT", "ONE MORE ROUND", "NOT REHEARSED", "NO MODEL YET"
FEW, NOTHING, DO_NOT = "TOO FEW PICTURES", "PROVES NOTHING", "DO NOT SHOW"
WORST_FIRST = [DO_NOT, NOTHING, FEW, NO_MODEL_YET, NOT_DONE, AGAIN, SHOW]
WHY = {
    AGAIN: "right once: rehearse it a second time",
    FEW: "the app sent too few new pictures, or none for a while: is the camera still working?",
    NOTHING: "the phone was not reliably seen in the step before",
}


def _text(value) -> str | None:
    return value if isinstance(value, str) and value else None


def _list(value) -> list:
    return value if isinstance(value, list) else []


# The screen (frontend/src/lib/vision.ts, normalizeOverlay) does not show a message without a picture size, a seat
# without a name and three corner points, or a box without four numbers and an id. The four helpers below read a
# message the same way, so a look here is a look at what the screen shows. The shared cases keep the two the same.


def _num(value) -> float | None:
    """A finite number as the screen reads one (true and "640" are not numbers), or None."""
    if type(value) not in (int, float):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:  # a whole number too large for the screen to read
        return None


def _point(value) -> bool:
    return isinstance(value, list) and len(value) >= 2 and _num(value[0]) is not None and _num(value[1]) is not None


def _box_on_screen(track) -> bool:
    if not isinstance(track, dict):
        return False
    box, name = track.get("bbox"), track.get("track_id")
    if not isinstance(box, list) or len(box) < 4 or any(_num(x) is None for x in box[:4]):
        return False
    return _num(name) is not None or _text(name) is not None


def _screen_order(names) -> list[str]:
    """The names in the order the screen's JavaScript reads them: whole numbers first, smallest first, then the rest
    as sent. It only matters when a class is named like a number and two scores are equal."""
    whole = {n for n in names if isinstance(n, str) and len(n) <= 10 and n.isascii() and n.isdigit()
             and str(int(n)) == n and int(n) < 2**32 - 1}  # fmt: skip
    return sorted(whole, key=int) + [n for n in names if n not in whole]


def top_word(probs, gate, kind: tuple, state=None, not_loaded=False) -> str:
    """The screen's words for one model's scores (fromProbs() in readings.ts). ``state`` is what the app itself
    decided. "Not secured" wins: when the app decided so, or when those classes reach HAZARD_MIN together. Then
    the class with the highest score, except that a model which passed its gate only says "secured" when the app
    decided so too (below the model's own limit the app says unknown, and so does the screen; a message that
    does not say what the app decided is no decision either), and that "secured" needs at least half of the score."""
    words, hazards, secure = kind
    probs = probs if isinstance(probs, dict) else {}
    ok = {k: probs[k] for k in _screen_order(probs) if type(probs[k]) in (int, float) and 0 <= probs[k] <= 1}
    state = _text(state)
    if state in hazards:
        return words[state]
    if not ok:
        if not_loaded is True:
            return NOT_LOADED
        return NO_READING if _text(gate) else NO_MODEL
    if sum(ok.get(k, 0) for k in hazards) >= HAZARD_MIN:
        return words[max(hazards, key=lambda k: ok.get(k, 0))]  # the first one wins when equal, as in the backend
    top = max(ok, key=ok.get)
    if gate == "passed" and top in secure and state not in secure:
        return NOT_SURE
    if top in secure and ok[top] < HAZARD_MIN:  # less than half sure: no reassuring words, and never "and locked"
        return words[secure[0]] if sum(ok.get(k, 0) for k in secure) >= HAZARD_MIN else NOT_SURE
    return words.get(top, NOT_SURE)


def hold_blocked(seat: dict, memory: dict[str, tuple[str, float]], now_ms: float) -> str | None:
    """Why this seat shows "Can't see" at this moment, or None. As holdBlocked() of the screen: it shows at once
    and stays until the view has been clear for CLEAR_MS, so a view that flickers does not count as clear.
    One difference is left: the screen also renews the hold from its 200 ms timer while the newest picture is a
    covered one. Below about 7 pictures a second it can therefore say "Can't see" up to 0.4 s longer than this does,
    which is at most one counted picture after an uncover."""
    readings = seat.get("readings")
    why = _text(readings.get("blocked")) if isinstance(readings, dict) else None
    if why:
        memory[seat["seat_id"]] = (why, now_ms + CLEAR_MS)
        return why
    held = memory.get(seat["seat_id"])
    if not isinstance(readings, dict) or held is None or now_ms >= held[1]:
        return None
    return held[0]


def answers(seat: dict, overlay: dict, blocked: str | None, on_screen: set[str]) -> dict[str, str]:
    """What the bench screen says about one seat for one picture. ``on_screen``: the names of all seats it shows."""
    r = seat.get("readings")
    r = r if isinstance(r, dict) else {}
    if blocked or _text(r.get("blocked")):
        return dict.fromkeys(READINGS, CANNOT_SEE)
    out = {
        "bar": top_word(r.get("restraint_probs"), r.get("restraint_gate"), BAR_KIND, r.get("restraint_state"),
                        r.get("restraint_not_loaded")),
        "belt": top_word(r.get("belt_probs"), r.get("belt_gate"), BELT_KIND, r.get("belt_state"),
                         r.get("belt_not_loaded")),
    }
    model = overlay.get("model")
    if str(model.get("detector") if isinstance(model, dict) else "").endswith("(unavailable)"):
        return {**out, "person": CANNOT_CHECK_PEOPLE, "phone": CANNOT_CHECK}
    occupant = seat.get("occupant")
    taken = bool(_text(occupant)) or type(occupant) in (int, float)
    out["person"] = UNSURE_PERSON if _text(r.get("unsure")) else PERSON if taken else NOBODY
    in_hand = seen = near = just = False
    for t in filter(_box_on_screen, _list(overlay.get("tracks"))):
        flags = _list(t.get("flags"))
        # "new" boxes are one-frame guesses; "lost" ones are no longer in the picture
        if "lost" in flags or "new" in flags:
            if "new" not in flags and t.get("kind") == "object" and t.get("article_class") == "PHONE":
                place = _text(t.get("seat_id"))
                just = just or place == seat["seat_id"] or place not in on_screen
            continue
        held = t.get("kind") != "object" and "phone_in_hand" in flags
        phone = t.get("kind") == "object" and t.get("article_class") == "PHONE"
        where = _text(t.get("seat_id"))
        if where == seat["seat_id"]:
            in_hand, seen = in_hand or held, seen or phone
        elif (held or phone) and where not in on_screen:
            near = True  # in no seat area that the screen shows: no seat may say "No phone detected"
    if in_hand or seen:
        out["phone"] = IN_HAND if in_hand else PHONE_SEEN
    elif near:
        out["phone"] = PHONE_NEAR
    elif HAZARD_MIN <= (_num(r.get("phone_score")) or 0) <= 1:
        out["phone"] = MAYBE_PHONE
    elif just:
        out["phone"] = PHONE_JUST
    else:
        notes = [n for n in _list(overlay.get("notes")) if isinstance(n, str)]
        too_slow = bool(_text(model.get("pose")) if isinstance(model, dict) else None) and any(map(PAUSED.match, notes))
        out["phone"] = CANNOT_CHECK if "phone check failed" in notes or too_slow else NO_PHONE
    return out


def look(overlay, memory: dict, now_ms: float) -> dict[str, dict[str, str]] | None:
    """{seat: {reading: answer}}: what the screen shows for this picture at this moment. None for a message that the
    screen does not show at all (no picture size): it is no look, and nothing in it is remembered."""
    if not isinstance(overlay, dict) or not all((_num(overlay.get(side)) or 0) > 0 for side in ("width", "height")):
        return None
    seats = [s for s in _list(overlay.get("seats")) if isinstance(s, dict) and _text(s.get("seat_id"))
             and sum(map(_point, _list(s.get("polygon")))) >= 3]  # fmt: skip
    on_screen = {s["seat_id"] for s in seats}
    return {s["seat_id"]: answers(s, overlay, hold_blocked(s, memory, now_ms), on_screen) for s in seats}


def _no_constant(name: str):
    """NaN and Infinity are not JSON. The screen's JSON.parse drops a message that holds one, so it is no look here."""
    raise ValueError(name)


def watch(url: str, wait_s: float, seconds: float, started=None, at_most: int = 0, notes=None, seen=None,
          silent=None) -> dict[str, dict[str, Counter]]:  # fmt: skip
    """{seat: {reading: how often each answer was given}} over the new pictures of the last ``seconds``.
    ``started`` is called when the getting-ready time is over. ``at_most`` stops after that many pictures.
    ``notes``, a set or a Counter, collects what the app notes about those pictures. ``seen`` is the dictionary to count
    in, for a caller that needs what was seen even when this breaks off. ``silent`` is called when no new picture came for
    STALE_S, also at the start or at the end."""
    from websockets.sync.client import connect

    seen = {} if seen is None else seen
    memory: dict[str, tuple[str, float]] = {}
    last = object()  # no picture yet: also a first message without a frame number is a new picture
    counted = 0
    start = time.monotonic()
    newest, longest = start + wait_s, 0.0
    # A new connection per step, so nothing old is waiting in it. No queue limit: with one, leaving while pictures
    # are still waiting blocks for close_timeout. No proxy: the app is on this computer, and a proxy setting in the
    # terminal would send the connection somewhere else.
    with connect(url, max_size=None, max_queue=None, close_timeout=2, proxy=None) as feed:
        while (left := start + wait_s + seconds - time.monotonic()) > 0:
            try:
                message = json.loads(feed.recv(timeout=left), parse_constant=_no_constant)
            except TimeoutError:
                break
            except ValueError:  # not JSON: not a message of the app
                continue
            overlay = message.get("data") if isinstance(message, dict) and message.get("type") == "vision" else None
            now = time.monotonic()
            # Every message the screen shows counts for "Can't see": also a repeated picture, and while getting ready.
            said = look(overlay, memory, now * 1000)
            if said is None or overlay.get("frame_id") == last:
                continue
            last = overlay.get("frame_id")
            if now < start + wait_s:
                continue
            if started:
                started()
                started = None
            newest, longest = now, max(longest, now - newest)
            if notes is not None:
                notes.update(n for n in _list(overlay.get("notes")) if isinstance(n, str))
            for seat, words in said.items():
                for reading, answer in words.items():
                    seen.setdefault(seat, {}).setdefault(reading, Counter())[answer] += 1
            counted += 1
            if counted == at_most:
                return seen
    if silent and max(longest, start + wait_s + seconds - newest) > STALE_S:
        silent()
    return seen


def looked_fine(number: int, seen: dict, seats: list[str]) -> bool:
    """Whether one of these answers in this step is a dangerous one."""
    wanted = STEPS[number][1].items()
    return any(seen.get(seat, {}).get(reading, {}).get(word) for seat in seats for reading, (_, bad) in wanted for word in bad)


def judge(looks: list[tuple[int, dict]], seats: list[str], silent=()) -> list[dict]:
    """One line per step, reading and seat, over all rounds. The worst round counts. ``silent``: the places in ``looks``
    of the rounds in which the pictures stopped for a while. What the screen showed before that proves nothing."""
    rows = []
    for number, (words, wanted) in enumerate(STEPS):
        for reading, (right, dangerous) in wanted.items():
            for seat in seats:
                rounds = [seen.get(seat, {}).get(reading, Counter()) for n, seen in looks if n == number]
                stopped = any(looks[i][0] == number for i in silent)
                if not rounds:
                    continue
                total = sum(rounds, Counter())
                n = sum(total.values())
                shares = [sum(c[w] for w in right) / max(1, sum(c.values())) for c in rounds]
                percent = min(100 * sum(c[w] for w in right) // max(1, sum(c.values())) for c in rounds)  # rounded down
                wrong = Counter({w: k for w, k in total.items() if w not in right})
                danger = sum(total[w] for w in dangerous)
                if n and total[NO_MODEL] == n:
                    verdict = NO_MODEL_YET
                elif danger:  # before "too few pictures": one look that looked fine while it was not is enough
                    verdict = DO_NOT
                elif stopped or min(sum(c.values()) for c in rounds) < MIN_LOOKS:
                    verdict = FEW
                elif min(shares) < SHOW_SHARE:
                    verdict = DO_NOT
                else:
                    verdict = SHOW if len(rounds) >= MIN_ROUNDS else AGAIN
                # "No phone" means nothing for a seat where the phone was never seen.
                if (number, reading) == (PHONE_AWAY, "phone") and verdict in (SHOW, AGAIN):
                    up = [r["verdict"] for r in rows if (r["step_number"], r["reading"], r["seat"]) == (PHONE_UP, "phone", seat)]
                    proven = up[0] if up and up[0] in (SHOW, AGAIN) else NOTHING
                    verdict = min(verdict, proven, key=WORST_FIRST.index)
                rows.append({
                    "step_number": number, "step": words, "reading": reading, "seat": seat, "rounds": len(rounds),
                    "looks": n, "worst_round_right": round(min(shares), 3), "worst_round_percent": percent,
                    "answers": dict(total),
                    "most_common_mistake": wrong.most_common(1)[0][0] if wrong else None,
                    "dangerous_looks": danger, "verdict": verdict,
                })  # fmt: skip
    return rows


def demo_rows(rows: list[dict], seats: list[str]) -> list[dict]:
    """One verdict per row of the demo script: the worst of the lines it needs, in every seat."""
    by = {(r["step_number"], r["reading"], r["seat"]): r for r in rows}
    out = []
    for number, words, needs in DEMO_ROWS:
        lines = [by.get((step, reading, seat)) for step, reading in needs for seat in seats]
        verdict = min((line["verdict"] if line else NOT_DONE for line in lines), key=WORST_FIRST.index)
        first = next((line for line in lines if line and line["verdict"] == verdict), None)
        because = f"{first['seat']} {first['reading']}, when you did: {first['step']}" if first else "a step was skipped"
        out.append({"row": number, "do": words, "verdict": verdict, "because": None if verdict == SHOW else because})
    return out


def hands_paused(notes: Counter, pictures: int) -> float:
    """In which share of the pictures the app did not look closely at the hands, because this computer was too slow."""
    return sum(n for note, n in notes.items() if PAUSED.match(note)) / max(1, pictures)


def report(rows: list[dict], table: list[dict], models: dict[str, str] | None, not_judged=(), models_changed=False,
           paused: float = 0) -> str:  # fmt: skip
    out, step = [], None
    for r in rows:
        if r["step"] != step:
            step = r["step"]
            out.append(f"\n{step}")
        why = WHY.get(r["verdict"], "")
        if r["verdict"] == DO_NOT:
            why = f"mostly wrong as: {r['most_common_mistake']}" + ("; dangerous, see below" if r["dangerous_looks"] else "")
        out.append(f"  {r['reading']:<7}{r['seat']:<10}{r['worst_round_percent']:>4}% right  {r['verdict']}{'  ' + why if why else ''}")
    danger = [r for r in rows if r["dangerous_looks"]]
    if danger:
        out.append("\nDANGEROUS MISTAKES: it looked fine while it was not. Tell Cam and Ryan:")
        for r in danger:
            said = ", ".join(sorted(w for w in STEPS[r["step_number"]][1][r["reading"]][1] if r["answers"].get(w)))
            out.append(f'  {r["seat"]} {r["reading"]} said "{said}" in {r["dangerous_looks"]} of {r["looks"]} looks. You did: {r["step"]}')
    mistakes = {r["most_common_mistake"] for r in rows if r["verdict"] == DO_NOT}
    if PHONE_NEAR in mistakes:
        out.append(f'\n"{PHONE_NEAR}": the app saw the phone, but outside both seat areas. Hold it in front of you. '
                   "If it stays, draw the seat boxes larger (Step 2 in docs/team/JOSEPH.md).")  # fmt: skip
    if NOT_LOADED in mistakes:
        out.append(f'\n"{NOT_LOADED}": a model file is in the models folder but could not be used. '
                   "The Terminal that runs scripts/run_bench.sh says why.")  # fmt: skip
    missed = any(r["verdict"] == DO_NOT for r in rows if (r["step_number"], r["reading"]) == (PHONE_UP, "phone"))
    if missed and paused > PAUSED_SHARE:
        out.append(f"\nThis computer was too slow in {100 * paused:.0f}% of the pictures of the phone step: the app then does not look "
                   "closely at\nthe hands, and misses more phones. So it may be the computer, not the model. Plug it in, close other "
                   "programs,\nand check it with scripts/speed.py. Then rehearse again.")  # fmt: skip
    out.append("\nWhat to show (the rows of the bench table in docs/DEMO_SCRIPT.md):")
    for t in table:
        out.append(f"  {t['row']}  {t['do']:<35}{t['verdict']}{'  (' + t['because'] + ')' if t['because'] else ''}")
    ready = sum(t["verdict"] == SHOW for t in table)
    out.append(f"\n{ready} of {len(table)} rows are ready to show.")
    if not_judged:
        judged = ", ".join(sorted({r["seat"] for r in rows}))
        out.append(f"That is for {judged} only. NOT judged: {', '.join(not_judged)}.")
    if models is None:
        found = "could not be read"
    else:
        found = ", ".join(f"{name} {sha}" for name, sha in models.items()) or "none"
    out.append(f"Model files in this computer's models folder now: {found}.")
    if models_changed:
        out.append("WARNING: the model files changed after the app started, and it still runs the ones it read then.\n"
                   "Restart scripts/run_bench.sh and rehearse again.")  # fmt: skip
    else:
        out.append("The app reads them when it starts: after you replace one, restart scripts/run_bench.sh, then rehearse again.")
    out.append("This is a rehearsal with these chairs, people and light, not an accuracy score.")
    return "\n".join(out)


def speak(words: str) -> None:
    """Rings the terminal bell and, on a Mac, says the step aloud: in --auto you sit away from the screen."""
    print("\a", end="", flush=True)
    say = shutil.which("say")
    if say:
        try:
            subprocess.run([say, words], timeout=20, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired):
            pass


def ask(question: str) -> str:
    try:
        return input(question)
    except (EOFError, OSError):  # in a window that is closed, a question ends a moment before the signal comes
        time.sleep(0.2)  # the signal breaks this off. Later it would break off the saving
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rehearse the bench demo and see which rows are ready to show.")
    ap.add_argument("--port", type=int, default=os.environ.get("PORT") or "8000", help="the port the demo runs on")
    ap.add_argument("--rounds", type=int, default=MIN_ROUNDS, choices=range(1, 6), metavar="1-5")
    ap.add_argument("--seconds", type=float, default=6, help="how long to watch each step")
    ap.add_argument("--wait", type=float, default=5, help="seconds to get into position")
    ap.add_argument("--seat", help="judge only this seat, like C1-R1-S1")
    ap.add_argument("--auto", action="store_true", help="do not wait for Enter: say each step, then watch (for when you are alone)")
    a = ap.parse_args(argv)
    if not (2 <= a.seconds <= 120 and CLEAR_MS / 1000 <= a.wait <= 60):
        # shorter than CLEAR_MS, a "Can't see" from before the step could still be on the screen, unseen by this script
        ap.error("--seconds must be 2 to 120 and --wait 1 to 60")
    if not 1 <= a.port <= 65535:
        ap.error("--port must be 1 to 65535")
    try:
        from websockets.exceptions import WebSocketException
        from websockets.sync.client import connect  # noqa: F401
    except ImportError:
        print("The app's packages are missing here. Run scripts/setup.sh (Windows: scripts\\setup.ps1) and use .venv's Python.",
              file=sys.stderr)  # fmt: skip
        return 1

    url = f"ws://127.0.0.1:{a.port}/ws/stream"
    looks: list[tuple[int, dict]] = []
    everyone: list[str] = []
    models_at_start = setup = None
    lost = came_back = False
    silent: list[int] = []
    notes: set[str] = set()
    phone_notes: Counter = Counter()
    try:
        seats = sorted(watch(url, 0, 3, at_most=1, notes=notes))  # the first live picture names the seats
        if not seats:
            print("The app runs, but there are no live camera readings. Start it with scripts/run_bench.sh.", file=sys.stderr)
            return 1
        if RECORDED in notes:
            print("The demo is playing a recorded clip, so there is nobody to rehearse with. Stop it, then start "
                  "scripts/run_bench.sh without --clip or --sample.", file=sys.stderr)  # fmt: skip
            return 1
        everyone = seats
        if a.seat:
            if a.seat not in seats:
                print(f"There is no seat {a.seat}. Seats: {', '.join(seats)}.", file=sys.stderr)
                return 1
            seats = [a.seat]
        setup = bench.started_with(a.port)
        models_at_start = setup["models"] if setup else bench.model_fingerprints()
        print(f"Seats: {', '.join(seats)}. In each step you get {a.wait:g} seconds to get into position, then hold still "
              f"for {a.seconds:g}.{' Stop with Ctrl+C.' if a.auto else ''}")  # fmt: skip
        for turn in range(1, a.rounds + 1):
            for number, (words, _) in enumerate(STEPS):
                print(f"\nRound {turn} of {a.rounds}, step {number + 1} of {len(STEPS)}: {words}", flush=True)
                if a.auto:
                    speak(words)
                else:
                    answer = ask("Enter = go, s = skip, q = stop: ").strip().lower()
                    if answer == "q":
                        raise EOFError
                    if answer == "s":
                        continue
                print("  Get into position ...", flush=True)
                seen, said = {}, Counter()
                try:
                    watch(url, a.wait, a.seconds, lambda: print("  Hold still ...\a", flush=True), notes=said, seen=seen,
                          silent=lambda: silent.append(len(looks)))  # fmt: skip
                except BaseException:  # broken off: the step does not count, but a dangerous answer is never lost
                    if looked_fine(number, seen, seats):
                        looks.append((number, seen))
                    raise
                if said[RECORDED]:
                    print("  This step does not count: the demo plays a recorded clip now. Restart scripts/run_bench.sh and "
                          "rehearse again.", file=sys.stderr)  # fmt: skip
                    silent[:] = [place for place in silent if place < len(looks)]
                    raise EOFError
                looks.append((number, seen))
                came_back = came_back or bool(said[CAME_BACK])
                if number == PHONE_UP:
                    phone_notes += said
                print("  Done.\a", flush=True)
    except EOFError:
        print("Stopped.")
    except KeyboardInterrupt:
        bench.quiet_when_closed()
        print("\nStopped.")
    except (OSError, WebSocketException) as e:
        lost = True
        print(f"Lost the app on port {a.port} ({e}). Is scripts/run_bench.sh running? On another port? Add --port and "
              "its number.", file=sys.stderr)  # fmt: skip
        if not looks:
            return 1
    if not looks:
        print("Nothing was rehearsed.")
        return 0
    rows = judge(looks, seats, silent)
    if not lost:
        for wait in (0, 1, 2):  # one slow answer must not cost the whole rehearsal
            time.sleep(wait)
            if (now := bench.started_with(a.port)) is not None or setup is None:
                break
        if setup != now:
            why = "the app does not answer any more" if now is None else "the demo was restarted in another way during this rehearsal"
            print(f"WARNING: {why}, so it is not clear what was rehearsed. Rehearse again.", file=sys.stderr)
            setup = None
    if came_back:
        print("WARNING: the webcam was gone and came back. Look at the picture: is it still the right camera? If not, restart "
              "scripts/run_bench.sh and rehearse again.", file=sys.stderr)  # fmt: skip
    table = demo_rows(rows, seats)
    models = bench.model_fingerprints()
    changed = models is not None and models_at_start is not None and models != models_at_start
    not_judged = [s for s in everyone if s not in seats]
    pictures = sum(sum(seen.get(seats[0], {}).get("person", {}).values()) for n, seen in looks if n == PHONE_UP)
    paused = hands_paused(phone_notes, pictures)
    print(report(rows, table, models, not_judged, changed, paused), flush=True)  # first: nothing below may lose it
    result = {"show_share": SHOW_SHARE, "min_rounds": MIN_ROUNDS, "seats_judged": seats, "seats_not_judged": not_judged,
              "models": models, "models_at_start": models_at_start, "setup": setup, "demo_rows": table, "rows": rows,
              "hands_paused": round(paused, 3), "lost_app": lost}  # fmt: skip
    path = bench.BENCH_DIR / f"rehearsal_{time.strftime('%Y%m%d_%H%M%S')}.json"
    try:
        bench.BENCH_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    except OSError as e:
        print(f"Could not save the result to {path} ({e}). The report above is complete.", file=sys.stderr)
        return 0
    print(f"Saved: {path}\nBefore the audience comes, scripts/demo_day.py says whether anything has changed since.")
    return 0


def start() -> int:
    bench.closing_is_ctrl_c()  # or closing the window would lose a dangerous answer, and the rehearsal before would still count
    bench.stay_awake(screen=True)
    try:
        return main()
    except KeyboardInterrupt:
        bench.quiet_when_closed()
        print("\nStopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(start())
