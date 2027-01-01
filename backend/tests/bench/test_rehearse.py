"""The rehearsal helper: does it say what the bench screen says, and judge the live readings honestly?"""

import hashlib
import itertools
import json
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
import rehearse as R  # noqa: E402

A, B = "C1-R1-S1", "C1-R1-S2"
SCREEN = REPO / "frontend" / "src" / "components" / "bench"
CASES = json.loads((SCREEN / "readings.cases.json").read_text(encoding="utf-8"))["cases"]
WORDS = {*R.BAR.values(), *R.BELT.values(), R.PERSON, R.NOBODY, R.UNSURE_PERSON, R.IN_HAND, R.PHONE_SEEN, R.MAYBE_PHONE, R.NO_PHONE,
         R.PHONE_NEAR, R.PHONE_JUST, R.CANNOT_SEE, R.CANNOT_CHECK, R.CANNOT_CHECK_PEOPLE, R.NO_MODEL, R.NOT_LOADED, R.NOT_SURE,
         R.NO_READING}  # fmt: skip
SIT, HALFWAY, JACKET, PHONE_UP, PHONE_AWAY = 0, 1, R.JACKET, R.PHONE_UP, R.PHONE_AWAY
SIZE = {"width": 100, "height": 100}  # the screen ignores a message without a picture size
CORNERS = [[0, 0], [50, 0], [50, 100], [0, 100]]  # and a seat without three corner points


def overlay(frame=1, bar="OPEN", belt="UNBUCKLED", **readings):
    r = {"restraint_probs": {bar: 0.9, "UNKNOWN": 0.1}, "restraint_gate": "not passed",
         "belt_probs": {belt: 0.8, "NOT_VISIBLE": 0.2}, "belt_gate": "not passed", **readings}  # fmt: skip
    seats = [{"seat_id": s, "polygon": CORNERS, "occupant": "P-1", "readings": r} for s in (A, B)]
    return {"frame_id": frame, **SIZE, "model": {"detector": "yolox"}, "tracks": [], "notes": [], "seats": seats}


def looks(seat=A, **answers):
    return {seat: {k: Counter(v) for k, v in answers.items()}}


def line(rows, step, reading, seat=A):
    return next(r for r in rows if (r["step_number"], r["reading"], r["seat"]) == (step, reading, seat))


# ---------------------------------------------------------------- never more reassuring than the backend


def _score_rows(classes: int, hazards: tuple[int, ...]):
    """Score rows of all kinds, and many that sit right on the 0.5 edge of the "not secured" classes."""
    import numpy as np

    rng = np.random.default_rng(7)
    rows = [rng.dirichlet([a] * classes) for a in (0.2, 1.0, 5.0) for _ in range(400)]
    rest = [i for i in range(classes) if i not in hazards]
    for n in range(1200):
        # as a model gives them: float32, and the "not secured" classes together within a hair of 0.5
        risk = np.float32(0.5) + np.float32([-3e-4, -6e-8, -3e-8, 0, 3e-8, 6e-8, 3e-4][n % 7])
        row = np.zeros(classes, np.float32)
        parts = rng.dirichlet([1.0] * len(hazards)).astype(np.float32) * risk
        parts[0] = risk - parts[1:].sum(dtype=np.float32)
        row[list(hazards)] = parts
        row[rest] = rng.dirichlet([1.0] * len(rest)).astype(np.float32) * (np.float32(1) - risk)
        rows.append(row.astype(np.float64))
    return rows


def test_rounding_scores_to_four_places_never_takes_half_below_half():
    """The screen adds up rounded scores. Every pair of four-place scores that makes 0.5 on paper also makes 0.5
    for the computer, so the screen needs no slack to be as strict as the backend."""
    assert all(i / 10000 + (5000 - i) / 10000 == 0.5 for i in range(5001))
    assert all(i / 10000 + (4999 - i) / 10000 < 0.5 for i in range(5000))


@pytest.mark.parametrize("gated", [False, True])
def test_the_screen_never_reads_more_secure_than_the_backend(gated):
    """The backend decides with full scores; the screen gets them rounded to four places. For every row: when the
    backend says "not secured", so does the screen, with or without being told what the backend decided. And a
    model that passed its gate only reads "secured" on the screen when the backend said so: never without being
    told, and never when the backend said something else."""
    from app.domain.models import BeltState, RestraintState
    from app.vision import belt, restraint
    from app.vision.overlay import seat_readings

    gate = restraint.GateDecision(passed=gated, threshold=0.9 if gated else None, reason="test")
    word = "passed" if gated else "not passed"
    bar_classes = restraint.RESTRAINT_CLASSES
    assert [c.value for c in bar_classes[:2]] == list(R.BAR_KIND[1]) and R.BELT_KIND[1] == (BeltState.UNBUCKLED.value,)
    bar_hazard = {R.BAR[n] for n in R.BAR_KIND[1]}
    edge = 0
    for row in _score_rows(len(bar_classes), (0, 1)):
        state, _conf = restraint.decide(row, bar_classes, gate)
        sent = {c.value: round(float(row[i]), 4) for i, c in enumerate(bar_classes)}  # as OnnxRestraintClassifier
        told = seat_readings({"restraint_probs": sent, "restraint_gate": word}, None, state.value, None)
        for shown in (R.top_word(told.restraint_probs, word, R.BAR_KIND, told.restraint_state),
                      R.top_word(told.restraint_probs, word, R.BAR_KIND)):  # the second: an older backend, no state
            if state in (RestraintState.OPEN, RestraintState.PARTIAL):
                assert shown in bar_hazard, (row, state, shown)
        if state in (RestraintState.OPEN, RestraintState.PARTIAL):
            assert R.top_word(told.restraint_probs, word, R.BAR_KIND, told.restraint_state) == R.BAR[state.value]
        elif gated and R.top_word(told.restraint_probs, word, R.BAR_KIND, told.restraint_state) in R.DOWN:
            assert state in (RestraintState.CLOSED, RestraintState.LOCKED), (row, state)
        if gated:
            assert R.top_word(told.restraint_probs, word, R.BAR_KIND) not in R.DOWN, (row, state)
        edge += abs(float(row[0] + row[1]) - 0.5) < 1e-6
    assert edge >= 800  # those rows really sit on the edge
    belt_classes = belt.BELT_CLASSES
    for row in _score_rows(len(belt_classes), (belt_classes.index(BeltState.UNBUCKLED),)):
        state, _conf = belt.decide(row, gate)
        sent = {c.value: round(float(row[i]), 4) for i, c in enumerate(belt_classes)}
        told = seat_readings({"belt_probs": sent, "belt_gate": word}, None, None, state.value)
        with_state = R.top_word(told.belt_probs, word, R.BELT_KIND, told.belt_state)
        if state == BeltState.UNBUCKLED:
            assert with_state == R.top_word(told.belt_probs, word, R.BELT_KIND) == R.BELT["UNBUCKLED"], (row, state)
        elif gated and with_state in R.BUCKLED:
            assert state == BeltState.BUCKLED, (row, state)
        if gated:
            assert R.top_word(told.belt_probs, word, R.BELT_KIND) not in R.BUCKLED, (row, state)


# ---------------------------------------------------------------- the same words as the screen


@pytest.mark.parametrize("case", CASES, ids=[c["name"][:70] for c in CASES])
def test_it_says_what_the_screen_says(case):
    """The screen's own test (readings.cases.test.ts) reads the same file, with the same expected words."""
    memory = {}
    for frame in case["frames"]:
        assert R.look(frame["overlay"], memory, frame["at"]) == frame["says"], f"at {frame['at']} ms"


def test_the_screen_and_the_app_spell_what_they_share_the_same_way():
    """The app and the screen each spell these out. A typo on one side would silently switch the line off."""
    from app.domain.models import SeatReadings
    from app.vision.overlay import WEBCAM_BACK_NOTE

    code = (SCREEN / "readings.ts").read_text(encoding="utf-8")
    assert f'export const WEBCAM_BACK = "{WEBCAM_BACK_NOTE}";' in code
    parser = (SCREEN.parent.parent / "lib" / "vision.ts").read_text(encoding="utf-8")
    twin = (REPO / "scripts" / "rehearse.py").read_text(encoding="utf-8")
    only_a_note = {"phone_gate", "phone_not_loaded", "phone_hands_unseen"}  # small print beside "No phone detected": no word changes
    for field in SeatReadings.model_fields:  # every field the app sends is read by the screen and by its twin
        assert f"v.{field}" in parser, field
        assert (f'r.get("{field}")' in twin) == (field not in only_a_note), field


def test_every_word_is_in_a_shared_case_and_in_the_screen_code():
    said = [f["says"] for c in CASES for f in c["frames"] if f["says"] is not None]  # None: the screen ignores it
    in_cases = {word for seats in said for seat in seats.values() for word in seat.values()}
    assert in_cases == WORDS  # no word is left untested, and the cases know no word that the helper does not
    code = (SCREEN / "readings.ts").read_text(encoding="utf-8")
    assert [w for w in sorted(WORDS) if f'"{w}"' not in code] == []
    for name, word in {**R.BAR, **R.BELT}.items():
        assert f'{name}: ["{word}"' in code
    assert f"CLEAR_MS = {R.CLEAR_MS};" in code


def test_malformed_messages_do_not_crash_it():
    memory = {}
    covered = overlay(blocked="camera looks covered")
    for unseen in (None, "x", [], {}, {"width": 100}, {**covered, "height": 0}, {**covered, "width": "100"},
                   {**covered, "width": True}, {**covered, "height": float("inf")}, {**covered, "width": 10**400}):  # fmt: skip
        assert R.look(unseen, memory, 0) is None  # as the screen: without a picture size it is no picture at all
    assert memory == {}  # and nothing in it is remembered
    for bad in (SIZE, {**SIZE, "seats": "x", "tracks": 5, "notes": "phone check failed"},
                {**SIZE, "seats": [None, {"no": "id"}, {"seat_id": A}, {"seat_id": A, "polygon": [[0, 0], [1, 1], "x"]}]}):  # fmt: skip
        assert R.look(bad, {}, 0) == {}
    odd = {**SIZE, "seats": [{"seat_id": A, "polygon": CORNERS, "occupant": 3, "readings": "x"}], "model": None,
           "tracks": [None, {"flags": "lost", "seat_id": A}, {"flags": ["phone_in_hand"], "seat_id": A}]}  # fmt: skip
    assert R.look(odd, {}, 0) == {A: {"person": R.PERSON, "bar": R.NO_MODEL, "belt": R.NO_MODEL, "phone": R.NO_PHONE}}
    wild = {"1" * 5000: 0.5, "²": 0.5, "CLOSED": 0.5, 7: 0.5}  # names no number parser may choke on
    assert R.top_word(wild, "not passed", R.BAR_KIND) == R.NOT_SURE
    assert R.top_word({**wild, "OPEN": 0.5}, "not passed", R.BAR_KIND) == R.BAR["OPEN"]  # "not secured" still wins


# ---------------------------------------------------------------- judging


def test_ready_only_after_two_good_rounds_and_the_worst_round_decides():
    good, bad = {"Bar up": 20}, {"Bar up": 10, "Not sure": 10}
    assert line(R.judge([(SIT, looks(bar=good))], [A]), SIT, "bar")["verdict"] == R.AGAIN
    assert line(R.judge([(SIT, looks(bar=good))] * 2, [A]), SIT, "bar")["verdict"] == R.SHOW
    row = line(R.judge([(SIT, looks(bar=good)), (SIT, looks(bar=bad)), (SIT, looks(bar=good))], [A]), SIT, "bar")
    assert (row["verdict"], row["worst_round_right"], row["most_common_mistake"], row["rounds"]) == (R.DO_NOT, 0.5, "Not sure", 3)
    edge = {"Bar up": 9, "Not sure": 1}  # exactly 90% is enough, a little less is not
    assert line(R.judge([(SIT, looks(bar=edge))] * 2, [A]), SIT, "bar")["verdict"] == R.SHOW
    assert line(R.judge([(SIT, looks(bar={"Bar up": 89, "Not sure": 11}))] * 2, [A]), SIT, "bar")["verdict"] == R.DO_NOT
    rows = R.judge([(SIT, looks(bar={"Bar up": 8996, "Not sure": 1004}))] * 2, [A])  # 89.96% is not shown as 90%
    assert (line(rows, SIT, "bar")["verdict"], line(rows, SIT, "bar")["worst_round_percent"]) == (R.DO_NOT, 89)
    assert "  89% right  DO NOT SHOW  mostly wrong as: Not sure\n" in R.report(rows, R.demo_rows(rows, [A]), {})


def test_few_pictures_or_no_model_is_never_ready_to_show():
    assert line(R.judge([(SIT, looks(bar={"Bar up": R.MIN_LOOKS - 1}))] * 2, [A]), SIT, "bar")["verdict"] == R.FEW
    assert line(R.judge([(SIT, {})] * 2, [A]), SIT, "bar")["verdict"] == R.FEW
    # one good round must not hide a round without pictures
    assert line(R.judge([(SIT, looks(bar={"Bar up": 50})), (SIT, {})], [A]), SIT, "bar")["verdict"] == R.FEW
    assert line(R.judge([(SIT, looks(bar={R.NO_MODEL: 20}))] * 2, [A]), SIT, "bar")["verdict"] == R.NO_MODEL_YET


# Every answer that looks fine while it is not, written out here and not read from the tool: a line that is taken
# out of the tool by mistake must fail a test. Steps: 0 sit, 1 halfway, 2 and 3 bar down, 4 jacket over the lap,
# 5 phone up, 6 phone away, 7 cover, 8 uncover.
DOWN, LOCKED, BELT_ON = "Bar looks down", "Bar looks down and locked", "Belt looks buckled"
DANGEROUS = {
    (0, "person"): {R.NOBODY}, (0, "bar"): {DOWN, LOCKED}, (0, "belt"): {BELT_ON},
    (1, "person"): {R.NOBODY}, (1, "bar"): {DOWN, LOCKED},
    (2, "person"): {R.NOBODY}, (2, "bar"): {LOCKED}, (2, "belt"): {BELT_ON},
    (3, "person"): {R.NOBODY}, (3, "bar"): {LOCKED},
    (4, "person"): {R.NOBODY}, (4, "bar"): {DOWN, LOCKED}, (4, "belt"): {BELT_ON},
    (5, "person"): {R.NOBODY}, (5, "phone"): {R.NO_PHONE},
    (6, "person"): {R.NOBODY},
    (7, "person"): {R.NOBODY}, (7, "bar"): {DOWN, LOCKED}, (7, "belt"): {BELT_ON}, (7, "phone"): {R.NO_PHONE},
    (8, "person"): {R.NOBODY},
}  # fmt: skip


def test_the_dangerous_answers_are_exactly_these():
    in_tool = {(n, reading): bad for n, (_, wanted) in enumerate(R.STEPS) for reading, (_, bad) in wanted.items() if bad}
    assert in_tool == DANGEROUS


@pytest.mark.parametrize(
    "step, reading, answer",
    [(step, reading, answer) for (step, reading), bad in DANGEROUS.items() for answer in sorted(bad)],
)
def test_looking_fine_while_it_is_not_is_always_reported_and_never_shown(step, reading, answer):
    right = next(iter(R.STEPS[step][1][reading][0]))
    rows = R.judge([(step, looks(**{reading: {right: 99, answer: 1}}))] * 2, [A])
    row = line(rows, step, reading)
    assert (row["dangerous_looks"], row["verdict"]) == (2, R.DO_NOT)  # 99% right is not good enough here
    text = R.report(rows, R.demo_rows(rows, [A]), None)
    assert "DANGEROUS MISTAKES" in text and "not an accuracy score" in text
    assert f'{A} {reading} said "{answer}" in 2 of 200 looks. You did: {R.STEPS[step][0]}' in text
    assert f"  99% right  DO NOT SHOW  mostly wrong as: {answer}; dangerous, see below" in text
    assert "models folder now: could not be read." in text  # not "none": that would be a claim


def test_a_dangerous_answer_is_worse_than_too_few_pictures():
    """Belt off. Round 1 says "buckled" 50 times, round 2 has only 9 pictures: that is not a camera problem."""
    rows = R.judge([(SIT, looks(belt={BELT_ON: 50})), (SIT, looks(belt={"Belt off": R.MIN_LOOKS - 1}))], [A])
    row = line(rows, SIT, "belt")
    assert (row["verdict"], row["dangerous_looks"]) == (R.DO_NOT, 50)
    text = R.report(rows, R.demo_rows(rows, [A]), {})
    assert re.search(r"belt +C1-R1-S1 +0% right  DO NOT SHOW  mostly wrong as: Belt looks buckled; dangerous, see below", text)


def test_on_chairs_without_a_lock_down_and_locked_is_not_a_right_answer():
    spoiled = perfect([A])
    spoiled[4] = (2, {A: {**spoiled[4][1][A], "bar": Counter({DOWN: 29, LOCKED: 1})}})  # once in 30 looks, in one round
    table = {t["row"]: t["verdict"] for t in R.demo_rows(R.judge(spoiled, [A]), [A])}
    assert table[4] == R.DO_NOT and [table[n] for n in (2, 3, 5, 6, 7, 8, 9)] == [R.SHOW] * 7


@pytest.mark.parametrize("step, rows_spoiled", [(1, {3, 5}), (2, {4, 5}), (3, {4, 5}), (JACKET, {6}), (PHONE_UP, {7}), (PHONE_AWAY, {7})])
def test_a_rider_who_is_not_found_spoils_every_row_of_that_step(step, rows_spoiled):
    """The seat says "No person detected" while somebody sits there: the bar and belt words are still on the screen,
    but the app would treat the seat as empty."""
    spoiled = perfect([A])
    spoiled[2 * step] = (step, {A: {**spoiled[2 * step][1][A], "person": Counter({R.PERSON: 29, R.NOBODY: 1})}})
    rows = R.judge(spoiled, [A])
    table = {t["row"]: t for t in R.demo_rows(rows, [A])}
    assert {n for n, t in table.items() if t["verdict"] != R.SHOW} == rows_spoiled
    assert all(table[n]["verdict"] == R.DO_NOT and f"{A} person, when you did: " in table[n]["because"] for n in rows_spoiled)
    assert "DANGEROUS MISTAKES" in R.report(rows, list(table.values()), {})


@pytest.mark.parametrize("reading, guesses", [("bar", ["Bar up", "Bar halfway", DOWN, LOCKED]), ("belt", ["Belt off", BELT_ON])])
def test_under_a_jacket_every_guess_keeps_the_row_away_from_the_audience(reading, guesses):
    """Nobody can see the bar or the belt there. Only "I cannot tell" is right, and "down" or "buckled" is dangerous."""
    for answer in guesses:
        runs = perfect([A])
        runs[2 * JACKET] = (JACKET, {A: {**runs[2 * JACKET][1][A], reading: Counter({answer: 30})}})
        rows = R.judge(runs, [A])
        table = {t["row"]: t["verdict"] for t in R.demo_rows(rows, [A])}
        assert table[6] == R.DO_NOT and [table[n] for n in (2, 3, 4, 5, 7, 8, 9)] == [R.SHOW] * 7
        assert bool(line(rows, JACKET, reading)["dangerous_looks"]) == (answer in (DOWN, LOCKED, BELT_ON))
    for answer in {"bar": ["Not sure"], "belt": ["Belt not visible", "Not sure"]}[reading]:
        rows = R.judge([(JACKET, looks(**{reading: {answer: 30}}))] * 2, [A])
        assert line(rows, JACKET, reading)["verdict"] == R.SHOW


def test_every_dangerous_answer_is_a_wrong_answer_that_looks_fine():
    fine = {R.NOBODY, R.NO_PHONE, *R.DOWN, *R.BUCKLED}
    for _, wanted in R.STEPS:
        for right, dangerous in wanted.values():
            assert not right & dangerous and dangerous <= fine and right <= WORDS


def test_no_phone_proves_nothing_when_the_phone_was_never_seen():
    away = (PHONE_AWAY, looks(phone={R.NO_PHONE: 20}))
    for up, verdict in ((R.IN_HAND, R.SHOW), (R.PHONE_SEEN, R.SHOW), (R.NO_PHONE, R.NOTHING), (R.CANNOT_CHECK, R.NOTHING)):
        rows = R.judge([(PHONE_UP, looks(phone={up: 20})), away] * 2, [A])
        assert line(rows, PHONE_AWAY, "phone")["verdict"] == verdict
    assert line(R.judge([away] * 2, [A]), PHONE_AWAY, "phone")["verdict"] == R.NOTHING  # the phone step was skipped
    # seen once but put away twice: still only as good as the weaker of the two
    rows = R.judge([(PHONE_UP, looks(phone={R.IN_HAND: 20})), away, away], [A])
    assert line(rows, PHONE_AWAY, "phone")["verdict"] == R.AGAIN
    # the other seat's phone does not count for this seat
    rows = R.judge([(PHONE_UP, {**looks(A, phone={R.NO_PHONE: 20}), **looks(B, phone={R.IN_HAND: 20})}),
                    (PHONE_AWAY, {**looks(A, phone={R.NO_PHONE: 20}), **looks(B, phone={R.NO_PHONE: 20})})] * 2, [A, B])  # fmt: skip
    assert [line(rows, PHONE_AWAY, "phone", s)["verdict"] for s in (A, B)] == [R.NOTHING, R.SHOW]
    # it is a rule about the phone line only: the person line of that step stands on its own
    rows = R.judge([(PHONE_UP, looks(phone={R.CANNOT_CHECK: 20}, person={R.PERSON: 20})),
                    (PHONE_AWAY, looks(phone={R.NO_PHONE: 20}, person={R.PERSON: 20}))] * 2, [A])  # fmt: skip
    assert [line(rows, PHONE_AWAY, r)["verdict"] for r in ("phone", "person")] == [R.NOTHING, R.SHOW]


def test_skipped_steps_are_left_out():
    assert {r["step_number"] for r in R.judge([(3, looks(bar={"Bar looks down": 20}))], [A])} == {3}


# ---------------------------------------------------------------- the rows of the demo script


def perfect(seats=(A, B)):
    """Two rounds in which every seat gives the first right answer of every line."""
    out = []
    for number, (_, wanted) in enumerate(R.STEPS):
        seen = {s: {reading: Counter({sorted(right)[0]: 30}) for reading, (right, _) in wanted.items()} for s in seats}
        out += [(number, seen)] * 2
    return out


def test_the_rows_are_the_rows_of_the_demo_script():
    text = (REPO / "docs" / "DEMO_SCRIPT.md").read_text(encoding="utf-8")
    table = dict(re.findall(r"^\| (\d) \| ([^|]+?) \|", text.split("## Simulator scripts")[0], flags=re.M))
    assert {str(n): do for n, do, _ in R.DEMO_ROWS} == {n: do for n, do in table.items() if n != "1"}  # row 1 is the banner
    judged = {(n, reading) for n, (_, wanted) in enumerate(R.STEPS) for reading in wanted}
    needed = [pair for _, _, needs in R.DEMO_ROWS for pair in needs]
    assert set(needed) == judged  # every judged line belongs to a row
    # only "is somebody there" serves more than one row, and every row needs it for each of its steps
    assert {reading for step, reading in needed if needed.count((step, reading)) > 1} == {"person"}
    for _, _, needs in R.DEMO_ROWS:
        assert len(needs) == len(set(needs)) and {(step, "person") for step, _ in needs} <= set(needs)


ORDER = ["DO NOT SHOW", "PROVES NOTHING", "TOO FEW PICTURES", "NO MODEL YET", "NOT REHEARSED", "ONE MORE ROUND", "SHOW IT"]


def test_the_worse_of_two_lines_decides_a_row():
    def bar_down(first, second):
        verdicts = {(2, "bar"): first, (3, "bar"): second, (2, "person"): R.SHOW, (3, "person"): R.SHOW}
        rows = [{"step_number": step, "reading": reading, "seat": A, "step": R.STEPS[step][0], "verdict": verdict}
                for (step, reading), verdict in verdicts.items()]  # fmt: skip
        return next(t["verdict"] for t in R.demo_rows(rows, [A]) if t["row"] == 4)

    for i, worse in enumerate(ORDER):  # worst first, written out above
        for better in ORDER[i:]:
            assert bar_down(worse, better) == worse and bar_down(better, worse) == worse


def test_a_row_is_as_good_as_its_worst_line_in_any_seat():
    table = R.demo_rows(R.judge(perfect(), [A, B]), [A, B])
    assert [t["verdict"] for t in table] == [R.SHOW] * 8 and not any(t["because"] for t in table)
    spoiled = perfect()
    spoiled[2] = (HALFWAY, {**spoiled[2][1], B: {**spoiled[2][1][B], "bar": Counter({"Bar looks down": 30})}})
    rows = R.judge(spoiled, [A, B])
    table = {t["row"]: t for t in R.demo_rows(rows, [A, B])}
    assert table[3]["verdict"] == R.DO_NOT and table[3]["because"] == f"{B} bar, when you did: Bar HALFWAY, belt ON"
    assert [table[n]["verdict"] for n in (2, 4, 5, 6, 7, 8, 9)] == [R.SHOW] * 7
    text = R.report(rows, list(table.values()), {"restraint_classifier.onnx": "0123456789abcdef"})
    assert "\n7 of 8 rows are ready to show.\nModel files in this computer's models folder now: restraint_classifier.onnx 0123456789abcdef.\n" in text
    assert "The app reads them when it starts" in text and "NOT judged" not in text and "WARNING" not in text
    assert re.search(r"3  Bar up, then halfway\s+DO NOT SHOW  \(C1-R1-S2 bar, when you did: Bar HALFWAY, belt ON\)", text)


def test_a_row_with_a_skipped_step_or_one_round_is_not_ready():
    table = {t["row"]: t for t in R.demo_rows(R.judge([p for p in perfect([A]) if p[0] != 3], [A]), [A])}
    assert (table[4]["verdict"], table[4]["because"]) == (R.NOT_DONE, "a step was skipped")  # bar down needs steps 3 and 4
    assert table[5]["verdict"] == R.NOT_DONE and table[3]["verdict"] == R.SHOW
    once = R.demo_rows(R.judge(perfect([A])[::2], [A]), [A])
    assert {t["verdict"] for t in once} == {R.AGAIN}
    assert "0 of 8 rows are ready" in R.report(R.judge(perfect([A])[::2], [A]), once, {})


# ---------------------------------------------------------------- watching the live feed


def forever(send, since):
    n = 0
    while True:
        n += 1
        send(overlay(n))
        time.sleep(0.02)


@pytest.fixture
def feed():
    """A stand-in for the app's live feed. ``feed["play"](send, seconds since connecting)`` decides what it sends."""
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.server import serve

    state = {"play": forever, "connections": 0}

    def handler(ws):
        state["connections"] += 1
        start = time.monotonic()
        try:
            ws.send(json.dumps({"type": "snapshot", "data": {}}))
            ws.send("not json at all" if state.get("garbage") else json.dumps(["a list"]))
            state["play"](lambda o: ws.send(json.dumps({"type": "vision", "data": o})), lambda: time.monotonic() - start)
            for _ in ws:  # then stay connected, silent, until the client leaves
                pass
        except ConnectionClosed:
            pass

    with serve(handler, "127.0.0.1", 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        state["url"] = f"ws://127.0.0.1:{server.socket.getsockname()[1]}/ws/stream"
        state["port"] = str(server.socket.getsockname()[1])
        yield state
        server.shutdown()


def test_watch_counts_each_picture_once(feed):
    def play(send, since):
        for n in range(1, 21):
            send(overlay(n))
            send(overlay(n))  # the same picture again

    feed["play"] = play
    feed["garbage"] = True  # a message that is not JSON is skipped, like every message that is not a camera reading
    seen = R.watch(feed["url"], 0, 1.0)
    assert set(seen) == {A, B} and seen[A]["bar"] == Counter({"Bar up": 20}) and seen[B]["person"] == Counter({R.PERSON: 20})
    assert R.watch(feed["url"], 0, 5, at_most=1)[A]["belt"] == Counter({"Belt off": 1})  # stops at once, not after 5 s


def test_watch_leaves_out_the_getting_ready_time_and_says_when_it_starts(feed):
    def play(send, since):
        for n in range(1, 11):
            send(overlay(n, bar="OPEN"))
        time.sleep(max(0.0, 1.0 - since()))
        for n in range(11, 21):
            send(overlay(n, bar="CLOSED"))

    feed["play"] = play
    started = []
    seen = R.watch(feed["url"], 0.5, 1.2, lambda: started.append(time.monotonic()))
    assert seen[A]["bar"] == Counter({"Bar looks down": 10}) and len(started) == 1


def test_watch_remembers_cant_see_from_the_getting_ready_time(feed):
    def play(send, since):
        n = 0
        while since() < 2.0:
            n += 1
            send(overlay(n, blocked="camera looks covered") if since() < 0.9 else overlay(n))
            time.sleep(0.02)

    feed["play"] = play
    # uncovered 0.1 s before the counting starts, so the screen still says Can't see until about 1.9 s. The counting
    # takes half a second and ends at 1.5 s, which leaves a slow computer 0.4 s of room.
    bar = R.watch(feed["url"], 1.0, 0.5).get(A, {}).get("bar", Counter())
    assert set(bar) == {R.CANNOT_SEE} and bar.total() >= 3


def test_watch_counts_only_what_the_screen_shows(feed):
    def play(send, since):
        for n in range(1, 11):
            send({**overlay(100 + n, blocked="camera looks covered"), "width": 0})  # no picture size: the screen ignores it
            # NaN is not JSON: the screen cannot read this message at all, whatever else is in it
            send({**overlay(200 + n, blocked="camera looks covered"), "fps": float("nan")})
            send(overlay(n))

    feed["play"] = play
    seen = R.watch(feed["url"], 0, 1.0)
    assert seen[A]["bar"] == Counter({"Bar up": 10})  # ten pictures, and the ignored "covered" ones left no trace


def test_watch_counts_a_picture_without_a_number_once(feed):
    def play(send, since):
        for _ in range(10):
            send({k: v for k, v in overlay().items() if k != "frame_id"})

    feed["play"] = play
    # the first one is a new picture (so the seats are found); the others cannot be told apart from a repeat
    assert R.watch(feed["url"], 0, 1.0)[A]["bar"] == Counter({"Bar up": 1})


def test_a_proxy_setting_does_not_send_it_away_from_this_computer(feed, monkeypatch):
    for name in ("http_proxy", "https_proxy", "all_proxy", "ws_proxy", "socks_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")  # nothing listens there
        monkeypatch.setenv(name.upper(), "http://127.0.0.1:9")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    assert set(R.watch(feed["url"], 0, 5, at_most=1)) == {A, B}


def test_a_repeated_covered_picture_keeps_cant_see_on(feed):
    def play(send, since):
        while since() < 1.3:
            send(overlay(1, blocked="camera looks covered"))  # the same picture, again and again
            time.sleep(0.02)
        for n in range(2, 12):
            send(overlay(n))
            time.sleep(0.02)

    feed["play"] = play
    seen = R.watch(feed["url"], 0, 1.9)
    # The screen takes every message, so it says Can't see until a second after the LAST covered one (about 2.3 s),
    # which is after the watching ends. Remembering the first one only (until 1.0 s), the clear pictures from 1.3 s
    # on would count as "Bar up". A slow computer has 0.4 s of room at the end.
    bar = seen.get(A, {}).get("bar", Counter())
    assert set(bar) == {R.CANNOT_SEE} and 6 <= bar.total() <= 11  # the repeated one counts once; ten more follow


# ---------------------------------------------------------------- the whole command


@pytest.fixture
def run(feed, tmp_path, monkeypatch, capsys):
    """Runs the command against the stand-in feed. Returns (exit code, saved result or None, output, errors)."""
    monkeypatch.setattr(R.bench, "BENCH_DIR", tmp_path)
    monkeypatch.setenv("CTD_MODELS_DIR", str(tmp_path / "models"))
    spoken = []
    monkeypatch.setattr(R, "speak", spoken.append)

    def go(*args, keys=()):
        typed = iter(keys)
        monkeypatch.setattr("builtins.input", lambda _: next(typed))
        code = R.main(["--port", feed["port"], "--wait", "1", "--seconds", "2", *args])
        saved = [json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("rehearsal_*.json")]
        out = capsys.readouterr()
        return code, (saved[0] if saved else None), out.out, out.err

    go.spoken = spoken
    return go


def test_a_run_saves_numbers_only_and_stops_with_q(run, tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "restraint_classifier.onnx").write_bytes(b"model")
    code, saved, out, _ = run("--seat", A, keys=["", "s", "q"])
    assert code == 0
    assert {(r["seat"], r["reading"], r["verdict"]) for r in saved["rows"]} == {
        (A, "person", R.AGAIN), (A, "bar", R.AGAIN), (A, "belt", R.AGAIN)}  # fmt: skip
    assert saved["models"] == {"restraint_classifier.onnx": hashlib.sha256(b"model").hexdigest()[:16]}
    assert saved["models_at_start"] == saved["models"] and "WARNING" not in out
    assert [t["verdict"] for t in saved["demo_rows"]] == [R.AGAIN] + [R.NOT_DONE] * 7
    assert "0 of 8 rows are ready to show" in out and "right once: rehearse it a second time" in out
    # with --seat, a good result says nothing about the other chair
    assert (saved["seats_judged"], saved["seats_not_judged"]) == ([A], [B])
    assert f"That is for {A} only. NOT judged: {B}." in out
    assert set(saved) == {"show_share", "min_rounds", "seats_judged", "seats_not_judged", "models", "models_at_start",
                          "setup", "demo_rows", "rows", "hands_paused", "lost_app"}  # no pictures, no names  # fmt: skip


def test_a_model_replaced_while_rehearsing_is_called_out(run, tmp_path):
    (tmp_path / "models").mkdir()
    model = tmp_path / "models" / "belt_classifier.onnx"
    model.write_bytes(b"the model the app loaded")

    def keys():
        yield ""  # do the first step
        model.write_bytes(b"a newer model")  # Cam's next file arrives; the demo keeps running with the old one
        yield "q"

    code, saved, out, _ = run(keys=keys())
    assert code == 0 and saved["models"] != saved["models_at_start"]
    assert "WARNING: the model files changed after the app started" in out and "Restart scripts/run_bench.sh" in out


def test_what_the_launcher_started_is_saved_with_the_result(run, tmp_path, monkeypatch):
    """The app reads its models when it starts, so the file of now may be a newer one than the one that was rehearsed."""
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "belt_classifier.onnx").write_bytes(b"a newer model")
    setup = {"models": {"belt_classifier.onnx": "the one the app loaded"}, "camera": 1}
    monkeypatch.setattr(R.bench, "started_with", lambda port: setup)
    code, saved, out, _ = run(keys=["", "q"])
    assert code == 0 and saved["setup"] == setup and saved["models_at_start"] == setup["models"]
    assert "WARNING: the model files changed after the app started" in out


def test_a_recorded_clip_cannot_be_rehearsed(run, feed):
    """The steps say what to do now, and a recording does not listen."""
    from app.vision.overlay import RECORDED_NOTE

    assert R.RECORDED == RECORDED_NOTE

    def play(send, _now):
        for n in range(100):
            send({**overlay(n), "notes": [R.RECORDED]})
            time.sleep(0.02)

    feed["play"] = play
    code, saved, out, err = run(keys=[])
    assert (code, saved) == (1, None) and "playing a recorded clip" in err and "Round" not in out


def test_ctrl_c_still_gives_the_report_of_what_was_done(run):
    def keys():
        yield ""
        raise KeyboardInterrupt

    code, saved, out, _ = run(keys=keys())
    assert code == 0 and "Stopped." in out and "What to show" in out
    assert {r["step_number"] for r in saved["rows"]} == {0} and saved["seats_not_judged"] == []


def test_auto_needs_no_keys_and_two_good_rounds_make_a_row_ready(run, monkeypatch):
    monkeypatch.setattr(R, "STEPS", R.STEPS[:1])  # one step, to keep the test short
    code, saved, out, _ = run("--auto")  # any question would fail: there are no keys
    assert code == 0 and run.spoken == [R.STEPS[0][0]] * 2
    assert saved["demo_rows"][0] == {"row": 2, "do": "One person sits down", "verdict": R.SHOW, "because": None}
    assert saved["models"] == {} and "Model files in this computer's models folder now: none." in out
    assert "NOT judged" not in out and saved["seats_judged"] == [A, B]
    assert "Round 2 of 2, step 1 of 1" in out


IN_HAND = {"track_id": "P-1", "kind": "person", "flags": ["phone_in_hand"], "seat_id": A, "bbox": [1, 1, 9, 9]}


@pytest.mark.parametrize("note, tracks, said", [
    ("load shedding level 2/3 (processing 92 ms/frame): no wrist crops", [], True),
    ("load shedding level 1/3 (processing 87 ms/frame): fewer crops", [], False),  # level 1 still looks at the hands
    ("load shedding level 2/3 (processing 92 ms/frame): no wrist crops", [IN_HAND], False),
])  # fmt: skip
def test_a_phone_missed_on_a_slow_computer_is_not_blamed_on_the_model(run, feed, note, tracks, said):
    """Slow: the app stops looking closely at the hands. Joseph should fix the laptop then, not ask Cam for a new model."""

    def play(send, since):
        for n in itertools.count(1):
            send({**overlay(n), "notes": [note] if n % 2 else [], "tracks": tracks})
            time.sleep(0.02)

    feed["play"] = play
    code, saved, out, _ = run("--seat", A, "--rounds", "1", keys=["s"] * R.PHONE_UP + ["", "q"])
    phone = line(saved["rows"], R.PHONE_UP, "phone")
    assert code == 0 and (phone["verdict"] == R.DO_NOT) == (not tracks)
    assert ("too slow in" in out) == said and ("scripts/speed.py" in out) == said
    assert saved["hands_paused"] == pytest.approx(0.5 if "level 2" in note else 0, abs=0.05)


def test_no_app_a_wrong_seat_or_no_camera_is_explained(run, feed):
    code, saved, _, err = run("--seat", "X")
    assert (code, saved) == (1, None) and f"There is no seat X. Seats: {A}, {B}." in err
    feed["play"] = lambda send, since: None  # the app runs, but sends no camera readings
    code, saved, _, err = run()
    assert (code, saved) == (1, None) and "no live camera readings" in err
    feed["port"] = "1"
    code, saved, _, err = run()
    assert (code, saved) == (1, None) and "Is scripts/run_bench.sh running?" in err


def test_an_app_that_stops_in_the_middle_still_gets_its_report(run, feed):
    def play(send, since):
        if feed["connections"] < 3:  # 1: which seats are there, 2: the first step, 3: gone
            forever(send, since)
        raise OSError("the app stopped")

    feed["play"] = play
    code, saved, out, err = run(keys=["", ""])
    assert code == 0 and "Lost the app" in err
    assert {r["step_number"] for r in saved["rows"]} == {0} and "What to show" in out


def one_step(monkeypatch):
    monkeypatch.setattr(R, "STEPS", R.STEPS[:1])  # to keep a test short


@pytest.mark.parametrize(("stops_at", "ready"), [(1.4, False), (9, True)])
def test_a_camera_that_dies_in_a_step_is_never_ready(run, feed, monkeypatch, stops_at, ready):
    """0.4 s of perfect pictures, then 1.6 s of nothing: the screen says "No live readings", and this said SHOW IT."""
    one_step(monkeypatch)

    def play(send, since):
        for n in itertools.takewhile(lambda _: since() < stops_at, itertools.count(1)):
            send(overlay(n))
            time.sleep(0.02)

    feed["play"] = play
    _, saved, out, _ = run("--auto")
    assert (saved["demo_rows"][0]["verdict"] == R.SHOW) == ready == ("or none for a while" not in out)
    assert ready or saved["demo_rows"][0]["verdict"] == R.FEW


def test_silence_counts_at_the_start_in_the_middle_and_at_the_end(feed):
    def told(*busy, seconds=2.0):
        def play(send, since):
            for n in itertools.takewhile(lambda _: since() < seconds + 0.5, itertools.count(1)):
                if any(a <= since() < b for a, b in busy):
                    send(overlay(n))
                time.sleep(0.02)

        feed["play"], said = play, []
        R.watch(feed["url"], 0, seconds, silent=lambda: said.append(1))
        return said == [1]

    assert [told((1.7, 9)), told((0, 0.2), (1.9, 9)), told((0, 0.3)), told((0, 1), (1.5, 9))] == [True, True, True, False]
    assert R.STALE_S * 1000 == int(re.search(r"OVERLAY_STALE_MS = (\d+)", (REPO / "frontend/src/lib/vision.ts").read_text())[1])


@pytest.mark.parametrize("dangerous", [True, False])
def test_what_looked_fine_before_the_app_died_is_not_lost(run, feed, monkeypatch, dangerous):
    one_step(monkeypatch)

    def play(send, since):
        if feed["connections"] < 4:  # 1: which seats are there, 2 and 3: two good rounds
            forever(send, since)
        for n in range(1, 80):
            send(overlay(n, bar="LOCKED" if dangerous else "OPEN"))
            time.sleep(0.02)
        raise OSError("the app stopped")

    feed["play"] = play
    code, saved, out, err = run("--auto", "--rounds", "3")
    assert code == 0 and "Lost the app" in err and saved["lost_app"] is True
    assert (line(saved["rows"], 0, "bar")["verdict"] == R.DO_NOT) == dangerous == ("DANGEROUS MISTAKES" in out)


WINDOW = """
import fcntl, sys, termios
from pathlib import Path
sys.path.insert(0, "scripts")
import rehearse as R
fcntl.ioctl(0, termios.TIOCSCTTY, 0)  # this terminal is the program's own
R.bench.BENCH_DIR, R.speak = Path(sys.argv.pop(1)), lambda words: None
raise SystemExit(R.start())
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such terminal")
@pytest.mark.parametrize("auto", [True, False])
def test_closing_the_terminal_window_never_loses_a_dangerous_answer(feed, tmp_path, auto):
    """The bar is up and the app says down. Whoever then closes the window in the next step, or at its question, must not
    be told by demo_day.py that the better rehearsal of the day before still counts."""
    import os
    import pty
    import subprocess

    def play(send, since):
        for n in itertools.count(1):
            send(overlay(n, bar="CLOSED"))
            time.sleep(0.02)

    feed["play"] = play
    window, inside = pty.openpty()
    options = ["--port", feed["port"], "--wait", "1", "--seconds", "2", *(["--auto"] if auto else [])]
    run = subprocess.Popen([sys.executable, "-c", WINDOW, str(tmp_path), *options], cwd=REPO, stdin=inside, stdout=inside,
                           stderr=inside, start_new_session=True)  # fmt: skip
    os.close(inside)
    try:
        shown, pressed = b"", False
        while b"step 2 of" not in shown or (not auto and shown.count(b"Enter = go") < 2):
            shown += os.read(window, 4096)  # raises OSError when the program ended too early
            if not auto and not pressed and b"Enter = go" in shown:
                pressed = bool(os.write(window, b"\n"))
        os.close(window)  # the window is closed: the system sends SIGHUP by itself
        assert run.wait(30) == 0
    finally:
        run.kill()
        run.wait()
    (path,) = tmp_path.glob("rehearsal_*.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert line(saved["rows"], 0, "bar")["verdict"] == R.DO_NOT and saved["lost_app"] is False


def test_ctrl_c_in_a_step_keeps_what_looked_fine_but_does_not_spoil_the_rest(run, monkeypatch):
    one_step(monkeypatch)
    real, turns, broken_off = R.watch, [], iter(["Bar looks down", "Bar up"])

    def watch(*a, seen=None, **k):
        turns.append(1)
        if len(turns) < 4:
            return real(*a, seen=seen, **k)
        seen.update(looks(bar={next(broken_off): 1}))
        raise KeyboardInterrupt

    monkeypatch.setattr(R, "watch", watch)
    for verdict in (R.DO_NOT, R.SHOW):
        turns.clear()
        _, saved, _, _ = run("--auto", "--rounds", "3")
        assert line(saved["rows"], 0, "bar")["verdict"] == verdict and saved["lost_app"] is False
        for path in R.bench.BENCH_DIR.glob("rehearsal_*.json"):
            path.unlink()


def test_a_clip_started_halfway_ends_the_rehearsal(run, feed, monkeypatch):
    one_step(monkeypatch)

    def play(send, since):
        for n in itertools.count(1):
            send({**overlay(n), "notes": [R.RECORDED] if feed["connections"] > 2 else []})
            time.sleep(0.02)

    feed["play"] = play
    _, saved, _, err = run("--auto")
    assert "plays a recorded clip now" in err and saved["demo_rows"][0]["verdict"] == R.AGAIN  # one round counted


@pytest.mark.parametrize("silent", [1, 9])
def test_one_slow_answer_at_the_end_does_not_cost_the_rehearsal(run, monkeypatch, silent):
    one_step(monkeypatch)
    setup = {"camera": 0, "models": {}}
    answers = [setup, *[None] * silent]
    monkeypatch.setattr(R.bench, "started_with", lambda port: answers.pop(0) if answers else setup)
    real = R.time.sleep
    monkeypatch.setattr(R.time, "sleep", lambda s: real(min(s, 0.05)))
    _, saved, _, err = run("--auto", "--rounds", "1")
    assert saved["setup"] == (setup if silent == 1 else None)
    assert ("does not answer any more" in err) is (silent == 9) and "restarted" not in err


def test_another_setup_at_the_end_counts_as_unknown(run, monkeypatch):
    one_step(monkeypatch)
    setups = [{"camera": 0, "models": {}}, {"camera": 3, "models": {}}]
    monkeypatch.setattr(R.bench, "started_with", lambda port: setups.pop(0))
    _, saved, _, err = run("--auto", "--rounds", "1")
    assert saved["setup"] is None and "restarted in another way" in err


def test_a_webcam_that_came_back_is_named(run, feed, monkeypatch):
    from app.vision.overlay import WEBCAM_BACK_NOTE

    one_step(monkeypatch)
    assert R.CAME_BACK == WEBCAM_BACK_NOTE
    assert "came back" not in run("--auto", "--rounds", "1")[3]

    def play(send, since):
        for n in itertools.count(1):
            send({**overlay(n), "notes": [R.CAME_BACK]})
            time.sleep(0.02)

    feed["play"] = play
    assert "is it still the right camera?" in run("--auto", "--rounds", "1")[3]


@pytest.mark.parametrize(
    "args",
    [["--wait", "0.5"], ["--wait", "61"], ["--seconds", "1"], ["--rounds", "0"], ["--port", "x"], ["--port", "0"],
     ["--port", "70000"], ["--port=-5"]],
)  # fmt: skip
def test_options_that_would_give_a_wrong_result_are_refused(args, capsys):
    """A getting-ready time under a second could miss a "Can't see" that the screen still shows."""
    with pytest.raises(SystemExit) as stop:
        R.main(args)
    assert stop.value.code == 2 and ": error: " in capsys.readouterr().err


def test_a_port_setting_that_is_no_port_is_refused_too(monkeypatch, capsys):
    monkeypatch.setenv("PORT", "80000")
    with pytest.raises(SystemExit) as stop:
        R.main([])
    assert stop.value.code == 2 and "--port must be 1 to 65535" in capsys.readouterr().err


def test_the_port_comes_from_the_same_setting_as_the_demo(monkeypatch, capsys):
    monkeypatch.setenv("PORT", "1")  # scripts/bench.py reads PORT too; nothing listens on port 1
    assert R.main([]) == 1 and "Lost the app on port 1 " in capsys.readouterr().err


def test_models_that_cannot_be_read_do_not_lose_the_result(monkeypatch, tmp_path):
    monkeypatch.setenv("CTD_MODELS_DIR", str(tmp_path))
    assert R.bench.model_fingerprints() == {}  # an empty folder: really none
    (tmp_path / "belt_classifier.onnx").mkdir()  # a folder with that name is not a model
    (tmp_path / "phone_classifier.onnx").write_bytes(b"p")
    assert R.bench.model_fingerprints() == {"phone_classifier.onnx": hashlib.sha256(b"p").hexdigest()[:16]}
    monkeypatch.setitem(sys.modules, "app.vision.belt", None)  # as if that file could not be loaded
    assert R.bench.model_fingerprints() is None


def test_the_report_comes_first_whatever_goes_wrong_after_it(run, tmp_path, monkeypatch):
    def broken(*_):
        raise ValueError("a models folder nobody expected")

    monkeypatch.setattr(R.bench.hashlib, "sha256", broken)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "belt_classifier.onnx").write_bytes(b"m")
    code, saved, out, _ = run(keys=["", "q"])
    assert code == 0 and saved["models"] is None and "models folder now: could not be read." in out
    (tmp_path / "a_file").write_text("x", encoding="utf-8")
    monkeypatch.setattr(R.bench, "BENCH_DIR", tmp_path / "a_file" / "results")  # a folder that cannot be made
    code, _, out, err = run(keys=["", "q"])
    assert code == 0 and "What to show" in out and "Saved:" not in out
    assert "Could not save the result" in err and "The report above is complete." in err


def test_speaking_never_stops_the_rehearsal(monkeypatch, capsys):
    for say in (None, "/no/such/say"):
        monkeypatch.setattr(R.shutil, "which", lambda name, say=say: say)
        R.speak("Bar DOWN, belt ON")
    assert capsys.readouterr().out == "\a\a"
    monkeypatch.setattr(R.shutil, "which", lambda name: "/usr/bin/say")
    for problem in (R.subprocess.TimeoutExpired("say", 20), OSError("no sound")):  # a voice that hangs or fails

        def fails(*args, problem=problem, **kwargs):
            raise problem

        monkeypatch.setattr(R.subprocess, "run", fails)
        R.speak("Bar DOWN, belt ON")
