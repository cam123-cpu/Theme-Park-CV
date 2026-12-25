"""The rehearsal helper: does it say what the bench screen says, and judge the live readings honestly?"""

import hashlib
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
WORDS = {*R.BAR.values(), *R.BELT.values(), R.PERSON, R.NOBODY, R.UNSURE_PERSON, R.IN_HAND, R.PHONE_SEEN, R.NO_PHONE,
         R.CANNOT_SEE, R.CANNOT_CHECK, R.CANNOT_CHECK_PEOPLE, R.NO_MODEL, R.NOT_SURE, R.NO_READING}  # fmt: skip
SIT, HALFWAY, PHONE_UP, PHONE_AWAY, COVER, UNCOVER = 0, 1, R.PHONE_UP, R.PHONE_AWAY, 6, 7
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


# ---------------------------------------------------------------- the same words as the screen


@pytest.mark.parametrize("case", CASES, ids=[c["name"][:70] for c in CASES])
def test_it_says_what_the_screen_says(case):
    """The screen's own test (readings.cases.test.ts) reads the same file, with the same expected words."""
    memory = {}
    for frame in case["frames"]:
        assert R.look(frame["overlay"], memory, frame["at"]) == frame["says"], f"at {frame['at']} ms"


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
    wild = {"1" * 5000: 0.5, "²": 0.5, "OPEN": 0.5, 7: 0.5}  # names no number parser may choke on
    assert R.top_word(wild, "not passed", R.BAR) == R.NOT_SURE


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


@pytest.mark.parametrize(
    "step, reading, answer",
    [(SIT, "bar", "Bar looks down"), (HALFWAY, "bar", "Bar looks down and locked"), (SIT, "belt", "Belt looks buckled"),
     (2, "belt", "Belt looks buckled"), (PHONE_UP, "phone", R.NO_PHONE), (COVER, "phone", R.NO_PHONE),
     (COVER, "bar", "Bar looks down"), (COVER, "person", R.NOBODY), (SIT, "person", R.NOBODY), (UNCOVER, "person", R.NOBODY)],
)  # fmt: skip
def test_looking_fine_while_it_is_not_is_always_reported_and_never_shown(step, reading, answer):
    right = next(iter(R.STEPS[step][1][reading][0]))
    rows = R.judge([(step, looks(**{reading: {right: 99, answer: 1}}))] * 2, [A])
    row = line(rows, step, reading)
    assert (row["dangerous_looks"], row["verdict"]) == (2, R.DO_NOT)  # 99% right is not good enough here
    text = R.report(rows, R.demo_rows(rows, [A]), None)
    assert "DANGEROUS MISTAKES" in text and "not an accuracy score" in text
    assert f'{A} {reading} said "{answer}" in 2 of 200 looks. You did: {R.STEPS[step][0]}' in text
    assert f"  99% right  DO NOT SHOW  mostly wrong as: {answer}; dangerous, see below" in text
    assert "Trained models: could not be read." in text  # not "none": that would be a claim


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
    assert set(needed) == judged and len(needed) == len(judged)  # every judged line belongs to exactly one row


def test_a_row_is_as_good_as_its_worst_line_in_any_seat():
    table = R.demo_rows(R.judge(perfect(), [A, B]), [A, B])
    assert [t["verdict"] for t in table] == [R.SHOW] * 7 and not any(t["because"] for t in table)
    spoiled = perfect()
    spoiled[2] = (HALFWAY, {**spoiled[2][1], B: {"bar": Counter({"Bar looks down": 30}), "belt": Counter({"Belt looks buckled": 30})}})
    rows = R.judge(spoiled, [A, B])
    table = {t["row"]: t for t in R.demo_rows(rows, [A, B])}
    assert table[3]["verdict"] == R.DO_NOT and table[3]["because"] == f"{B} bar, when you did: Bar HALFWAY, belt ON"
    assert [table[n]["verdict"] for n in (2, 4, 5, 6, 7, 8)] == [R.SHOW] * 6
    text = R.report(rows, list(table.values()), {"restraint_classifier.onnx": "0123456789abcdef"})
    assert "6 of 7 rows are ready to show. Trained models: restraint_classifier.onnx 0123456789abcdef." in text
    assert re.search(r"3  Bar up, then halfway\s+DO NOT SHOW  \(C1-R1-S2 bar, when you did: Bar HALFWAY, belt ON\)", text)


def test_a_row_with_a_skipped_step_or_one_round_is_not_ready():
    table = {t["row"]: t for t in R.demo_rows(R.judge([p for p in perfect([A]) if p[0] != 3], [A]), [A])}
    assert (table[4]["verdict"], table[4]["because"]) == (R.NOT_DONE, "a step was skipped")  # bar down needs steps 3 and 4
    assert table[5]["verdict"] == R.NOT_DONE and table[3]["verdict"] == R.SHOW
    once = R.demo_rows(R.judge(perfect([A])[::2], [A]), [A])
    assert {t["verdict"] for t in once} == {R.AGAIN}
    assert "0 of 7 rows are ready" in R.report(R.judge(perfect([A])[::2], [A]), once, {})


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
    # uncovered 0.3 s before the counting starts, so the screen still says Can't see until about 1.9 s. The counting
    # ends at 1.5 s, which leaves a slow computer 0.4 s of room.
    seen = R.watch(feed["url"], 1.2, 0.3)
    assert set(seen[A]["bar"]) == {R.CANNOT_SEE} and seen[A]["bar"].total() >= 3


def test_watch_counts_only_what_the_screen_shows(feed):
    def play(send, since):
        for n in range(1, 11):
            send({**overlay(100 + n, blocked="camera looks covered"), "width": 0})  # no picture size: the screen ignores it
            send(overlay(n))

    feed["play"] = play
    seen = R.watch(feed["url"], 0, 1.0)
    assert seen[A]["bar"] == Counter({"Bar up": 10})  # ten pictures, and the ignored "covered" ones left no trace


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
    assert set(seen[A]["bar"]) == {R.CANNOT_SEE} and seen[A]["bar"].total() == 11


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
    assert [t["verdict"] for t in saved["demo_rows"]] == [R.AGAIN] + [R.NOT_DONE] * 6
    assert "0 of 7 rows are ready to show" in out and "right once: rehearse it a second time" in out
    assert set(saved) == {"show_share", "min_rounds", "models", "demo_rows", "rows"}  # no pictures, no names


def test_auto_needs_no_keys_and_two_good_rounds_make_a_row_ready(run, monkeypatch):
    monkeypatch.setattr(R, "STEPS", R.STEPS[:1])  # one step, to keep the test short
    code, saved, out, _ = run("--auto")  # any question would fail: there are no keys
    assert code == 0 and run.spoken == [R.STEPS[0][0]] * 2
    assert saved["demo_rows"][0] == {"row": 2, "do": "One person sits down", "verdict": R.SHOW, "because": None}
    assert saved["models"] == {} and "Trained models: none in this computer's models folder." in out
    assert "Round 2 of 2, step 1 of 1" in out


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


def test_the_port_comes_from_the_same_setting_as_the_demo(monkeypatch, capsys, feed):
    monkeypatch.setenv("PORT", "1")  # scripts/bench.py reads PORT too; nothing listens on port 1
    assert R.main([]) == 1 and "Lost the app on port 1 " in capsys.readouterr().err


def test_models_that_cannot_be_read_do_not_lose_the_result(monkeypatch, tmp_path):
    monkeypatch.setenv("CTD_MODELS_DIR", str(tmp_path))
    assert R.model_fingerprints() == {}  # an empty folder: really none
    (tmp_path / "belt_classifier.onnx").mkdir()  # a folder with that name is not a model
    (tmp_path / "phone_classifier.onnx").write_bytes(b"p")
    assert R.model_fingerprints() == {"phone_classifier.onnx": hashlib.sha256(b"p").hexdigest()[:16]}
    monkeypatch.setitem(sys.modules, "app.vision.belt", None)  # as if that file could not be loaded
    assert R.model_fingerprints() is None


def test_speaking_never_stops_the_rehearsal(monkeypatch, capsys):
    for say in (None, "/no/such/say"):
        monkeypatch.setattr(R.shutil, "which", lambda name, say=say: say)
        R.speak("Bar DOWN, belt ON")
    assert capsys.readouterr().out == "\a\a"
