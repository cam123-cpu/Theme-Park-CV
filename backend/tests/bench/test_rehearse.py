"""The rehearsal helper: does it judge the live readings honestly, and use the screen's own words?"""

import json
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


def overlay(frame=1, bar="OPEN", belt="UNBUCKLED", tracks=(), notes=(), detector="yolox", **readings):
    r = {"restraint_probs": {bar: 0.9, "UNKNOWN": 0.1}, "restraint_gate": "not passed",
         "belt_probs": {belt: 0.8, "NOT_VISIBLE": 0.2}, "belt_gate": "not passed", **readings}  # fmt: skip
    seats = [{"seat_id": s, "occupant": "p1", "readings": r} for s in (A, B)]
    return {"frame_id": frame, "model": {"detector": detector}, "tracks": list(tracks), "notes": list(notes), "seats": seats}


def says(o, seat=0):
    return R.answers(o["seats"][seat], o)


def looks(**answers):
    return {A: {k: Counter(v) for k, v in answers.items()}}


def rows_of(rows, step, reading):
    return next(r for r in rows if r["step"] == R.STEPS[step][0] and r["reading"] == reading)


def test_the_words_are_the_words_of_the_screen():
    code = (REPO / "frontend/src/components/bench/readings.ts").read_text(encoding="utf-8")
    words = [*R.BAR.values(), *R.BELT.values(), R.PERSON, R.NOBODY, R.CANNOT_SEE, R.IN_HAND, R.PHONE_SEEN, R.NO_PHONE,
             R.NO_MODEL, R.NOT_SURE, R.NO_READING, R.CANNOT_CHECK]  # fmt: skip
    assert [w for w in words if f'"{w}"' not in code] == []
    for name, word in {**R.BAR, **R.BELT}.items():
        assert f'{name}: ["{word}"' in code


def test_readings_become_the_answers_on_the_screen():
    assert says(overlay()) == {"person": R.PERSON, "bar": "Bar up", "belt": "Belt off", "phone": R.NO_PHONE}
    assert says(overlay(restraint_probs=None))["bar"] == R.NO_READING
    assert says(overlay(restraint_probs=None, restraint_gate=None))["bar"] == R.NO_MODEL
    assert says(overlay(unsure="edge"))["person"] == R.NOT_SURE
    assert set(says(overlay(blocked="camera looks covered")).values()) == {R.CANNOT_SEE}
    off = says(overlay(detector="yolox (unavailable)"))
    assert off["person"] == off["phone"] == R.CANNOT_CHECK
    assert says(overlay(notes=["phone check failed"]))["phone"] == R.CANNOT_CHECK


def test_a_phone_counts_only_for_its_own_seat_and_only_while_it_is_there():
    phone = {"kind": "object", "article_class": "PHONE", "seat_id": A, "flags": []}
    o = overlay(tracks=[phone])
    assert (says(o)["phone"], says(o, 1)["phone"]) == (R.PHONE_SEEN, R.NO_PHONE)
    for flag in ("lost", "new"):
        assert says(overlay(tracks=[{**phone, "flags": [flag]}]))["phone"] == R.NO_PHONE
    held = {"kind": "person", "seat_id": A, "flags": ["phone_in_hand"]}
    assert says(overlay(tracks=[phone, held]))["phone"] == R.IN_HAND


def test_the_worst_round_decides():
    good, bad = {"Bar up": 20}, {"Bar up": 10, "Not sure": 10}
    assert rows_of(R.judge([(0, looks(bar=good))] * 2, [A]), 0, "bar")["verdict"] == "SHOW IT"
    row = rows_of(R.judge([(0, looks(bar=good)), (0, looks(bar=bad))], [A]), 0, "bar")
    assert (row["verdict"], row["worst_round_right"], row["most_common_mistake"]) == ("DO NOT SHOW", 0.5, "Not sure")


def test_few_pictures_or_no_model_is_never_ready_to_show():
    assert rows_of(R.judge([(0, looks(bar={"Bar up": R.MIN_LOOKS - 1}))], [A]), 0, "bar")["verdict"] == "TOO FEW PICTURES"
    assert rows_of(R.judge([(0, {})], [A]), 0, "bar")["verdict"] == "TOO FEW PICTURES"
    # one good round must not hide a round without pictures
    assert rows_of(R.judge([(0, looks(bar={"Bar up": 50})), (0, {})], [A]), 0, "bar")["verdict"] == "TOO FEW PICTURES"
    assert rows_of(R.judge([(0, looks(bar={R.NO_MODEL: 20}))], [A]), 0, "bar")["verdict"] == "NO MODEL YET"


@pytest.mark.parametrize(
    "step, reading, answer",
    [(0, "bar", "Bar looks down"), (1, "bar", "Bar looks down and locked"), (0, "belt", "Belt looks buckled"),
     (2, "belt", "Belt looks buckled"), (4, "phone", R.NO_PHONE), (6, "phone", R.NO_PHONE), (0, "person", R.NOBODY)],
)  # fmt: skip
def test_looking_fine_while_it_is_not_is_always_reported(step, reading, answer):
    right = next(iter(R.STEPS[step][1][reading][0]))
    rows = R.judge([(step, looks(**{reading: {right: 99, answer: 1}}))], [A])
    row = rows_of(rows, step, reading)
    assert (row["dangerous_looks"], row["verdict"]) == (1, "DO NOT SHOW")  # 99% right is not good enough here
    text = R.report(rows)
    assert "DANGEROUS MISTAKES" in text and "1 of 100 looks" in text and "not an accuracy score" in text


def test_no_phone_proves_nothing_when_the_phone_was_never_seen():
    away = (R.PHONE_AWAY, looks(phone={R.NO_PHONE: 20}))
    for up, verdict in ((R.IN_HAND, "SHOW IT"), (R.NO_PHONE, "PROVES NOTHING")):
        rows = R.judge([(R.PHONE_UP, looks(phone={up: 20})), away], [A])
        assert rows_of(rows, R.PHONE_AWAY, "phone")["verdict"] == verdict
    assert rows_of(R.judge([away], [A]), R.PHONE_AWAY, "phone")["verdict"] == "PROVES NOTHING"


def test_skipped_steps_are_left_out():
    assert {r["step"] for r in R.judge([(3, looks(bar={"Bar looks down": 20}))], [A])} == {R.STEPS[3][0]}


@pytest.fixture
def feed():
    """A stand-in for the app: sends every picture twice, like a feed that repeats itself."""
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.server import serve

    state = {"overlay": overlay}

    def send(ws):
        n = 0
        try:
            while True:
                n += 1
                ws.send(json.dumps({"type": "snapshot", "data": {}}))
                for _ in range(2):
                    ws.send(json.dumps({"type": "vision", "data": state["overlay"](n)}))
                time.sleep(0.02)
        except ConnectionClosed:
            pass

    with serve(send, "127.0.0.1", 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        state["port"] = server.socket.getsockname()[1]
        yield state
        server.shutdown()


def test_watch_counts_each_picture_once_and_skips_the_getting_ready_time(feed):
    url = f"ws://127.0.0.1:{feed['port']}/ws/stream"
    start = time.monotonic()
    feed["overlay"] = lambda n: overlay(n, bar="OPEN" if time.monotonic() < start + 0.5 else "CLOSED")
    seen = R.watch(url, 0.8, 0.6)
    assert set(seen) == {A, B}
    assert set(seen[A]["bar"]) == {"Bar looks down"}
    assert 5 <= seen[A]["bar"].total() <= 31  # 0.6 s of a picture every 0.02 s, not twice that


def test_a_whole_run_saves_numbers_and_stops_with_q(feed, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(R.bench, "BENCH_DIR", tmp_path)
    monkeypatch.setattr(R.bench, "model_report", lambda: ["  Lap bar: ready"])
    keys = iter(["", "s", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(keys))
    assert R.main(["--port", str(feed["port"]), "--wait", "0", "--seconds", "2", "--seat", A]) == 0
    saved = json.loads(next(tmp_path.glob("rehearsal_*.json")).read_text(encoding="utf-8"))
    assert {(r["seat"], r["reading"], r["verdict"]) for r in saved["rows"]} == {
        (A, "person", "SHOW IT"), (A, "bar", "SHOW IT"), (A, "belt", "SHOW IT")}  # fmt: skip
    assert "3 of 3 lines are ready" in capsys.readouterr().out


def test_no_app_or_a_wrong_seat_is_explained(feed, capsys):
    assert R.main(["--port", "1"]) == 1
    assert "run_bench.sh" in capsys.readouterr().err
    assert R.main(["--port", str(feed["port"]), "--seat", "X"]) == 1
    assert "There is no seat X" in capsys.readouterr().err
