"""scripts/demo_day.py: it only offers rows that worked in a rehearsal of the very same demo, and names what is to do."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
import bench  # noqa: E402
import demo_day  # noqa: E402
import rehearse as R  # noqa: E402

A, B = "C1-R1-S1", "C1-R1-S2"
MODEL = "restraint_classifier.onnx"
SEATS = {"width": 640, "height": 360, "seats": {A: [[0, 0], [300, 0], [300, 360]], B: [[320, 0], [640, 0], [640, 360]]}}
HOUR = 3600


@pytest.fixture
def day(tmp_path, monkeypatch):
    """A project folder on demo day: a model, a seat map, a built screen, a backup clip. No rehearsal yet."""
    for folder in ("bench", "models", "footage"):
        (tmp_path / folder).mkdir()
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path / "bench")
    monkeypatch.setattr(bench, "FOOTAGE", tmp_path / "footage")
    monkeypatch.setattr(bench, "DASHBOARD", tmp_path / "index.html")
    monkeypatch.setattr(bench, "THE_APP", ("app.py",))
    monkeypatch.setattr(bench, "REPO", tmp_path)
    monkeypatch.setattr(bench, "model_report", lambda: ["  Lap bar: ready (not validated yet)"])
    monkeypatch.setenv("CTD_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("CTD_DB_PATH", str(tmp_path / "ctd.sqlite3"))
    (tmp_path / "models" / MODEL).write_bytes(b"model")
    (tmp_path / "app.py").write_text("app = 1\n")
    (tmp_path / "index.html").write_text("<html>")
    (tmp_path / "bench" / "seats.json").write_text(json.dumps(SEATS))
    backup(tmp_path, 40)
    (tmp_path / "footage" / "backup_seats.json").write_text(json.dumps(SEATS))
    return tmp_path


def backup(day, seconds):
    clip = cv2.VideoWriter(str(day / "footage" / "backup.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 36))
    for _ in range(int(10 * seconds)):
        clip.write(np.zeros((36, 64, 3), np.uint8))
    clip.release()


def rehearsal(day, hours_ago=1.0, verdicts=None, other_seats=(), seats=(A, B), **setup):
    """Saves a result like the one of scripts/rehearse.py. Every row worked, except the ones in verdicts."""
    at = time.localtime(time.time() - hours_ago * HOUR)
    rows = [{"row": n, "do": do, "verdict": (verdicts or {}).get(n, R.SHOW), "because": None} for n, do, _ in R.DEMO_ROWS]
    setup = {**bench.setup_now(SEATS), "camera": 0, "better_phones": False, **setup}
    saved = {"setup": setup, "demo_rows": rows, "seats_judged": list(seats), "seats_not_judged": list(other_seats)}
    (day / "bench" / f"rehearsal_{time.strftime('%Y%m%d_%H%M%S', at)}.json").write_text(json.dumps(saved))
    return setup


def check(capsys):
    code = demo_day.main()
    out = capsys.readouterr().out
    todo = [line.split("TO DO", 1)[1].strip() for line in out.splitlines() if line.startswith("  TO DO")]
    assert code == (1 if todo else 0)
    return out, todo


def test_the_start_command_names_the_camera_also_when_another_one_was_tried_since(day, capsys):
    """Without a number the demo takes the camera of last time, so the command opened the wrong one."""
    rehearsal(day, camera=0)
    bench.remember_camera(1)
    assert "Start it as you rehearsed it: scripts/run_bench.sh --camera 0\n" in check(capsys)[0]


def test_everything_rehearsed_and_nothing_changed(day, capsys, monkeypatch):
    monkeypatch.setattr(demo_day, "large_detector_ready", lambda: True)
    rehearsal(day, camera=2, better_phones=True)
    before = {p: p.read_bytes() for p in day.rglob("*") if p.is_file()}
    out, todo = check(capsys)
    assert todo == [] and "Nothing left to do here." in out
    assert "to show: 1, 2, 3, 4, 5, 6, 7, 8, 9\n" in out and "leave out" not in out and "careful" not in out
    assert "scripts/run_bench.sh --camera 2 --better-phones\n" in out  # started as it was rehearsed
    assert "Backup clip: 40 seconds" in out
    assert before == {p: p.read_bytes() for p in day.rglob("*") if p.is_file()}  # it only looks


def test_without_a_rehearsal_no_row_is_offered(day, capsys):
    out, todo = check(capsys)
    assert len(todo) == 1 and "You have not rehearsed yet" in todo[0] and "to show" not in out


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda day: (day / "models" / MODEL).write_bytes(b"a newer model"), "the trained models"),
        (lambda day: (day / "models" / "belt_classifier.onnx").write_bytes(b"one more"), "the trained models"),
        (lambda day: (day / "bench" / "seats.json").unlink(), "the seat map"),
        (lambda day: (day / "bench" / "seats.json").write_text(json.dumps({**SEATS, "width": 641})), "the seat map"),
        (lambda day: (day / "app.py").write_text("app = 2\n"), "the app itself"),
    ],
)
def test_what_changed_since_the_rehearsal_is_named_and_no_row_is_offered(day, capsys, change, words):
    rehearsal(day)
    change(day)
    out, todo = check(capsys)
    assert len(todo) == 1 and f": {words}. Restart the demo and rehearse again" in todo[0] and "to show" not in out


def test_a_rehearsal_of_another_day_does_not_count(day, capsys):
    rehearsal(day, hours_ago=9)  # this morning
    assert check(capsys)[1] == []
    for path in (day / "bench").glob("rehearsal_*"):
        path.unlink()
    rehearsal(day, hours_ago=15)  # yesterday evening. The file itself is new, as after copying the project
    out, todo = check(capsys)
    assert len(todo) == 1 and "Your last rehearsal was on" in todo[0] and "to show" not in out


def test_the_newest_verdict_of_each_row_counts(day, capsys):
    rehearsal(day, 5, {2: R.DO_NOT, 4: R.NO_MODEL_YET})
    rehearsal(day, 3, {3: R.AGAIN})
    rehearsal(day, 1, {4: R.DO_NOT, **{n: R.NOT_DONE for n in (2, 5, 6, 7, 8, 9)}})  # only rows 3 and 4 once more
    out, todo = check(capsys)
    assert todo == [] and "to show: 1, 2, 3, 5, 6, 7, 8, 9\n" in out
    assert "leave out 4  Bar down: DO NOT SHOW" in out and out.count("leave out") == 1
    assert "careful with 2" in out and out.count("careful") == 1  # it failed five hours ago


def test_a_rehearsal_with_other_models_does_not_lend_its_verdicts(day, capsys):
    rehearsal(day, 3, models={MODEL: "another"})
    rehearsal(day, 2, seats=[A], other_seats=[B])
    rehearsal(day, 1, {5: R.NOT_DONE})
    out, _ = check(capsys)
    assert "leave out 5  Belt off, then on: NOT REHEARSED" in out


def test_a_rehearsal_in_which_nothing_worked_is_not_ready(day, capsys):
    rehearsal(day, 1, {n: R.DO_NOT for n in range(2, 10)})
    out, todo = check(capsys)
    assert len(todo) == 1 and "No row worked" in todo[0] and "to show: 1\n" in out


def test_a_rehearsal_from_before_a_new_row_never_counts_for_that_row(day, capsys):
    """Row 6 was the phone until the jacket row came in. A phone that worked says nothing about a jacket."""
    rehearsal(day)
    path = next((day / "bench").glob("rehearsal_*.json"))
    saved = json.loads(path.read_text())
    old = [r for r in saved["demo_rows"] if r["do"] != "Lay a jacket over the lap"]
    saved["demo_rows"] = [{**r, "row": n} for n, r in enumerate(old, 2)]  # the numbers of then: phone 6, cover 7, uncover 8
    path.write_text(json.dumps(saved))
    out = check(capsys)[0]
    assert "to show: 1, 2, 3, 4, 5, 7, 8, 9\n" in out
    assert "  leave out 6  Lay a jacket over the lap: NOT REHEARSED" in out


def test_one_rehearsed_chair_says_which_one_to_leave_empty(day, capsys):
    rehearsal(day, seats=[A], other_seats=[B])
    assert f"Only {A} was rehearsed. Leave {B} empty." in check(capsys)[0]


def test_a_rehearsal_that_does_not_know_what_it_ran_does_not_count(day, capsys):
    rehearsal(day)
    path = next((day / "bench").glob("rehearsal_*"))
    path.write_text(json.dumps({**json.loads(path.read_text()), "setup": None}))
    assert "was not started with scripts/run_bench.sh" in check(capsys)[1][0]


@pytest.mark.parametrize("text", ["", "{", "[]", "null", '{"demo_rows": []}', '{"setup": {}, "demo_rows": [1]}'])
def test_a_damaged_result_is_passed_over(day, capsys, text):
    rehearsal(day, 2)
    (day / "bench" / f"rehearsal_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(text)
    (day / "bench" / "rehearsal_copy.json").write_text("{}")
    assert check(capsys)[1] == []


def test_a_seat_map_that_cannot_be_read_is_named(day, capsys):
    rehearsal(day)
    (day / "bench" / "seats.json").write_text("{")
    _, todo = check(capsys)
    assert "The saved seat map cannot be used" in todo[0] and "the seat map" in todo[1]


def test_the_other_things_to_do(day, capsys, monkeypatch):
    rehearsal(day)
    (day / "index.html").unlink()
    (day / "footage" / "backup.mp4").unlink()
    monkeypatch.setattr(bench, "model_report", lambda: ["  Belt: belt_classifier.onnx IS THERE BUT DID NOT LOAD. Why"])
    _, todo = check(capsys)
    assert [any(word in t for t in todo) for word in ("screen is not built", "no backup clip", "DID NOT LOAD")] == [True] * 3
    (day / "footage" / "backup.mp4").write_bytes(b"not a clip")
    assert any("cannot be played" in t for t in check(capsys)[1])


def test_little_disk_space_is_something_to_do(day, capsys, monkeypatch):
    rehearsal(day)
    asked = []
    usage = lambda free: lambda folder: asked.append(Path(folder)) or shutil._ntuple_diskusage(10**12, 0, free)  # noqa: E731
    monkeypatch.setattr(bench.shutil, "disk_usage", usage(80 * 10**9))
    assert demo_day.main() == 0
    assert "OK     80.0 GB of disk space left." in capsys.readouterr().out
    monkeypatch.setattr(bench.shutil, "disk_usage", usage(int(1.2 * 10**9)))
    assert demo_day.main() == 1
    assert "TO DO  Only 1.2 GB of disk space left. When the disk is full the demo stops checking" in capsys.readouterr().out
    # The disk of the event log counts, and that folder may not exist yet.
    monkeypatch.setenv("CTD_DB_PATH", str(day / "not" / "there" / "ctd.sqlite3"))
    bench.disk_space()
    assert set(asked) == {day}


def test_a_backup_clip_without_its_own_seats_is_filmed_again(day, capsys):
    rehearsal(day)
    (day / "footage" / "backup_seats.json").unlink()
    (todo,) = check(capsys)[1]
    assert "The backup clip has no seats of its own" in todo and "scripts/record.py backup --seconds 90" in todo


@pytest.mark.parametrize(("spoil", "words"), [
    (lambda day: (day / "footage" / "backup_seats.json").write_text("{ cut o"), "seats of the backup clip cannot be used"),
    (lambda day: (day / "footage" / "backup_seats.json").write_text(json.dumps({**SEATS, "width": 1000})), "cannot be used"),
    (lambda day: backup(day, 0.1), "only 0 seconds long"),
])  # fmt: skip
def test_a_backup_clip_that_would_not_work_is_filmed_again(day, capsys, spoil, words):
    """It said OK, and the clip would have stopped with an error just when the webcam had failed."""
    rehearsal(day)
    spoil(day)
    (todo,) = check(capsys)[1]
    assert words in todo and "scripts/record.py backup --seconds 90" in todo


def test_an_app_that_died_in_the_newest_rehearsal_is_something_to_do(day, capsys):
    rehearsal(day)
    (path,) = (day / "bench").glob("rehearsal_*.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), "lost_app": True}))
    (todo,) = check(capsys)[1]
    assert "The app stopped, or could not be reached, during that rehearsal" in todo


def test_a_missing_large_detector_is_only_a_problem_when_it_was_rehearsed(day, capsys):
    rehearsal(day, 2)
    assert check(capsys)[1] == []
    rehearsal(day, 1, better_phones=True)
    (todo,) = check(capsys)[1]
    assert "rehearsed with --better-phones, but its model file is missing or damaged" in todo


def test_an_old_or_changed_screen_is_named(day, capsys):
    """When a build fails, the demo goes on with the old screen."""
    code = day / "frontend" / "src" / "App.tsx"
    code.parent.mkdir(parents=True)
    code.write_text("new")
    rehearsal(day)
    os.utime(day / "index.html", (1, 1))
    (todo,) = check(capsys)[1]
    assert "The screen is older than its code" in todo
    os.utime(day / "index.html")
    assert check(capsys)[1] == []


def test_the_built_screen_is_part_of_what_was_rehearsed(day, monkeypatch):
    monkeypatch.undo()
    assert "frontend/dist" in bench.THE_APP


def test_the_launcher_really_uses_the_words_that_are_looked_for(tmp_path):
    (tmp_path / MODEL).write_bytes(b"not a model")
    report = bench.model_report(tmp_path)
    assert sum("DID NOT LOAD" in line for line in report) == 1
    assert sum("MODEL MISSING" in line for line in report) == 2  # the people finder and the hand finder


@pytest.fixture
def app():
    """A program that answers on a port like the app does, with the token of its start."""

    class App(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("X-Bench", "ours")
            self.end_headers()

        def log_message(self, *_args):
            pass

    with HTTPServer(("127.0.0.1", 0), App) as web:
        Thread(target=web.serve_forever, daemon=True).start()
        yield web.server_port
        web.shutdown()


def test_a_running_demo_that_was_started_differently_is_named(day, capsys, app):
    setup = rehearsal(day)
    bench.note_start(app, "ours", setup)
    assert check(capsys)[1] == []  # it runs exactly what was rehearsed
    bench.note_start(app, "ours", {**setup, "camera": 1, "better_phones": True})
    _, todo = check(capsys)
    assert len(todo) == 1 and f"(port {app}) was started differently: the camera number, --better-phones." in todo[0]
    bench.note_start(app, "an older start", {**setup, "camera": 1})  # another program has that port now
    assert bench.started_with(app) is None and check(capsys)[1] == []


def test_it_runs_from_any_folder(tmp_path):
    ran = subprocess.run([sys.executable, str(REPO / "scripts" / "demo_day.py")], cwd=tmp_path, capture_output=True, text=True)
    assert "Is the demo ready?" in ran.stdout and ran.stderr == ""
