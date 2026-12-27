"""scripts/bench.py: what the launcher says when a start goes wrong tells a beginner what to do next, and a proxy
setting on the computer cannot keep the launcher from its own app."""

from __future__ import annotations

import http.server
import importlib.util
import io
import json
import os
import runpy
import socket
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("ctd_bench_messages", REPO / "scripts" / "bench.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

SEATS = {"width": 640, "height": 360, "seats": {"a": [[10, 10], [300, 10], [300, 350], [10, 350]],
                                               "b": [[340, 10], [630, 10], [630, 350], [340, 350]]}}  # fmt: skip
START = ["--port", "8997", "--no-browser"]
TEMPLATE = yaml.safe_load(bench.TEMPLATE.read_text(encoding="utf-8"))
LEFT = [[10, 10], [300, 10], [300, 350], [10, 350]]
RIGHT = [[340, 10], [630, 10], [630, 350], [340, 350]]


def box(x1, x2, y1=10, y2=350):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


@pytest.fixture
def own_app():
    """A stand-in for the app on this computer: it answers like the real one, with the launcher's token."""

    class Answer(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("X-Bench", "tok")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_POST = do_GET

        def log_message(self, *_a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_a_proxy_setting_does_not_keep_the_launcher_from_its_own_app(own_app):
    # In its own process, so the launcher is loaded with the proxy setting already there (as on such a computer).
    ask = (
        "import sys, types; sys.path.insert(0, sys.argv[1]); import bench; "
        "alive = types.SimpleNamespace(poll=lambda: None); "
        "print(bench.wait_ready(sys.argv[2], alive, 'tok', timeout_s=3), bench.start_video(sys.argv[2], 'sample:x'))"
    )
    nowhere = "http://127.0.0.1:9"  # a proxy that answers nothing
    env = {
        **os.environ,
        "http_proxy": nowhere,
        "HTTP_PROXY": nowhere,
        "all_proxy": nowhere,
        "no_proxy": "",
        "NO_PROXY": "",
    }
    out = subprocess.run(
        [sys.executable, "-c", ask, str(REPO / "scripts"), own_app], env=env, capture_output=True, text=True
    )
    assert out.stdout.split() == ["True", "None"], out.stderr


def listening(port=0):
    s = socket.socket()
    s.bind(("127.0.0.1", port))
    s.listen()
    return s


def test_the_port_it_suggests_is_not_a_busy_one(capsys):
    for _ in range(20):  # find two ports, 10 apart, that this test can hold
        first = listening()
        busy = first.getsockname()[1]
        try:
            second = listening(busy + 10)
            break
        except OSError:
            first.close()
    else:
        pytest.skip("no two free ports 10 apart")
    with first, second:
        assert bench.free_port(busy) == busy + 20
        assert bench.main(["--port", str(busy), "--no-browser"]) == 1
        assert (
            f"Port {busy} is busy. Stop the other copy of the app, or add --port {busy + 20}."
            in capsys.readouterr().err
        )


@pytest.mark.parametrize("busy", [1, 8000, 65500, 65530, 65535])
def test_a_suggested_port_is_always_a_real_other_port(monkeypatch, busy):
    monkeypatch.setattr(bench.socket.socket, "connect_ex", lambda *_a: 0)  # everything is taken
    assert 1 <= bench.free_port(busy) <= 65535 and bench.free_port(busy) != busy


@pytest.mark.parametrize(
    ("number", "tries"),
    [(0, "Try --camera 1."), (1, "Try --camera 0 or --camera 2."), (9, "Try --camera 0.")],
)
def test_the_camera_help_never_suggests_the_camera_that_just_failed(number, tries):
    text = bench.camera_help(number)
    assert text.startswith(f"Could not get a picture from camera {number}.") and text.endswith(
        f"More than one camera? {tries}"
    )


@pytest.mark.parametrize(("args", "asks"), [([], True), (["--sample", "nope"], False)])
def test_only_a_webcam_start_talks_about_camera_access(monkeypatch, tmp_path, capsys, args, asks):
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    monkeypatch.setattr(bench, "probe", lambda *a, **k: None)
    assert bench.main([*START, *args]) == 1
    assert ("camera access" in capsys.readouterr().out) is asks


def stopped_app(monkeypatch, tmp_path, alive=False):
    """Everything up to the app itself is real; the app is a stand-in that has stopped (or hangs)."""
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path / "bench")
    monkeypatch.setattr(bench, "probe", lambda *a, **k: (640, 360))
    monkeypatch.setattr(bench.signal, "signal", lambda *a: None)
    app = SimpleNamespace(poll=lambda: None if alive else 1, stderr=io.BytesIO(), terminate=lambda: None,
                          wait=lambda *_a: 0, kill=lambda: None)  # fmt: skip
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: app)
    monkeypatch.setattr(bench, "wait_ready", lambda *a, **k: False)
    (tmp_path / "bench").mkdir()
    saved = tmp_path / "bench" / "seats.json"
    saved.write_text(json.dumps(SEATS), encoding="utf-8")
    return saved


def test_reset_seats_with_a_sample_clip_keeps_the_webcams_seat_map_and_says_so(monkeypatch, tmp_path, capsys):
    saved = stopped_app(monkeypatch, tmp_path)
    assert bench.main([*START, "--sample", "synthetic_station", "--reset-seats"]) == 1
    assert saved.is_file() and "--reset-seats does nothing with --sample" in capsys.readouterr().err
    assert bench.main([*START, "--reset-seats"]) == 1
    assert not saved.exists()  # with the webcam it forgets the map, as before


@pytest.mark.parametrize(("alive", "says"), [
    (True, "The app did not answer on port 8997 within a minute, so it is stopped now. Run the same command again"),
    (False, "The app did not start. Its error is above."),
])  # fmt: skip
def test_a_start_without_an_answer_says_whether_the_app_stopped_or_hangs(
    monkeypatch, tmp_path, capsys, alive, says
):
    stopped_app(monkeypatch, tmp_path, alive)
    assert bench.main(START) == 1
    assert says in capsys.readouterr().err


@pytest.mark.parametrize("port", ["0", "65536", "99999", "-1", "eighty"])
def test_a_port_that_cannot_exist_is_refused_in_words(capsys, port):
    with pytest.raises(SystemExit):
        bench.main(["--port", port, "--no-browser"])
    err = capsys.readouterr().err
    assert "is not a port. Use a number such as 8010" in err and "Traceback" not in err


def test_a_mac_that_keeps_the_terminal_out_of_downloads_gets_the_switch_to_flip(tmp_path):
    class Locked(type(tmp_path)):
        def iterdir(self):
            raise PermissionError(1, "Operation not permitted", str(self))

    with pytest.raises(ValueError) as told:
        bench.newest_download(Locked(tmp_path))
    text = str(told.value)
    assert "does not let" in text and "Files & Folders, switch on Downloads" in text
    assert "--seats path/to/seats.json" in text and "Errno" not in text


def test_seats_that_cannot_be_found_are_said_in_words(monkeypatch, tmp_path, capsys):
    saved = stopped_app(monkeypatch, tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "nobody"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "nobody"))
    said = []
    for seats in (["--seats"], ["--seats", str(tmp_path / "nope.json")], ["--seats", str(tmp_path)]):
        assert bench.main([*START, *seats]) == 1
        said.append(capsys.readouterr().err.strip())
    assert said[0].startswith(f"Seat map problem: there is no folder {tmp_path / 'nobody' / 'Downloads'}.")
    assert said[1] == f"Seat map problem: there is no file {tmp_path / 'nope.json'}."
    assert said[2] == f"Seat map problem: {tmp_path} is a folder. Name the seats.json file itself."
    assert all(
        "Errno" not in line and str(saved) not in line for line in said
    )  # and never blamed on the saved map


def test_a_seat_map_problem_names_the_file_it_is_about(monkeypatch, tmp_path, capsys):
    stopped_app(monkeypatch, tmp_path)
    bad = tmp_path / "seats (3).json"
    bad.write_text('{"width": 4}', encoding="utf-8")
    assert bench.main([*START, "--seats", str(bad)]) == 1
    assert f"Seat map problem in {bad}: that is not a seat map" in capsys.readouterr().err


@pytest.mark.parametrize(("drawn", "camera", "says"), [
    ((960, 540), (640, 480), "drawn on a 16:9 picture, but this camera gives a 4:3 picture (640x480)"),
    ((640, 480), (1280, 720), "drawn on a 4:3 picture, but this camera gives a 16:9 picture (1280x720)"),
    ((960, 600), (1920, 1080), "drawn on a 16:10 picture, but this camera gives a 16:9 picture (1920x1080)"),
    ((540, 960), (640, 480), "drawn on a 9:16 picture, but this camera gives a 4:3 picture (640x480)"),
    ((1000, 400), (640, 480), "drawn on a 2.50:1 picture, but this camera gives a 4:3 picture (640x480)"),
    # Both within 1% of 16:9, yet too far apart to fit: the name alone would say "16:9 ... 16:9".
    ((17955, 10000), (17601, 10000), "drawn on a 1.7955:1 picture, but this camera gives a 1.7601:1 picture (17601x10000)"),
])  # fmt: skip
def test_a_seat_map_from_another_camera_is_described_by_shape_not_by_the_editors_shrunk_size(
    drawn, camera, says
):
    seat_map = {
        "width": drawn[0],
        "height": drawn[1],
        "seats": {"a": box(1, 100, 1, 100), "b": box(200, 300, 1, 100)},
    }
    with pytest.raises(ValueError) as told:
        bench.build_config(TEMPLATE, *camera, seat_map)
    assert f"the seat map was {says}. Draw the seats again (run with --reset-seats first)" == str(told.value)


def test_a_point_is_inside_a_shape_only_within_its_outline():
    corner = [
        [0, 0],
        [10, 0],
        [10, 4],
        [4, 4],
        [4, 10],
        [0, 10],
    ]  # an L: its box is 10x10, its notch is not part of it
    assert bench.inside((2, 2), corner) and bench.inside((8, 2), corner) and bench.inside((2, 8), corner)
    assert (
        not bench.inside((8, 8), corner)
        and not bench.inside((12, 2), corner)
        and not bench.inside((-1, 5), corner)
    )


@pytest.mark.parametrize(("other", "share"), [
    (box(340, 630), 0.0), (box(184, 474), 0.4), (box(126, 416), 0.6), (box(10, 300), 1.0), (box(100, 150, 100, 150), 1.0),
])  # fmt: skip
def test_overlap_is_the_part_of_the_smaller_seat_that_lies_in_the_other(other, share):
    assert bench.overlap(LEFT, other) == pytest.approx(share, abs=0.03)
    assert bench.overlap(other, LEFT) == pytest.approx(share, abs=0.03)


@pytest.mark.parametrize(("second", "refused"), [
    (LEFT, True),                        # the same box twice: both cards would read one chair
    (box(126, 416), True),               # 60% on top of the other
    (box(100, 150, 100, 150), True),     # a small box inside the other
    (box(184, 474), False),              # 40%: chairs seen at an angle may overlap this much
    (RIGHT, False),
])  # fmt: skip
def test_two_seats_on_the_same_chair_are_refused(second, refused):
    seat_map = {"width": 640, "height": 360, "seats": {"a": LEFT, "b": second}}
    if refused:
        with pytest.raises(
            ValueError, match="two seats cover the same place. Draw one box around each chair"
        ):
            bench.build_config(TEMPLATE, 640, 360, seat_map)
    else:
        assert bench.build_config(TEMPLATE, 640, 360, seat_map)


def test_a_seat_that_bends_around_the_other_without_touching_it_is_allowed():
    bent = [
        [10, 10],
        [630, 10],
        [630, 100],
        [300, 100],
        [300, 350],
        [10, 350],
    ]  # its box holds the other seat; it does not
    assert bench.overlap(bent, box(340, 630, 120, 350)) == 0
    assert bench.build_config(
        TEMPLATE, 640, 360, {"width": 640, "height": 360, "seats": {"a": bent, "b": box(340, 630, 120, 350)}}
    )


def test_the_launcher_refuses_a_downloaded_map_with_both_seats_on_one_chair(monkeypatch, tmp_path, capsys):
    saved = stopped_app(monkeypatch, tmp_path)
    before = saved.read_text(encoding="utf-8")
    twice = tmp_path / "seats.json"
    twice.write_text(json.dumps({**SEATS, "seats": {"a": LEFT, "b": LEFT}}), encoding="utf-8")
    assert bench.main([*START, "--seats", str(twice)]) == 1
    assert (
        f"Seat map problem in {twice}: two seats cover the same place. Draw one box around each chair."
        in capsys.readouterr().err
    )
    assert saved.read_text(encoding="utf-8") == before  # and the map that worked is kept


@pytest.mark.parametrize(("script", "args"), [("bench.py", START), ("record.py", ["day1_setup01_bar-up"])])
def test_ctrl_c_while_the_camera_is_being_opened_ends_without_a_wall_of_code(
    monkeypatch, capsys, script, args
):
    """ "Still waiting for the first picture from the camera ..." is just when a person gives up and presses Ctrl+C."""

    class Waiting:
        def __init__(self, *_a):
            pass

        def isOpened(self):  # noqa: N802
            return True

        def read(self):
            raise KeyboardInterrupt

        def release(self):
            pass

    monkeypatch.setattr("cv2.VideoCapture", Waiting)
    monkeypatch.setattr(sys, "argv", [script, *args])
    monkeypatch.syspath_prepend(str(REPO / "scripts"))  # as when it is started from Terminal
    monkeypatch.delitem(sys.modules, "bench", raising=False)
    with pytest.raises(BaseException) as ended:  # a KeyboardInterrupt would stop the whole test run here
        runpy.run_path(str(REPO / "scripts" / script), run_name="__main__")
    assert ended.type is SystemExit and ended.value.code == 130, repr(ended.value)
    assert capsys.readouterr().err.endswith("\nStopped.\n")
