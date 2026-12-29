"""scripts/bench.py: the bench config fits the real camera, keeps every safety rule, and refuses a bad seat map."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

from app.config import load_ride_config
from app.vision.calibration import CameraCalibration

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))  # bench.py imports the scripts next to it
_spec = importlib.util.spec_from_file_location("ctd_bench", REPO / "scripts" / "bench.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

TEMPLATE = yaml.safe_load(bench.TEMPLATE.read_text(encoding="utf-8"))
LEFT = [[10, 10], [300, 10], [300, 350], [10, 350]]
RIGHT = [[340, 10], [630, 10], [630, 350], [340, 350]]


def cam(cfg):
    return next(c for c in cfg["cameras"] if c["camera_id"] == bench.CAMERA_ID)


@pytest.mark.parametrize("size", [(640, 480), (1280, 720), (1920, 1080), (1552, 1552)])
def test_any_camera_shape_loads_and_fits(tmp_path, size):
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(bench.build_config(TEMPLATE, *size)), encoding="utf-8")
    cfg = load_ride_config(path).config
    calib = CameraCalibration(cfg.camera(bench.CAMERA_ID), *size)
    assert not calib.aspect_mismatch and set(calib.seat_polygons) == set(cfg.seat_ids())


def test_only_the_webcam_geometry_changes():
    out = bench.build_config(TEMPLATE, 1280, 720)
    for key in ("width", "height", "seat_regions", "zones"):
        cam(out)[key] = cam(TEMPLATE)[key]
    assert out == TEMPLATE  # no threshold, gate or policy was touched


def test_seat_map_is_scaled_and_matched():
    drawn = {"width": 640, "height": 360, "seats": {"C1-R1-S1": RIGHT, "C1-R1-S2": LEFT}}
    seats = cam(bench.build_config(TEMPLATE, 1280, 720, drawn))["seat_regions"]
    assert seats["C1-R1-S1"][0] == [680, 20] and seats["C1-R1-S2"][0] == [20, 20]  # the names win
    drawn["seats"] = {"right": RIGHT, "left": LEFT}
    seats = cam(bench.build_config(TEMPLATE, 640, 360, drawn))["seat_regions"]
    assert seats["C1-R1-S1"] == LEFT and seats["C1-R1-S2"] == RIGHT  # unknown names: left to right


@pytest.mark.parametrize(
    ("seat_map", "message"),
    [
        ({"width": 640, "height": 480, "seats": {"a": LEFT, "b": RIGHT}}, "Draw the seats again"),
        ({"width": 640, "height": 360, "seats": {"a": LEFT}}, "needs exactly 2"),
        ({"seats": {"a": LEFT, "b": RIGHT}}, "not a seat map"),
        ({"width": 640, "height": 360, "seats": {"a": [[1, 2]], "b": RIGHT}}, "not a seat map"),
        ([], "not a seat map"),
        ({"width": 640, "height": 360, "seats": {"a": [["x", 1]] * 4, "b": RIGHT}}, "not a seat map"),
        ({"width": 640, "height": 360, "seats": {"a": [[float("nan"), 1]] * 4, "b": RIGHT}}, "not a seat map"),
        ({"width": 10**400, "height": 360, "seats": {"a": LEFT, "b": RIGHT}}, "not a seat map"),
        ({"width": 640, "height": 360, "seats": {"a": [LEFT[0], LEFT[2], LEFT[1], LEFT[3]], "b": RIGHT}}, "cross"),
        ({"width": 640, "height": 360, "seats": {"a": [[5, 5]] * 4, "b": RIGHT}}, "too small"),
        ({"width": 640, "height": 360, "seats": {"a": [[x + 900, y] for x, y in LEFT], "b": RIGHT}}, "outside"),
    ],
)
def test_bad_seat_maps_are_refused_with_a_reason(seat_map, message):
    with pytest.raises(ValueError, match=message):
        bench.build_config(TEMPLATE, 1280, 720, seat_map)


def test_no_camera_gives_help_and_starts_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path / "bench")
    monkeypatch.setattr(bench, "probe", lambda *a, **k: None)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: pytest.fail("the app must not start"))
    assert bench.main(["--port", "8997", "--no-browser"]) == 1
    assert "Privacy & Security > Camera" in capsys.readouterr().err


def test_model_report_says_missing_or_refused(tmp_path, monkeypatch):
    *lines, people, hands = bench.model_report(tmp_path)
    assert all("no model yet" in line for line in lines) and "nobody will be seen" in people and "misses more phones" in hands
    for name in ("yolox_nano.onnx", "pose_landmarker_lite.task"):  # cut off while downloading: as good as not there
        (tmp_path / name).write_bytes(b"x")
    assert bench.model_report(tmp_path)[3:] == [people, hands]
    monkeypatch.setattr("app.vision.model_table.verify", lambda path, spec: None)  # the real files: no warning about them
    for name in ("yolox_nano.onnx", "pose_landmarker_lite.task"):
        (tmp_path / name).write_bytes(b"the real one")
    for name in ("restraint", "belt", "phone"):
        (tmp_path / f"{name}_classifier.onnx").write_bytes(b"not a model")
    lines = bench.model_report(tmp_path)
    assert len(lines) == 3 and all("DID NOT LOAD" in line for line in lines)


@pytest.mark.parametrize("passed", [True, False])
def test_model_report_says_ready_and_whether_it_is_validated(tmp_path, monkeypatch, passed):
    from types import SimpleNamespace

    model = SimpleNamespace(trained=True, gate=SimpleNamespace(passed=passed))
    monkeypatch.setattr("app.vision.restraint.create_restraint_classifier", lambda d: model)
    (tmp_path / "restraint_classifier.onnx").write_bytes(b"x")
    assert bench.model_report(tmp_path)[0].endswith("ready (safety gate passed)" if passed else "ready (not validated yet)")


ASKING = "OpenCV: not authorized to capture video (status 0), requesting...\n"
DENIED = "OpenCV: camera access has been denied. Either run 'tccutil reset Camera' ...\n"


class FakeCamera:
    """Opens like OpenCV on a Mac: each try prints the next message; an empty message means it opened."""

    def __init__(self, *messages):
        self.messages, self.tries = messages, 0

    def __call__(self):
        text = self.messages[min(self.tries, len(self.messages) - 1)]
        self.tries += 1
        os.write(2, text.encode())  # straight to the stream, as OpenCV's C++ code does
        self.opened = not text
        return self

    def isOpened(self):  # noqa: N802 (OpenCV's name)
        return self.opened

    def release(self):
        pass


def test_mac_waits_until_allow_is_clicked(capfd):
    camera = FakeCamera(ASKING, ASKING, "")
    assert bench.open_mac_camera(camera, poll_s=0).isOpened()
    out = capfd.readouterr()
    assert camera.tries == 3 and out.out.count("Click Allow") == 1 and out.err == ""


@pytest.mark.parametrize(
    ("messages", "tries"),
    [((ASKING, DENIED), 2), ((DENIED,), 1), (("OpenCV: out device of bound\n",), 1)],
    ids=["clicked no", "denied before", "no such camera"],
)
def test_mac_stops_at_once_when_waiting_cannot_help(capfd, messages, tries):
    camera = FakeCamera(*messages)
    assert not bench.open_mac_camera(camera, poll_s=0).isOpened()
    assert camera.tries == tries and messages[-1] in capfd.readouterr().err  # the real reason is still shown


def test_mac_gives_up_when_nobody_answers():
    camera = FakeCamera(ASKING)
    assert not bench.open_mac_camera(camera, wait_s=0.05, poll_s=0.01).isOpened()
    assert camera.tries > 1


@pytest.mark.parametrize(
    ("program", "name"),
    [("vscode", "Visual Studio Code (or Cursor)"), ("Apple_Terminal", "Terminal"), ("other", "the app you ran this from")],
)
def test_camera_help_names_the_right_app(monkeypatch, tmp_path, capsys, program, name):
    monkeypatch.setenv("TERM_PROGRAM", program)
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path / "bench")
    monkeypatch.setattr(bench, "probe", lambda *a, **k: None)
    assert bench.main(["--port", "8997", "--no-browser"]) == 1
    assert f"switch on {name}." in capsys.readouterr().err


def test_bad_seat_file_is_not_remembered(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path / "bench")
    monkeypatch.setattr(bench, "probe", lambda *a, **k: (1280, 720))
    bad = tmp_path / "seats.json"
    bad.write_text(json.dumps({"width": 4, "height": 3, "seats": {"a": LEFT, "b": RIGHT}}), encoding="utf-8")
    assert bench.main(["--port", "8997", "--no-browser", "--seats", str(bad)]) == 1
    assert "Seat map problem" in capsys.readouterr().err
    assert not (tmp_path / "bench" / "seats.json").exists()
    assert bench.last_camera() is None  # nothing was shown, so the filming tools have no camera to follow


@pytest.mark.parametrize("text", ["", "null", "[" * 100_000, "{", "x" * 200_000])
def test_a_broken_seat_file_gives_a_sentence_not_a_crash(monkeypatch, tmp_path, capsys, text):
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path / "bench")
    monkeypatch.setattr(bench, "probe", lambda *a, **k: (640, 360))
    bad = tmp_path / "seats.json"
    bad.write_text(text, encoding="utf-8")
    assert bench.main(["--port", "8997", "--no-browser", "--seats", str(bad)]) == 1
    assert "Seat map problem" in capsys.readouterr().err


def test_seats_without_a_name_uses_the_newest_download(tmp_path):
    with pytest.raises(ValueError, match="Click Download seats.json"):
        bench.newest_download(tmp_path)
    for age, name in ((30, "seats.json"), (10, "seats (1).json"), (0, "other.json")):
        (tmp_path / name).write_text("{}")
        os.utime(tmp_path / name, (1_000_000 - age,) * 2)
    assert bench.newest_download(tmp_path).name == "seats (1).json"


def test_another_copy_answering_on_the_port_is_not_ours():
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread
    from types import SimpleNamespace

    class App(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("X-Bench", "ours")
            self.end_headers()

        def log_message(self, *_args):
            pass

    with HTTPServer(("127.0.0.1", 0), App) as web:
        Thread(target=web.serve_forever, daemon=True).start()
        base, running = f"http://127.0.0.1:{web.server_port}", SimpleNamespace(poll=lambda: None)
        assert bench.wait_ready(base, running, "ours", timeout_s=5)
        assert not bench.wait_ready(base, running, "another", timeout_s=0.5)
        web.shutdown()


def test_without_a_built_screen_it_says_what_to_install(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bench, "DASHBOARD", tmp_path / "missing.html")
    monkeypatch.setattr(bench, "node_version", lambda: "")
    monkeypatch.setattr(bench, "probe", lambda *a, **k: pytest.fail("must stop before the camera"))
    assert bench.main(["--port", "8997"]) == 1
    assert "Install Node" in capsys.readouterr().err


def test_every_shell_script_can_be_run():
    """The guides say scripts/setup.sh, which a Mac refuses ("Permission denied") without the run bit."""
    import subprocess

    listed = subprocess.run(["git", "ls-files", "-s", "scripts/*.sh"], cwd=REPO, capture_output=True, text=True)
    if listed.returncode or not listed.stdout:
        pytest.skip("not a git checkout")
    refused = [line.split("\t")[1] for line in listed.stdout.splitlines() if not line.startswith("100755")]
    assert refused == ["scripts/_common.sh"]  # only ever loaded by the others


def test_a_missing_sample_clip_says_which_ones_are_there(monkeypatch, tmp_path, capsys):
    (tmp_path / "synthetic_station.mp4").write_bytes(b"x")
    monkeypatch.setenv("CTD_SAMPLE_DATA_DIR", str(tmp_path))
    assert bench.main(["--port", "8997", "--no-browser", "--sample", "nope"]) == 1
    assert "You have: synthetic_station." in capsys.readouterr().err


@pytest.mark.parametrize(
    ("system", "chip", "version", "lacks"),
    [
        ("Darwin", "arm64", "15.2", False),
        ("Darwin", "arm64", "26.1", False),
        ("Darwin", "arm64", "14.7.1", True),
        ("Darwin", "x86_64", "15.2", True),
        ("Linux", "x86_64", "", False),
    ],
)
def test_setup_knows_which_macs_the_pinned_versions_miss(system, chip, version, lacks):
    import shutil
    import subprocess

    if not shutil.which("bash"):
        pytest.skip("no bash")
    script = f"""
      uname() {{ [[ "$1" == -s ]] && echo {system} || echo {chip}; }}
      sw_vers() {{ echo "{version}"; }}
      REPO="{REPO.as_posix()}"; source "$REPO/scripts/_common.sh"
      mac_lacks_pinned && echo lacks || echo fine"""
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert out.stdout.split()[-1:] == ["lacks" if lacks else "fine"], out.stderr


@pytest.mark.parametrize(("downloaded", "wanted"), [(True, "yolox_s.onnx"), (False, None)])
def test_better_phones_uses_the_large_detector_only_if_it_is_there(monkeypatch, tmp_path, capsys, downloaded, wanted):
    from types import SimpleNamespace

    started = {}

    def popen(_cmd, env, **_kw):
        started.update(env)
        return SimpleNamespace(poll=lambda: 1, stderr=io.BytesIO())  # stops at once: only its settings matter here

    monkeypatch.delenv("CTD_DETECTOR", raising=False)
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    monkeypatch.setattr(bench, "probe", lambda *a, **k: (640, 360))
    monkeypatch.setattr(bench.signal, "signal", lambda *a: None)
    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0 if downloaded else 1))
    monkeypatch.setattr(bench.subprocess, "Popen", popen)
    assert bench.main(["--port", "8997", "--no-browser", "--better-phones"]) == 1
    assert started.get("CTD_DETECTOR") == wanted
    assert started["CTD_CORS_ORIGINS"] == ""  # no other site on this laptop may read the pictures
    assert ("normal one is used" in capsys.readouterr().err) is not downloaded


@pytest.mark.parametrize(
    ("before", "args", "noted"),
    [(None, ["--camera", "2"], 2), (None, [], 0), (None, ["--sample", "synthetic_station"], None),
     (1, [], 1), (1, ["--camera", "0"], 0), (1, ["--sample", "synthetic_station"], 1)],
)  # fmt: skip
def test_a_webcam_start_notes_its_camera_for_the_filming_tools(monkeypatch, tmp_path, capsys, before, args, noted):
    """Without --camera it is the one of last time: the command the screen gives after drawing the seats has no number,
    and seats drawn on camera 1 were put on the picture of camera 0."""
    from types import SimpleNamespace

    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    if before is not None:
        bench.remember_camera(before)
    monkeypatch.setattr(bench, "probe", lambda *a, **k: (640, 360))
    monkeypatch.setattr(bench.signal, "signal", lambda *a: None)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: SimpleNamespace(poll=lambda: 1, stderr=io.BytesIO()))
    assert bench.main(["--port", "8997", "--no-browser", *args]) == 1  # the pretend app stops at once
    assert bench.last_camera() == noted
    assert ("Camera 1, the one you used last" in capsys.readouterr().out) is (before == 1 and not args)


def test_two_demos_do_not_share_their_seats(monkeypatch, tmp_path):
    """The second one overwrote the file before the app of the first one had read it."""
    from types import SimpleNamespace

    used = []

    def popen(_cmd, env, **_kw):
        used.append(Path(env["CTD_RIDE_CONFIG"]))
        return SimpleNamespace(poll=lambda: 1, stderr=io.BytesIO())

    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    monkeypatch.setattr(bench, "probe", lambda *a, **k: (640, 360))
    monkeypatch.setattr(bench.signal, "signal", lambda *a: None)
    monkeypatch.setattr(bench.subprocess, "Popen", popen)
    for port in ("8996", "8997"):
        bench.main(["--port", port, "--no-browser"])
    assert len(set(used)) == 2 and all(p.is_file() for p in used)


@pytest.mark.parametrize("changed", [None, "src/deep/App.tsx", "package-lock.json"])
def test_a_screen_that_is_older_than_its_code_is_named_right_above_the_address(monkeypatch, tmp_path, capsys, changed):
    """Without internet the new screen is not built, and the demo started with the old one as if nothing was wrong."""
    from types import SimpleNamespace

    (tmp_path / "bench").mkdir()
    (tmp_path / "frontend" / "src" / "deep").mkdir(parents=True)
    for name in ("index.html", "src/deep/App.tsx", "package-lock.json"):
        (tmp_path / "frontend" / name).write_text("x")
        os.utime(tmp_path / "frontend" / name, (1000, 1000))
    (tmp_path / "built.html").write_text("x")
    os.utime(tmp_path / "built.html", (2000, 2000))
    if changed:
        os.utime(tmp_path / "frontend" / changed, (3000, 3000))
    monkeypatch.setattr(bench, "REPO", tmp_path)
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path / "bench")
    monkeypatch.setattr(bench, "DASHBOARD", tmp_path / "built.html")
    monkeypatch.setattr(bench, "probe", lambda *a, **k: (640, 360))
    monkeypatch.setattr(bench.signal, "signal", lambda *a: None)
    app = SimpleNamespace(poll=lambda: 0, wait=lambda *a: 0, stderr=io.BytesIO())
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: app)
    monkeypatch.setattr(bench, "wait_ready", lambda *a, **k: True)
    monkeypatch.setattr(bench, "start_video", lambda *a: None)
    pages = []
    monkeypatch.setattr(bench.webbrowser, "open", pages.append)
    assert bench.main(["--port", "8997"]) == bench.main(["--port", "8997"]) == 0
    assert all(p.startswith("http://127.0.0.1:8997/?view=bench&start=") for p in pages) and len(set(pages)) == 2
    assert ("WARNING: The screen is older than its code" in capsys.readouterr().err) is bool(changed)


@pytest.mark.parametrize(
    ("args", "camera", "better_phones"),
    [([], 0, False), (["--camera", "2", "--better-phones"], 2, True), (["--sample", "synthetic_station"], None, None)],
)
def test_a_webcam_start_notes_what_it_runs_with(monkeypatch, tmp_path, args, camera, better_phones):
    """scripts/demo_day.py compares this with what was rehearsed. A recording is not the demo, so it gets no note."""
    from types import SimpleNamespace

    app = SimpleNamespace(poll=lambda: 0, wait=lambda *a: 0, stderr=io.BytesIO())
    seat_map = {"width": 640, "height": 360, "seats": {"a": LEFT, "b": RIGHT}}
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "belt_classifier.onnx").write_bytes(b"model")
    (tmp_path / "seats.json").write_text(json.dumps(seat_map))
    monkeypatch.setenv("CTD_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    monkeypatch.setattr(bench, "probe", lambda *a, **k: (640, 360))
    monkeypatch.setattr(bench.signal, "signal", lambda *a: None)
    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: app)
    monkeypatch.setattr(bench, "wait_ready", lambda *a, **k: True)
    monkeypatch.setattr(bench, "start_video", lambda *a: None)
    assert bench.main(["--port", "8997", "--no-browser", *args]) == 0
    note = tmp_path / "running_8997.json"
    assert note.is_file() is (camera is not None)
    if camera is not None:
        assert json.loads(note.read_text())["setup"] == {
            **bench.setup_now(seat_map), "camera": camera, "better_phones": better_phones}  # fmt: skip


def test_a_window_closed_right_after_the_start_still_stops_the_app(monkeypatch, tmp_path):
    """The app kept running, with the camera, when the window closed before its messages were being read."""
    from types import SimpleNamespace

    calls = []

    def closed(thread):
        raise KeyboardInterrupt

    app = SimpleNamespace(poll=lambda: None, terminate=lambda: calls.append("stopped"), wait=lambda *a: 0, stderr=io.BytesIO())
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    monkeypatch.setattr(bench, "probe", lambda *a, **k: (640, 360))
    monkeypatch.setattr(bench.signal, "signal", lambda *a: None)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: app)
    monkeypatch.setattr(bench.threading.Thread, "start", closed)
    assert bench.main(["--port", "8997", "--no-browser"]) == 0 and calls == ["stopped"]


def test_the_fingerprint_of_the_app_changes_with_its_code_only(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "REPO", tmp_path)
    monkeypatch.setattr(bench, "THE_APP", ("app", "settings.txt"))
    (tmp_path / "app" / "__pycache__").mkdir(parents=True)
    (tmp_path / "app" / "main.py").write_text("a = 1")
    (tmp_path / "settings.txt").write_text("x")
    was = bench.app_fingerprint()
    for name in ("app/.DS_Store", "app/__pycache__/main.pyc", "notes.txt"):  # what a computer adds by itself
        (tmp_path / name).write_text("new")
    assert bench.app_fingerprint() == was
    seen = {was}
    for name, text in (("app/main.py", "a = 2"), ("settings.txt", "y"), ("app/more.py", "")):
        (tmp_path / name).write_text(text)
        seen.add(bench.app_fingerprint())
    (tmp_path / "app" / "more.py").rename(tmp_path / "app" / "other.py")
    assert len(seen | {bench.app_fingerprint()}) == 5


def test_the_fingerprint_of_the_app_covers_real_files():
    assert all((REPO / place).exists() for place in bench.THE_APP)


def test_a_new_limit_for_a_model_counts_as_a_changed_app(monkeypatch, tmp_path):
    """The gate file decides from which score a trained model may say "Bar looks down". After a pull that only changed this
    file, demo_day.py said that nothing had changed since the rehearsal."""
    from app.vision.restraint import GATE_FILE_ENV, gate_file

    monkeypatch.delenv(GATE_FILE_ENV, raising=False)
    place = gate_file().relative_to(REPO)
    gate = tmp_path / place
    gate.parent.mkdir(parents=True)
    gate.write_text('{"threshold": 0.9}')
    monkeypatch.setattr(bench, "REPO", tmp_path)
    was = bench.app_fingerprint()
    gate.write_text('{"threshold": 0.5}')
    assert bench.app_fingerprint() != was


def test_a_seat_map_has_the_same_fingerprint_however_it_is_written():
    one = {"width": 640, "height": 360, "seats": {"a": LEFT, "b": RIGHT}}
    same = json.loads(json.dumps({"seats": {"b": RIGHT, "a": LEFT}, "height": 360, "width": 640}, indent=2))
    assert bench.setup_now(one)["seats"] == bench.setup_now(same)["seats"] != bench.setup_now(None)["seats"]


def test_ctrl_c_during_the_download_is_calm(monkeypatch, tmp_path, capsys):
    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    monkeypatch.setattr(bench, "probe", lambda *a, **k: (640, 360))
    monkeypatch.setattr(bench.subprocess, "run", interrupted)
    assert bench.main(["--port", "8997", "--no-browser", "--better-phones"]) == 1
    assert "Stopped." in capsys.readouterr().err


def test_only_the_known_chatter_is_hidden():
    chatter = [
        b"WARNING: [model_load.cc:462] Sparsity tensors may not yet be fully supported.\n",
        b"INFO: Created TensorFlow Lite XNNPACK delegate for CPU.\n",
        b"INFO: [environment.cc:36] Creating LiteRT environment with options\r\n",
    ]
    real = [
        b"WARNING: [model_load.cc:462] the model file is damaged\n",
        b"ERROR: [environment.cc:36] no memory\n",
        b"Traceback (most recent call last):\n",
        b"caf\xe9 without a line end",
    ]
    out = io.BytesIO()
    bench.pass_on([*chatter, *real[:2], *chatter, *real[2:]], out)
    assert out.getvalue() == b"".join(real)


def test_a_closed_terminal_does_not_stop_the_reading():
    class Closed(io.BytesIO):
        def write(self, _):
            raise BrokenPipeError

    source = io.BytesIO(b"one\ntwo\n")
    bench.pass_on(source, Closed())
    assert source.read() == b""  # all of it was taken in, so the app never waits for a full pipe
