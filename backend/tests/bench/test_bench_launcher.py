"""scripts/bench.py: the bench config fits the real camera, keeps every safety rule, and refuses a bad seat map."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest
import yaml

from app.config import load_ride_config
from app.vision.calibration import CameraCalibration

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("ctd_bench", REPO / "scripts" / "bench.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

TEMPLATE = yaml.safe_load(bench.TEMPLATE.read_text(encoding="utf-8"))
LEFT = [[10, 10], [300, 10], [300, 400], [10, 400]]
RIGHT = [[340, 10], [630, 10], [630, 400], [340, 400]]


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


def test_model_report_says_missing_or_refused(tmp_path):
    assert all("no model yet" in line for line in bench.model_report(tmp_path))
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
