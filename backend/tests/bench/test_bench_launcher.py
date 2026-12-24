"""scripts/bench.py: the bench config fits the real camera, keeps every safety rule, and refuses a bad seat map."""

from __future__ import annotations

import importlib.util
import json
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


def test_bad_seat_file_is_not_remembered(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path / "bench")
    monkeypatch.setattr(bench, "probe", lambda *a, **k: (1280, 720))
    bad = tmp_path / "seats.json"
    bad.write_text(json.dumps({"width": 4, "height": 3, "seats": {"a": LEFT, "b": RIGHT}}), encoding="utf-8")
    assert bench.main(["--port", "8997", "--no-browser", "--seats", str(bad)]) == 1
    assert "Seat map problem" in capsys.readouterr().err
    assert not (tmp_path / "bench" / "seats.json").exists()
