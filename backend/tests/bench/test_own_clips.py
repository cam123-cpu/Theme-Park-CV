"""scripts/run_bench.sh --clip: one of our own clips on the bench screen, with the seats it was filmed with. It must never
look like the live camera, and the webcam's own settings must stay as they are."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
import bench  # noqa: E402

from app.runtime.errors import RuntimeApiError  # noqa: E402
from app.runtime.factories import VideoSourcePolicy  # noqa: E402
from app.vision.overlay import RECORDED_NOTE  # noqa: E402
from app.vision.pipeline import resolve_source  # noqa: E402


def seats(x):
    """A seat map whose left seat starts at x, so that a test can tell the maps apart."""
    box = lambda a, b: [[a, 10], [b, 10], [b, 300], [a, 300]]  # noqa: E731
    return {"width": 640, "height": 360, "seats": {"C1-R1-S1": box(x, 300), "C1-R1-S2": box(330, 630)}}


@pytest.fixture
def clips(tmp_path, monkeypatch):
    """data/footage and data/bench in a temporary place, and an app that notes its settings and stops at once."""
    footage, folder, started = tmp_path / "footage", tmp_path / "bench", {}
    footage.mkdir()
    folder.mkdir()

    def popen(_cmd, env, **_kw):
        started.update(env)
        return SimpleNamespace(poll=lambda: 1, stderr=io.BytesIO())

    monkeypatch.setattr(bench, "FOOTAGE", footage)
    monkeypatch.setattr(bench, "BENCH_DIR", folder)
    monkeypatch.setattr(bench, "probe", lambda *a, **k: (640, 360))
    monkeypatch.setattr(bench.signal, "signal", lambda *a: None)
    monkeypatch.setattr(bench.subprocess, "Popen", popen)
    monkeypatch.delenv("CTD_SAMPLE_DATA_DIR", raising=False)
    return SimpleNamespace(footage=footage, bench=folder, started=started)


def put(clips, name, seat_map=None, owner=None):
    (clips.footage / f"{name}.mp4").write_bytes(b"x")
    if seat_map:
        (clips.footage / f"{owner or name}_seats.json").write_text(json.dumps(seat_map), encoding="utf-8")


def play(*args):
    return bench.main(["--port", "8997", "--no-browser", *args])


def left_edge(clips):
    """Where the left seat starts in the settings the app was started with."""
    cfg = yaml.safe_load(Path(clips.started["CTD_RIDE_CONFIG"]).read_text(encoding="utf-8"))
    cam = next(c for c in cfg["cameras"] if c["camera_id"] == bench.CAMERA_ID)
    return min(x for x, _ in cam["seat_regions"]["C1-R1-S1"])


def test_a_clip_plays_with_the_seats_of_its_filming_setup_and_without_the_webcam(clips, capsys):
    put(clips, "day2_setup01_mixed", seats(40), "day2_setup01")
    (clips.bench / "seats.json").write_text(json.dumps(seats(90)), encoding="utf-8")
    assert play("--clip", "day2_setup01_mixed") == 1  # the pretend app stops at once
    assert left_edge(clips) == 40
    assert clips.started["CTD_SAMPLE_DATA_DIR"] == str(clips.footage) and clips.started["CTD_ALLOW_WEBCAM"] == "0"
    assert clips.started["CTD_PLAIN_PICTURE"] == "1"  # "Seat 1" on the picture, and no technical lines
    out = capsys.readouterr().out
    assert "Seats: day2_setup01_seats.json." in out
    assert "This is a recording" in out and "not shown in public" in out
    assert "Show it to other people only if everyone in it agreed to that." in out
    # the webcam's own seats and camera are for the next live start
    assert json.loads((clips.bench / "seats.json").read_text(encoding="utf-8")) == seats(90)
    assert bench.last_camera() is None


@pytest.mark.parametrize(
    ("files", "edge", "says"),
    [
        (["backup_seats.json", "seats.json"], 40, "Seats: backup_seats.json."),
        (["seats.json"], 90, "seats.json, drawn "),  # the webcam's own map, so its date is right
        ([], 20, "Seats: default left / right halves."),
    ],
)
def test_a_clip_prefers_its_own_seats_then_the_webcams_then_the_default(clips, capsys, files, edge, says):
    put(clips, "backup")
    if "backup_seats.json" in files:
        (clips.footage / "backup_seats.json").write_text(json.dumps(seats(40)), encoding="utf-8")
    if "seats.json" in files:
        (clips.bench / "seats.json").write_text(json.dumps(seats(90)), encoding="utf-8")
    assert play("--clip", "backup") == 1
    said = capsys.readouterr()
    assert left_edge(clips) == edge and says in said.out
    assert ("WARNING: this clip has no seat map of its own" in said.err) == (edge != 40)
    if edge != 40:
        assert "(backup_seats.json next to it)" in said.err


@pytest.mark.parametrize("asked", ["day2_setup01_mixed", "day2_setup01_mixed.mp4", "some/folder/day2_setup01_mixed.mp4"])
def test_a_name_a_file_name_or_a_dragged_file_all_work(clips, asked):
    put(clips, "day2_setup01_mixed")
    assert bench.own_clip(asked) == "day2_setup01_mixed"


def test_a_wrong_name_gets_the_nearest_ones(clips, capsys):
    for name in ("day2_setup01_bar-halfway_belt-on", "day2_setup01_phone", "backup"):
        put(clips, name)
    (clips.footage / "day2_setup01_bar-half.part.mp4").write_bytes(b"x")
    assert play("--clip", "day2_setup01_bar-half_belt-on") == 1
    err = capsys.readouterr().err
    assert "there is no clip called 'day2_setup01_bar-half_belt-on'" in err
    assert "It has 3, for example day2_setup01_bar-halfway_belt-on" in err and ".part" not in err
    assert clips.started == {}


def test_an_empty_folder_and_a_name_the_app_refuses_are_explained(clips, capsys):
    assert play("--clip", "backup") == 1
    assert f"Cannot play that clip: there are no clips in {clips.footage}." in capsys.readouterr().err
    put(clips, "backup (1)")
    assert play("--clip", "backup (1)") == 1
    assert "rename backup (1).mp4 first: only letters, numbers, - and _" in capsys.readouterr().err


def test_a_damaged_clip_says_so(clips, monkeypatch, capsys):
    put(clips, "backup")
    monkeypatch.setattr(bench, "probe", lambda *a, **k: None)
    assert play("--clip", "backup") == 1
    assert "backup.mp4 cannot be played, so the file is damaged" in capsys.readouterr().err


def test_seats_of_another_picture_shape_name_the_way_out(clips, capsys):
    put(clips, "backup", {**seats(40), "height": 480})
    assert play("--clip", "backup") == 1
    err = capsys.readouterr().err
    assert "backup_seats.json" in err and "or name another seat map with --seats" in err
    assert "--reset-seats" not in err  # that is for the webcam's seat map


def test_clip_goes_with_no_sample_and_leaves_the_webcams_seats_alone(clips, capsys):
    put(clips, "backup")
    (clips.bench / "seats.json").write_text(json.dumps(seats(90)), encoding="utf-8")
    with pytest.raises(SystemExit):
        play("--clip", "backup", "--sample", "synthetic_station")
    assert play("--clip", "backup", "--reset-seats") == 1
    assert "--reset-seats does nothing with --clip" in capsys.readouterr().err
    assert (clips.bench / "seats.json").is_file()


def test_the_app_accepts_the_names_of_filming_days(clips, monkeypatch):
    """The launcher hands the folder over in CTD_SAMPLE_DATA_DIR. The app itself must find the clip there."""
    import film_day

    monkeypatch.setenv("CTD_SAMPLE_DATA_DIR", str(clips.footage))
    for shot in (*film_day.SHOTS, "backup"):
        name = shot if shot == "backup" else f"day3_setup10_{shot}"
        put(clips, name)
        assert resolve_source(VideoSourcePolicy().normalize(f"sample:{name}")) == ("file", clips.footage / f"{name}.mp4")


def test_seats_named_on_purpose_need_no_warning(clips, capsys):
    put(clips, "backup")
    other = clips.footage.parent / "mine.json"
    other.write_text(json.dumps(seats(60)), encoding="utf-8")
    assert play("--clip", "backup", "--seats", str(other)) == 1
    assert left_edge(clips) == 60 and "WARNING" not in capsys.readouterr().err


def test_a_demo_with_the_seats_of_one_clip_plays_no_other_clip(clips, monkeypatch):
    """Demo controls can start any clip by its name. It would play with the seats of the first one."""
    put(clips, "backup", seats(40))
    assert play("--clip", "backup") == 1
    monkeypatch.setenv("CTD_ONLY_SAMPLE", clips.started["CTD_ONLY_SAMPLE"])
    policy = VideoSourcePolicy()
    assert policy.normalize("sample:backup") == "sample:backup"
    with pytest.raises(RuntimeApiError) as refused:
        policy.normalize("sample:day2_setup01_mixed")
    assert (refused.value.status, refused.value.code) == (403, "OTHER_CLIP")
    assert "run scripts/run_bench.sh --clip day2_setup01_mixed" in refused.value.message
    monkeypatch.delenv("CTD_ONLY_SAMPLE")
    assert VideoSourcePolicy().normalize("sample:day2_setup01_mixed") == "sample:day2_setup01_mixed"


def test_the_screen_looks_for_the_same_word():
    code = (REPO / "frontend/src/components/bench/readings.ts").read_text(encoding="utf-8")
    assert f'export const RECORDED = "{RECORDED_NOTE}";' in code
