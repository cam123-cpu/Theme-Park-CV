"""Safer imports (task 15, points 4 to 9, 11 and 16): copies, splits, warnings and the printed commands.
Made-up pictures, a fake person detector and a fake pose, in a temporary folder only."""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[3] / "training" / "data"
MODULES = ("common", "import_footage", "undo_import")
SEATS = '{"width": 960, "height": 540, "seats": {"S1": [[75,75],[375,75],[375,375],[75,375]]}}'
META = {"ride": "mock", "day": "2027-01-05", "camera_name": "cam1", "split": "train", "consent_ref": "c-1"}
RIDER = (100.0, 60.0, 350.0, 360.0)


class FakeDetector:
    def detect(self, frame):
        from app.vision.detectors import Detection

        return [Detection("person", 0, 0.9, RIDER)]


class FakePose:
    name = "fake-pose"

    def __init__(self, hands=True):
        self.confidence = 0.9 if hands else 0.1

    def estimate(self, frame, bbox):
        from app.domain.models import Keypoint

        return [Keypoint(name=f"{side}_wrist", x=x, y=250.0, confidence=self.confidence)
                for side, x in (("left", 180.0), ("right", 260.0))]  # fmt: skip


@pytest.fixture
def imp(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DATA))
    for name in MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    mod = importlib.import_module("import_footage")
    mod.C.add_backend_to_path()
    monkeypatch.setattr(mod.C, "REPO", tmp_path)
    monkeypatch.setattr(mod.C, "MANIFEST_DIR", tmp_path)
    yield mod
    for name in MODULES:
        sys.modules.pop(name, None)


@pytest.fixture
def undo(imp):
    return importlib.import_module("undo_import")


@pytest.fixture
def camera(imp, tmp_path):
    (tmp_path / "seats.json").write_text(SEATS)
    return imp.load_camera(tmp_path / "seats.json", None)


@pytest.fixture
def film(imp, tmp_path, monkeypatch):
    """film(name, frames) -> a "video" of one picture a second. The pictures reach the import exactly as they are here:
    a real video file changes them a little, and these tests are about exact copies."""
    films: dict[str, list[np.ndarray]] = {}

    class Capture:
        def __init__(self, path):
            self.frames, self.at = films[path], -1

        def isOpened(self):
            return True

        def get(self, _):
            return 1.0

        def grab(self):
            self.at += 1
            return self.at < len(self.frames)

        def retrieve(self):
            return True, self.frames[self.at].copy()

        def release(self):
            pass

    monkeypatch.setattr(imp.cv2, "VideoCapture", Capture)

    def make(name: str, frames: list[np.ndarray]) -> Path:
        p = tmp_path / name
        p.write_bytes(name.encode())  # another name is another file, so another clip id
        films[str(p)] = frames
        return p

    return make


def picture(seat: int, hands: int = 200) -> np.ndarray:
    """The upper part of the seat has one grey value, the part around the hands another."""
    f = np.full((540, 960, 3), hands, np.uint8)
    f[:110] = seat
    return f


def run(imp, clip, camera, *, hands=True, **kw):
    return imp.import_clip(clip, camera, **{**META, "detector": FakeDetector(), "pose": FakePose(hands), **kw})


def clip_id(imp, path: Path) -> str:
    return imp.C.sha256_bytes(path.read_bytes())[:10]


# --- point 4: which clip holds the copies


def test_it_says_which_clip_holds_the_copies(imp, undo, film, camera, capsys):
    frames = [picture(10 * n, hands=100 + n) for n in range(1, 5)]
    first, second = film("a.mp4", frames[:3]), film("b.mp4", [*frames, frames[3]])
    run(imp, first, camera)
    assert "left out" not in capsys.readouterr().out
    assert len(run(imp, second, camera)["restraint"]) == 1
    out = capsys.readouterr().out
    assert "4 pictures left out: exact copies" in out
    assert f"3 are listed under clip {clip_id(imp, first)} (own:mock:2027-01-05, camera cam1)" in out
    assert "1 are listed under this clip" in out
    # the printed command takes out exactly the pictures that undoing the second clip leaves behind
    assert undo.main(["--clip", str(second), "--yes"]) == 0
    assert {r["clip_id"] for r in imp.C.read_manifest("restraint")} == {clip_id(imp, first)}
    assert undo.main([*re.search(r"undo_import\.py (.+)", out)[1].split(), "--yes"]) == 0
    assert imp.C.read_manifest("restraint") == [] and imp.withdrawn_clips() == {clip_id(imp, first)}


def test_undo_says_that_copies_can_be_listed_under_another_clip(imp, undo, film, camera, capsys):
    first, second = film("a.mp4", [picture(10)]), film("b.mp4", [picture(10)])
    run(imp, first, camera)
    run(imp, second, camera)
    capsys.readouterr()
    assert undo.main(["--clip", str(second), "--yes"]) == 1
    assert "under another clip" in capsys.readouterr().err
    assert undo.main(["--clip", str(second), "--consent-withdrawn", "--yes"]) == 0
    assert "under another clip" in capsys.readouterr().out


# --- point 5: a clip whose pictures are all excluded


@pytest.mark.parametrize("wrong", [{"day": "2027-01-06", "split": "test"}, {"camera_name": "cam2"}])
def test_a_clip_with_only_excluded_pictures_cannot_go_into_another_split(imp, film, camera, wrong):
    clip = film("a.mp4", [picture(10), picture(20)])
    run(imp, clip, camera)
    for task in imp.ALL_TASKS:
        imp.C.write_manifest(task, [{**r, "excluded": "human_excluded"} for r in imp.C.read_manifest(task)])
    with pytest.raises(SystemExit, match="already imported as own:mock:2027-01-05, camera cam1"):
        run(imp, clip, camera, **wrong)
    run(imp, clip, camera)  # the same place again is fine


# --- point 6: one date, one split


def test_one_date_cannot_be_in_two_splits_under_two_ride_names(imp, undo, film, camera):
    run(imp, film("a.mp4", [picture(10)]), camera, ride="mock-seat")
    other = film("b.mp4", [picture(20)])
    with pytest.raises(SystemExit, match="cannot be in two splits") as e:
        run(imp, other, camera, ride="mockseat", split="test")
    run(imp, other, camera, ride="mockseat")  # two rides on one date in one split are fine
    # the command names the ride that is in the lists, not the one that was just typed
    assert undo.main([*str(e.value).split("undo_import.py ")[1].split(), "--yes"]) == 0
    assert {r["ride_id"] for r in imp.C.read_manifest("belt")} == {"mockseat"}


def test_the_date_of_an_internet_picture_does_not_count(imp, film, camera):
    imp.C.write_manifest("phone", [imp.C.make_record(id="web", source="open_images", split="test", capture_day="2027-01-05")])
    run(imp, film("a.mp4", [picture(10)]), camera)


@pytest.mark.parametrize("name", ["Copy of day1_setup01_phone.mp4", "copy of Day1_setup01_phone.mp4", "Copy_of_day1_setup01_phone.mp4"])
def test_a_copied_file_still_belongs_to_its_filming_day(imp, film, camera, name):
    clip = film(name, [picture(10)])
    with pytest.raises(SystemExit, match="belongs to 'train'"):
        run(imp, clip, camera, split="test")
    run(imp, clip, camera)


def test_a_word_that_ends_in_day_is_no_filming_day(imp, film, camera):
    run(imp, film("holiday1_x.mp4", [picture(10)]), camera, split="test")


# --- point 7: a copy must not hide the warning about missing phone pictures


def test_a_copy_of_a_seat_picture_does_not_hide_the_phone_warning(imp, film, camera, capsys):
    run(imp, film("a.mp4", [picture(10), picture(10), picture(20)]), camera, hands=False)
    out = capsys.readouterr().out
    assert "1 pictures left out" in out and "WARNING: NO PHONE (WRIST) CROPS" in out


def test_no_phone_warning_when_the_hands_were_found_but_are_copies(imp, film, camera, capsys):
    run(imp, film("a.mp4", [picture(10), picture(20)]), camera)
    capsys.readouterr()
    assert run(imp, film("b.mp4", [picture(30), picture(40)]), camera)["phone"] == []  # new seats, the same hands
    assert run(imp, film("c.mp4", [picture(10), picture(20)]), camera)["phone"] == []  # the same seats and hands
    assert "NO PHONE" not in capsys.readouterr().out


# --- point 11: exact copies among the phone pictures


def test_an_exact_copy_of_a_phone_picture_is_left_out(imp, film, camera, tmp_path):
    a = film("a.mp4", [picture(10), picture(20), picture(30, hands=90)])
    b = film("b.mp4", [picture(40), picture(50, hands=90), picture(60, hands=120)])
    recs = run(imp, a, camera)
    assert (len(recs["restraint"]), len(recs["phone"])) == (3, 2)
    recs = run(imp, b, camera)
    assert (len(recs["restraint"]), len(recs["phone"])) == (3, 1)  # hands=200 and 90 are listed under a.mp4
    rows = imp.C.read_manifest("phone")
    assert len(rows) == len({r["sha256"] for r in rows}) == 3
    assert len(list((tmp_path / "data/train/phone").rglob("*.png"))) == 3  # no picture that no list names
    run(imp, b, camera)
    assert imp.C.read_manifest("phone") == rows


# --- points 8 and 9: what the import prints


@pytest.fixture
def import_cli(imp, camera, tmp_path, monkeypatch):
    def cli(clip, *extra):
        monkeypatch.setattr(sys, "argv", ["import_footage.py", str(clip), "--seats", str(tmp_path / "seats.json"), "--ride", "mock",
                                          "--day", "2027-01-05", "--camera", "cam1", "--split", "train", "--consent-ref", "c-1",
                                          "--no-phone", *extra])  # fmt: skip
        imp.main()

    return cli


def test_the_last_line_names_the_clip_id_that_undo_takes(imp, undo, film, import_cli, capsys):
    clip = film("a.mp4", [picture(10)])
    import_cli(clip)
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("imported 1 seat crops"))
    printed = re.search(r"clip ([0-9a-f]{10})\b", line)[1]
    assert undo.main(["--clip", printed, "--yes"]) == 0 and imp.C.read_manifest("belt") == []


@pytest.mark.parametrize("platform,python", [("darwin", ".venv/bin/python "), ("win32", ".venv\\Scripts\\python ")])
def test_printed_commands_work_in_a_folder_with_a_space(imp, film, camera, import_cli, monkeypatch, capsys, platform, python):
    monkeypatch.setattr(sys, "executable", "/Users/x/My Projects/.venv/bin/python")
    clip = film("a.mp4", [picture(10)])
    import_cli(clip)
    monkeypatch.setattr(sys, "platform", platform)
    import_cli(clip)
    with pytest.raises(SystemExit) as e:
        run(imp, clip, camera, split="test")
    said = capsys.readouterr().out + str(e.value)
    assert "My Projects" not in said
    assert f"{python}training/label_tool/server.py" in said
    assert f"{python}training/data/undo_import.py --day 2027-01-05 --ride mock" in said


# --- point 16: one date, one way to write it


def test_a_date_written_another_way_is_the_same_day(imp, film, camera):
    recs = run(imp, film("a.mp4", [picture(10)]), camera, day="20270105")
    assert {(r["capture_day"], r["group_id"]) for t in recs.values() for r in t} == {("2027-01-05", "own:mock:2027-01-05")}
    assert "2027-01-05" in recs["belt"][0]["path"]
    for same in ("20270105", "2027-W01-2", "2027-01-05"):
        with pytest.raises(SystemExit, match="two splits"):
            run(imp, film("b.mp4", [picture(20)]), camera, day=same, split="test")
