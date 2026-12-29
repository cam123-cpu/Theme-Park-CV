"""Own-footage importer, phone task: wrist crops cut exactly like the live app, from a FAKE detector and
FAKE pose (no real people, no model files). Everything is written to a temporary folder."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[3] / "training" / "data"
MODULES = ("common", "import_footage", "dedupe_split")
# 1280x720 seats; at the pipeline's 960 px they are S1 = x 75..375, S2 = x 450..750, y 75..375.
SEATS = '{"width": 1280, "height": 720, "seats": {"S1": [[100,100],[500,100],[500,500],[100,500]], "S2": [[600,100],[1000,100],[1000,500],[600,500]]}}'
META = {"ride": "mock", "day": "2027-01-05", "camera_name": "cam1", "split": "train", "consent_ref": "c-1"}
RIDERS = {"S1": (100.0, 60.0, 350.0, 360.0), "S2": (475.0, 60.0, 725.0, 360.0)}  # 960 px frame
WRISTS = {"S1": ((180.0, 250.0), (260.0, 260.0)), "S2": ((560.0, 250.0), (640.0, 260.0))}


def no_hands(frame) -> bool:
    """The fake clip has a white strip at the bottom during second 2: pose finds no hands there."""
    return frame[-5, 5].mean() > 200


class FakeDetector:
    available = True

    def __init__(self, seats=("S1", "S2")):
        self.seats = seats

    def detect(self, frame):
        from app.vision.detectors import Detection

        return [Detection("person", 0, 0.9, RIDERS[s]) for s in self.seats] + [
            Detection("backpack", 24, 0.9, (0, 0, 50, 50))  # not a person: ignored
        ]


class FakePose:
    name = "fake-pose"
    available = True

    def __init__(self, wrist_conf=0.9):
        self.calls = []
        self.wrist_conf = wrist_conf

    def estimate(self, frame, bbox):
        from app.domain.models import Keypoint

        assert frame.shape[1] == 960  # pose sees the same downscaled frame as in the live app
        self.calls.append(tuple(bbox))
        if no_hands(frame):
            return []
        seat = next(s for s, b in RIDERS.items() if b == tuple(bbox))  # the rider's own tight box
        (lx, ly), (rx, ry) = WRISTS[seat]
        return [Keypoint(name="left_wrist", x=lx, y=ly, confidence=self.wrist_conf),
                Keypoint(name="right_wrist", x=rx, y=ry, confidence=self.wrist_conf),
                Keypoint(name="nose", x=lx, y=ly - 150, confidence=0.9)]  # fmt: skip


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
def clip(tmp_path):
    """4 s, 1280x720, 10 fps; left half blue, right half red; a white bottom strip in second 2."""
    p = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
    for i in range(40):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[:, :550], frame[:, 550:] = (255 - i, 0, 0), (0, 0, 255 - i)  # no two frames alike
        if 20 <= i < 30:
            frame[680:] = 255
        w.write(frame)
    w.release()
    return p


@pytest.fixture
def camera(imp, tmp_path):
    p = tmp_path / "seats.json"
    p.write_text(SEATS)
    return imp.load_camera(p, None)


def run(imp, clip, camera, **kw):
    kw = {**META, "detector": FakeDetector(), "pose": FakePose(), **kw}
    return imp.import_clip(clip, camera, **kw)


def test_wrist_crops_match_the_live_app(imp, clip, camera, tmp_path):
    from app.vision.augment import wrist_crop_regions

    recs = run(imp, clip, camera)
    phone = imp.C.read_manifest("phone")
    assert len(recs["restraint"]) == 8  # 4 s x 1 fps x 2 seats
    assert len(phone) == 6  # second 2 has no hands: no wrist crop for either seat
    assert {r["clip_time_s"] for r in phone} == {0.0, 1.0, 3.0}
    # the live app's own function, on the live app's input, gives the same box
    pts = [(0.0, 0.0, 0.0)] * 17
    pts[9], pts[10] = (*WRISTS["S1"][0], 0.9), (*WRISTS["S1"][1], 0.9)
    [(_, box)] = wrist_crop_regions([("S1", RIDERS["S1"], pts)], (960, 540))
    s1 = next(r for r in phone if r["seat_id"] == "S1")
    assert s1["wrist_box"] == [round(v, 1) for v in box]
    img = cv2.imread(str(tmp_path / s1["path"]))
    assert img.shape[:2] == (int(np.ceil(box[3])) - int(box[1]), int(np.ceil(box[2])) - int(box[0]))
    assert img[..., 0].mean() > 200  # S1's hands are on the blue side
    s2 = cv2.imread(str(tmp_path / next(r for r in phone if r["seat_id"] == "S2")["path"]))
    assert s2[..., 2].mean() > 200  # S2's hands are on the red side
    for r in phone:
        assert r["task"] == "phone" and r["label"] is None and r["label_source"] is None
        assert (r["split"], r["group_id"], r["source"]) == ("train", "own:mock:2027-01-05", "own_footage")
        assert r["seat_crop_id"] in {x["id"] for x in recs["restraint"]}
        assert r["seat_crop_id"].endswith(r["seat_id"]) and r["id"] == r["seat_crop_id"] + "_wrist"
        assert imp.C.sha256_bytes((tmp_path / r["path"]).read_bytes()) == r["sha256"]
        assert r["path"].startswith("data/train/phone/own/")


def test_frame_without_hands_gives_no_wrist_crop_but_keeps_seat_crops(imp, clip, camera):
    recs = run(imp, clip, camera, start=2.0, end=2.5)
    assert len(recs["restraint"]) == 2 and recs["phone"] == []
    assert imp.C.read_manifest("phone") == []


def test_low_confidence_wrists_and_empty_seats_give_no_crop(imp, clip, camera):
    assert (
        run(imp, clip, camera, pose=FakePose(wrist_conf=0.3))["phone"] == []
    )  # below wrist_crop_regions' 0.5
    recs = run(imp, clip, camera, detector=FakeDetector(seats=("S2",)))  # nobody in S1
    assert {r["seat_id"] for r in recs["phone"]} == {"S2"}


def test_pose_runs_on_the_seated_riders_own_box(imp, clip, camera):
    pose = FakePose()
    run(imp, clip, camera, pose=pose, end=0.5)
    assert sorted(pose.calls) == sorted(RIDERS.values())


def test_without_pose_no_phone_records(imp, clip, camera):
    recs = imp.import_clip(clip, camera, **META)  # no detector, no pose: bar and belt only
    assert recs["phone"] == [] and len(imp.C.read_manifest("belt")) == 8
    assert imp.C.read_manifest("phone") == []


def test_missing_pose_skips_wrist_crops_and_says_why(imp, monkeypatch):
    import app.vision.pose as pose_mod

    monkeypatch.setattr(
        pose_mod, "create_pose_estimator", lambda: pose_mod.BBoxHeuristicPose("mediapipe is not installed")
    )
    det, pose, why = imp.phone_tools()
    assert (det, pose) == (None, None) and "mediapipe is not installed" in why
    assert imp.phone_tools(no_phone=True) == (None, None, "skipped (--no-phone)")


def test_cli_without_pose_imports_bar_and_belt_and_warns(imp, clip, camera, tmp_path, monkeypatch, capsys):
    import app.vision.pose as pose_mod

    monkeypatch.setattr(
        pose_mod, "create_pose_estimator", lambda: pose_mod.BBoxHeuristicPose("mediapipe is not installed")
    )
    seats = tmp_path / "seats.json"
    monkeypatch.setattr(sys, "argv", ["import_footage.py", str(clip), "--seats", str(seats), "--ride", "mock",
                                      "--day", "2027-01-05", "--camera", "cam1", "--split", "train", "--consent-ref", "c-1"])  # fmt: skip
    imp.main()
    out = capsys.readouterr().out
    assert "WARNING: NO PHONE (WRIST) CROPS" in out and "phone: SKIPPED" in out
    assert len(imp.C.read_manifest("restraint")) == len(imp.C.read_manifest("belt")) == 8
    assert imp.C.read_manifest("phone") == []


def test_reimport_keeps_confirmed_phone_labels(imp, clip, camera):
    run(imp, clip, camera)
    rows = imp.C.read_manifest("phone")
    rows[0].update(label="phone", label_source="human", labeled_at="2027-01-05T10:00:00+00:00")
    rows[1].update(label="unsure", label_source="human")
    imp.C.write_manifest("phone", rows)
    run(imp, clip, camera)
    again = {r["id"]: r for r in imp.C.read_manifest("phone")}
    assert len(again) == 6
    assert (again[rows[0]["id"]]["label"], again[rows[0]["id"]]["label_source"]) == ("phone", "human")
    assert again[rows[0]["id"]]["labeled_at"] == "2027-01-05T10:00:00+00:00"
    assert (again[rows[1]["id"]]["label"], again[rows[1]["id"]]["label_source"]) == ("unsure", "human")
    assert sum(r["label_source"] == "human" for r in again.values()) == 2


def test_excluded_seat_picture_excludes_its_wrist_picture_at_import(imp, clip, camera):
    imp.import_clip(clip, camera, **META)  # bar and belt first, no phone yet
    rows = imp.C.read_manifest("restraint")
    seat = next(r for r in rows if r["seat_id"] == "S1" and r["clip_time_s"] == 1.0)
    seat["excluded"] = "human_excluded"
    imp.C.write_manifest("restraint", rows)
    run(imp, clip, camera)
    excluded = {r["seat_crop_id"]: r["excluded"] for r in imp.C.read_manifest("phone") if "excluded" in r}
    assert excluded == {seat["id"]: "human_excluded"}  # only that seat in that frame


def test_day_cannot_be_in_two_splits_with_phone(imp, clip, camera, tmp_path):
    run(imp, clip, camera)
    for task in ("restraint", "belt"):
        imp.C.write_manifest(task, [])  # only the phone manifest still holds the day
    before = sorted(p.name for p in tmp_path.rglob("*.png"))
    with pytest.raises(SystemExit, match="two splits"):
        run(imp, clip, camera, split="test")
    assert sorted(p.name for p in tmp_path.rglob("*.png")) == before
    assert {r["split"] for r in imp.C.read_manifest("phone")} == {"train"}


def test_dedupe_leaves_own_phone_footage_in_its_split(imp, clip, camera, monkeypatch, tmp_path):
    run(imp, clip, camera, split="val")
    rows = imp.C.read_manifest("phone")
    rows[0]["excluded"] = "human_excluded"
    imp.C.write_manifest("phone", rows)
    dd = importlib.import_module("dedupe_split")
    monkeypatch.setattr(dd, "REPO", tmp_path)
    dd.process("phone", 6, 10)
    dd.process("restraint", 6, 10)
    after = imp.C.read_manifest("phone")
    assert [r["id"] for r in after] == [r["id"] for r in rows]
    assert {r["split"] for r in after} == {"val"}  # an excluded crop too
    assert [r.get("excluded") for r in after] == [r.get("excluded") for r in rows]  # no near-duplicate marks
    assert {r["split"] for r in imp.C.read_manifest("restraint")} == {"val"}
    run(imp, clip, camera, split="val")  # the day can still be imported again into its own split


def test_redrawn_seats_refused_once_a_wrist_picture_is_labelled(imp, clip, camera):
    run(imp, clip, camera)
    rows = imp.C.read_manifest("phone")
    assert all(r["seat_polygon"] for r in rows)
    rows[0].update(label="phone", label_source="human")
    imp.C.write_manifest("phone", rows)
    for task in ("restraint", "belt"):
        imp.C.write_manifest(task, [])  # only the wrist picture holds the person's answer
    moved = camera.model_copy(
        update={
            "seat_regions": {**camera.seat_regions, "S1": [[120, 100], [500, 100], [500, 500], [120, 500]]}
        }
    )
    with pytest.raises(SystemExit, match="drawn differently"):
        run(imp, clip, moved)
    assert imp.C.read_manifest("phone")[0]["label"] == "phone"


def test_a_rider_whose_legs_hang_below_the_seat_gets_a_wrist_crop(imp, clip, camera, monkeypatch, capsys):
    """We draw the seat around the chair. The live app looks at the middle of the person, so the import must too."""
    monkeypatch.setitem(RIDERS, "S1", (100.0, 60.0, 350.0, 500.0))  # feet at 500, the seat ends at 375
    recs = run(imp, clip, camera, end=0.5)
    assert {r["seat_id"] for r in recs["phone"]} == {"S1", "S2"}
    assert "NO PHONE" not in capsys.readouterr().out
    # a ride config camera without `seated_point: body` keeps the live app's other rule: the feet
    feet = run(imp, clip, camera.model_copy(update={"seated_point": "feet"}), start=1.0, end=1.5)
    assert {r["seat_id"] for r in feet["phone"]} == {"S2"}


def test_someone_standing_in_front_of_the_seat_is_not_its_rider(imp, clip, camera, monkeypatch):
    monkeypatch.setitem(RIDERS, "S1", (100.0, 300.0, 350.0, 539.0))  # middle at 419, below the seat
    assert {r["seat_id"] for r in run(imp, clip, camera, end=0.5)["phone"]} == {"S2"}


def test_people_the_live_app_would_not_track_are_ignored(imp, clip, camera):
    from app.vision.detectors import Detection

    class Faint(FakeDetector):
        def detect(self, frame):
            return [Detection("person", 0, 0.2, RIDERS["S1"])]

    assert run(imp, clip, camera, detector=Faint(), end=0.5)["phone"] == []


def test_warns_when_people_were_seen_but_no_phone_picture_was_cut(imp, clip, camera, capsys):
    run(imp, clip, camera, pose=FakePose(wrist_conf=0.3))
    assert "WARNING: NO PHONE (WRIST) CROPS, although people were seen" in capsys.readouterr().out
    run(imp, clip, camera, detector=FakeDetector(seats=()))  # an empty car is no mistake
    assert "WARNING" not in capsys.readouterr().out
