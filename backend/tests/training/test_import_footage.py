"""Own-footage importer (training/data/import_footage.py): geometry, split leaks, human confirmation."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[3] / "training" / "data"
SEATS = '{"width": 1280, "height": 720, "seats": {"S1": [[100,100],[500,100],[500,500],[100,500]], "S2": [[600,100],[1000,100],[1000,500],[600,500]]}}'
META = {"ride": "mock", "day": "2027-01-05", "camera_name": "cam1", "split": "train", "consent_ref": "c-1"}


@pytest.fixture
def imp(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DATA))
    for name in ("common", "import_footage", "dedupe_split"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    mod = importlib.import_module("import_footage")
    monkeypatch.setattr(mod.C, "REPO", tmp_path)
    monkeypatch.setattr(mod.C, "MANIFEST_DIR", tmp_path)
    yield mod
    for name in ("common", "import_footage", "dedupe_split"):
        sys.modules.pop(name, None)


@pytest.fixture
def clip(tmp_path):
    """4 s, 1280x720, 10 fps; left half blue, right half red."""
    p = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, :550], frame[:, 550:] = (255, 0, 0), (0, 0, 255)
    for _ in range(40):
        w.write(frame)
    w.release()
    return p


@pytest.fixture
def camera(imp, tmp_path):
    p = tmp_path / "seats.json"
    p.write_text(SEATS)
    return imp.load_camera(p, None)


def test_crops_match_runtime_geometry(imp, clip, camera, tmp_path):
    recs = imp.import_clip(clip, camera, **META)["restraint"]
    assert len(recs) == 8  # 4 s x 1 fps x 2 seats
    s1 = cv2.imread(str(tmp_path / recs[0]["path"]))
    s2 = cv2.imread(str(tmp_path / recs[1]["path"]))
    assert s1.shape[:2] == (300, 300)  # 400 px at 1280 wide -> 300 px at the pipeline's 960
    assert s1[..., 0].mean() > 200 and s2[..., 2].mean() > 200  # the right seat got the right picture


def test_day_cannot_be_in_two_splits(imp, clip, camera):
    imp.import_clip(clip, camera, **META)
    with pytest.raises(SystemExit, match="two splits"):
        imp.import_clip(clip, camera, **{**META, "split": "test", "camera_name": "cam2"})
    other = clip.with_name("other_day.mp4")
    other.write_bytes(clip.read_bytes() + b"\0")  # another video file
    imp.import_clip(other, camera, **{**META, "split": "test", "day": "2027-01-06"})


@pytest.mark.parametrize("wrong", [{"day": "2027-01-06"}, {"day": "2027-01-06", "split": "test"}, {"ride": "other"}, {"camera_name": "cam2"}])
def test_same_video_under_another_name_is_refused(imp, clip, camera, tmp_path, wrong):
    imp.import_clip(clip, camera, **META)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit, match="already imported as own:mock:2027-01-05, camera cam1"):
        imp.import_clip(clip, camera, **{**META, **wrong})
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before  # nothing was written
    imp.import_clip(clip, camera, **META)  # the same name again is still fine


def test_staged_label_is_only_a_suggestion_and_human_label_survives_reimport(imp, clip, camera):
    recs = imp.import_clip(clip, camera, state="OPEN", **META)["restraint"]
    assert {r["label_source"] for r in recs} == {"staged"}
    rows = imp.C.read_manifest("restraint")
    rows[0].update(label="PARTIAL", label_source="human")
    imp.C.write_manifest("restraint", rows)
    imp.import_clip(clip, camera, state="OPEN", **META)
    again = imp.C.read_manifest("restraint")
    assert len(again) == 8
    assert (again[0]["label"], again[0]["label_source"]) == ("PARTIAL", "human")


def trainable(rows):
    """The rule in docs/team/CONTRACTS.md, section 1."""
    return [r for r in rows if "excluded" not in r and r["label"] not in (None, "", "unsure")
            and r["label_source"] in ("human", "ai_assisted", "open_images_bbox")]  # fmt: skip


def test_belt_manifest_lists_the_same_crops_with_its_own_labels(imp, clip, camera, tmp_path):
    imp.import_clip(clip, camera, state="LOCKED", belt_state="UNBUCKLED", **META)
    bar, belt = imp.C.read_manifest("restraint"), imp.C.read_manifest("belt")
    assert len(belt) == 8 and {r["task"] for r in belt} == {"belt"}
    same = ("id", "path", "sha256", "split", "group_id", "seat_id")
    assert [[r[k] for k in same] for r in belt] == [[r[k] for k in same] for r in bar]
    assert {r["label"] for r in bar} == {"LOCKED"} and {r["label"] for r in belt} == {"UNBUCKLED"}
    for r in belt:
        assert imp.C.sha256_bytes((tmp_path / r["path"]).read_bytes()) == r["sha256"]
    assert set(imp.BELT_STATES) < set(imp.C.BELT_LABELS)


def test_belt_suggestion_is_not_trainable_until_confirmed(imp, clip, camera):
    imp.import_clip(clip, camera, belt_state="BUCKLED", **META)
    rows = imp.C.read_manifest("belt")
    assert {r["label_source"] for r in rows} == {"staged"} and trainable(rows) == []
    rows[0].update(label="UNBUCKLED", label_source="human")
    imp.C.write_manifest("belt", rows)
    imp.import_clip(clip, camera, belt_state="BUCKLED", **META)  # importing again keeps the person's answer
    again = imp.C.read_manifest("belt")
    assert len(again) == 8
    assert [(r["id"], r["label"]) for r in trainable(again)] == [(rows[0]["id"], "UNBUCKLED")]


def test_second_pass_for_belts_keeps_bar_suggestions(imp, clip, camera):
    imp.import_clip(clip, camera, state="OPEN", **META)
    assert {r["label"] for r in imp.C.read_manifest("belt")} == {None}
    imp.import_clip(clip, camera, belt_state="BUCKLED", **META)
    assert {(r["label"], r["label_source"]) for r in imp.C.read_manifest("restraint")} == {("OPEN", "staged")}
    assert {(r["label"], r["label_source"]) for r in imp.C.read_manifest("belt")} == {("BUCKLED", "staged")}


@pytest.mark.parametrize("task", ["restraint", "belt"])
@pytest.mark.parametrize("decision", [{"label": "unsure", "label_source": "human"}, {"excluded": "human_excluded"}])
def test_redrawn_seats_cannot_move_an_answer_to_another_picture(imp, clip, camera, tmp_path, task, decision):
    swapped = {"S1": camera.seat_regions["S2"], "S2": camera.seat_regions["S1"]}
    moved = camera.model_copy(update={"seat_regions": swapped})
    imp.import_clip(clip, camera, **META)
    imp.import_clip(clip, moved, **META)  # nobody has decided anything yet, so redrawing is fine
    rows = imp.C.read_manifest(task)
    rows[-1].update(decision)
    imp.C.write_manifest(task, rows)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.png")}
    with pytest.raises(SystemExit, match="drawn differently"):
        imp.import_clip(clip, camera, **META)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*.png")} == before  # refused before any picture changed
    imp.import_clip(clip, moved, **META)  # the same seats still work


@pytest.mark.parametrize("task", ["restraint", "belt", "phone"])
def test_split_is_checked_in_every_manifest(imp, clip, camera, tmp_path, task):
    row = imp.C.make_record(id="x", task=task, split="train", group_id="own:mock:2027-01-05")
    imp.C.write_manifest(task, [row])
    with pytest.raises(SystemExit, match="two splits"):
        imp.import_clip(clip, camera, **{**META, "split": "test"})
    assert not (tmp_path / "data").exists()  # refused before anything was written


def test_dedupe_keeps_own_footage_split(imp, clip, camera, monkeypatch, tmp_path):
    imp.import_clip(clip, camera, **{**META, "split": "test"})
    dd = importlib.import_module("dedupe_split")
    monkeypatch.setattr(dd, "REPO", tmp_path)
    dd.process("restraint", 6, 10)
    rows = imp.C.read_manifest("restraint")
    assert {r["split"] for r in rows} == {"test"} and not any(r.get("excluded") for r in rows)


@pytest.mark.parametrize("bad", [{"ride": "../x"}, {"consent_ref": "Jane Doe"}, {"day": "tomorrow"}, {"fps": 30.0}])
def test_bad_metadata_refused(imp, clip, camera, bad):
    with pytest.raises((SystemExit, ValueError)):
        imp.import_clip(clip, camera, **{**META, **bad})


def test_wrong_aspect_ratio_refused(imp, clip, camera):
    camera = camera.model_copy(update={"height": 960})
    with pytest.raises(SystemExit, match="aspect"):
        imp.import_clip(clip, camera, **META)
