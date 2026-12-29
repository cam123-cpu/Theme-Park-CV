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
    for i in range(40):  # a little darker every frame: no two pictures are exact copies
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[:, :550], frame[:, 550:] = (255 - i, 0, 0), (0, 0, 255 - i)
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


def test_an_exact_copy_of_a_listed_picture_is_left_out(imp, clip, camera, capsys):
    """A camera that stood still gives the same picture twice; Cam's training refuses such a list."""
    still = clip.with_name("still.mp4")
    w = cv2.VideoWriter(str(still), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
    for _ in range(40):
        w.write(np.zeros((720, 1280, 3), np.uint8))
    w.release()
    recs = imp.import_clip(still, camera, **META)
    for task in ("restraint", "belt"):
        rows = imp.C.read_manifest(task)
        assert len({r["sha256"] for r in rows}) == len(rows) == len(recs[task]) == 1
    assert "7 pictures left out: exact copies" in capsys.readouterr().out
    imp.import_clip(still, camera, **META)  # again: the listed one stays, nothing is added
    assert len(imp.C.read_manifest("restraint")) == 1


def test_a_copy_of_an_excluded_picture_does_not_come_back(imp, clip, camera):
    imp.import_clip(clip, camera, **META)
    rows = imp.C.read_manifest("restraint")
    gone = rows[0]
    gone.update(excluded="human_excluded", id="another_clip", clip_id="0000000000")
    imp.C.write_manifest("restraint", [gone])
    imp.C.write_manifest("belt", [])
    imp.import_clip(clip.rename(clip.with_name("again.mp4")), camera, **META)
    live = [r for t in ("restraint", "belt") for r in imp.C.read_manifest(t) if "excluded" not in r]
    assert live and gone["sha256"] not in {r["sha256"] for r in live}


# --- undo_import.py


@pytest.fixture
def undo(imp, monkeypatch):
    monkeypatch.delitem(sys.modules, "undo_import", raising=False)
    yield importlib.import_module("undo_import")
    sys.modules.pop("undo_import", None)


@pytest.fixture
def two_days(imp, clip, camera):
    imp.import_clip(clip, camera, **META)
    other = clip.with_name("other_day.mp4")
    w = cv2.VideoWriter(str(other), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
    for i in range(20):
        w.write(np.full((720, 1280, 3), 60 + 3 * i, np.uint8))
    w.release()
    imp.import_clip(other, camera, **{**META, "day": "2027-01-06", "split": "val"})
    same = dict(split="train", ride_id="mock", capture_day="2027-01-05",
                clip_id=imp.C.sha256_bytes(clip.read_bytes())[:10])  # fmt: skip
    web = imp.C.make_record(id="web", task="phone", source="open_images", **same)
    own = imp.C.make_record(id="w", task="phone", source="own_footage", **same)
    imp.C.write_manifest("phone", [own, web])
    return clip


@pytest.mark.parametrize("how", ["day", "clip id", "clip file"])
def test_undo_takes_one_day_or_clip_out_of_all_three_lists(imp, undo, two_days, camera, capsys, how):
    clip_id = imp.C.sha256_bytes(two_days.read_bytes())[:10]
    stray = imp.C.REPO / f"data/train/phone/own/mock_2027-01-05/own_mock_2027-01-05_cam1_{clip_id}_f000099_S1_wrist.png"
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b"x")
    args = {"day": ["--day", "2027-01-05"], "clip id": ["--clip", clip_id], "clip file": ["--clip", str(two_days)]}
    assert undo.main([*args[how], "--yes"]) == 0
    for task in ("restraint", "belt"):
        assert {r["capture_day"] for r in imp.C.read_manifest(task)} == {"2027-01-06"}
    assert [r["id"] for r in imp.C.read_manifest("phone")] == ["web"]  # public pictures are never touched
    # the pictures cut from it are gone, also one that no list named any more; the other day's and the video stay
    left = list((imp.C.REPO / "data").rglob("*.png"))
    assert left and all("2027-01-06" in p.name for p in left) and two_days.is_file()
    imp.import_clip(two_days, camera, **{**META, "split": "test"})  # and now the right split is accepted


def test_undo_asks_first_and_shows_what_a_person_did(imp, undo, two_days, monkeypatch, capsys):
    rows = imp.C.read_manifest("restraint")
    rows[0].update(label="OPEN", label_source="human")
    rows[1]["excluded"] = "human_excluded"
    imp.C.write_manifest("restraint", rows)
    before = {t: imp.C.read_manifest(t) for t in undo.TASKS}
    monkeypatch.setattr("builtins.input", lambda _: "no")
    pngs = sorted(imp.C.REPO.rglob("*.png"))
    assert undo.main(["--day", "2027-01-05"]) == 1
    assert sorted(imp.C.REPO.rglob("*.png")) == pngs
    out = capsys.readouterr().out
    assert "restraint: 8 pictures, 1 of them labelled by a person" in out
    assert "exclude them again" in out and f"seat {rows[1]['seat_id']} (human_excluded)" in out
    assert {t: imp.C.read_manifest(t) for t in undo.TASKS} == before


def test_undo_refuses_a_day_with_two_rides_and_a_day_that_is_not_there(imp, undo, two_days, capsys):
    rows = imp.C.read_manifest("belt")
    rows[0]["ride_id"] = "other"
    imp.C.write_manifest("belt", rows)
    before = imp.C.read_manifest("belt")
    assert undo.main(["--day", "2027-01-05", "--yes"]) == 1 and "--ride" in capsys.readouterr().err
    assert undo.main(["--day", "2030-01-01", "--yes"]) == 1 and "Nothing found" in capsys.readouterr().err
    assert imp.C.read_manifest("belt") == before
    assert undo.main(["--day", "2027-01-05", "--ride", "other", "--yes"]) == 0
    assert len(imp.C.read_manifest("belt")) == len(before) - 1


def test_undo_takes_all_clips_of_a_setup_at_once(imp, undo, two_days, capsys):
    other = two_days.with_name("other_day.mp4")
    assert undo.main(["--clip", str(two_days), "day1_setup03_typo.mp4", "--yes"]) == 1  # a file that is not there
    assert "no file day1_setup03_typo.mp4" in capsys.readouterr().err and len(imp.C.read_manifest("belt")) == 10
    assert undo.main(["--clip", str(two_days), str(other), "--yes"]) == 0
    assert imp.C.read_manifest("belt") == [] and not list(imp.C.REPO.rglob("*.png"))


def test_undo_never_deletes_a_file_outside_the_picture_folder_or_one_that_is_still_listed(imp, undo, two_days, tmp_path):
    outside = tmp_path / "keep.png"
    outside.write_bytes(b"x")
    rows = imp.C.read_manifest("restraint")
    day1 = [r for r in rows if r["capture_day"] == "2027-01-05"]
    shared = tmp_path / day1[1]["path"]
    day1[0]["path"] = "data/train/../../keep.png"
    imp.C.write_manifest("restraint", rows)
    imp.C.write_manifest("phone", [imp.C.make_record(id="web", task="phone", source="open_images", path=day1[1]["path"])])
    assert undo.main(["--day", "2027-01-05", "--yes"]) == 0
    assert outside.is_file() and shared.is_file()


def test_a_second_import_warns_about_pictures_a_person_excluded(imp, clip, camera, capsys):
    imp.import_clip(clip, camera, **META)
    imp.import_clip(clip, camera, **META)
    assert "EXCLUDED" not in capsys.readouterr().out
    rows = imp.C.read_manifest("phone") + imp.C.read_manifest("belt")
    rows[0]["excluded"] = "human_excluded"
    imp.C.write_manifest("belt", rows)
    imp.import_clip(clip, camera, fps=2.0, **META)
    out = capsys.readouterr().out
    assert "WARNING: A PERSON EXCLUDED 1 PICTURES OF clip.mp4" in out and "undo_import.py --clip" in out


@pytest.mark.parametrize("day,right", [("1", "train"), ("2", "val"), ("3", "test")])
def test_a_filming_day_only_goes_into_its_own_split(imp, clip, camera, tmp_path, day, right):
    video = clip.rename(clip.with_name(f"day{day}_setup01_phone.mp4"))
    for split in {"train", "val", "test"} - {right}:
        with pytest.raises(SystemExit, match=f"belongs to '{right}'"):
            imp.import_clip(video, camera, **{**META, "split": split})
    assert not (tmp_path / "data").exists()
    imp.import_clip(video, camera, **{**META, "split": right})


def test_the_errors_name_the_undo_command(imp, undo, clip, camera):
    imp.import_clip(clip, camera, **META)
    with pytest.raises(SystemExit, match=r"undo_import.py --day 2027-01-05 --ride mock"):
        imp.import_clip(clip, camera, **{**META, "split": "test"})
    with pytest.raises(SystemExit) as e:
        imp.import_clip(clip, camera, **{**META, "day": "2027-01-06"})
    assert undo.main([*str(e.value).split("undo_import.py ")[1].split(), "--yes"]) == 0  # the printed command works
    assert imp.C.read_manifest("restraint") == []


# --- dedupe_split.py on a computer without the public pictures


@pytest.mark.parametrize("drop", [False, True])
def test_dedupe_changes_nothing_when_public_pictures_are_missing(imp, tmp_path, monkeypatch, capsys, drop):
    dd = importlib.import_module("dedupe_split")
    monkeypatch.setattr(dd, "REPO", tmp_path)
    cv2.imwrite(str(tmp_path / "here.png"), np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8))
    for task in ("restraint", "phone"):  # the phone list is complete, the bar list is not
        imp.C.write_manifest(task, [
            imp.C.make_record(id=f"{i}", path=p, task=task, source="wikimedia_commons", split="train", label=None)
            for i, p in enumerate(["here.png", "gone.png" if task == "restraint" else "here.png"])])  # fmt: skip
    files = [tmp_path / f"{t}_manifest.jsonl" for t in ("restraint", "phone")]
    before = [f.read_bytes() for f in files]
    monkeypatch.setattr(sys, "argv", ["dedupe_split.py", *(["--drop-missing"] if drop else [])])
    if not drop:
        with pytest.raises(SystemExit, match=r"nothing was changed.*restraint 1\."):
            dd.main()
        assert [f.read_bytes() for f in files] == before
        return
    dd.main()
    assert [r.get("excluded") for r in imp.C.read_manifest("restraint")] == [None, "missing_file"]
    dd.main()  # a picture that is already marked does not stop it again
