"""Somebody takes back their consent: their clips leave the lists and can never be imported again.
Made-up clips in a temporary folder only."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[3] / "training" / "data"
MODULES = ("common", "import_footage", "undo_import")
SEATS = '{"width": 320, "height": 180, "seats": {"S1": [[10,10],[150,10],[150,170],[10,170]]}}'
META = {"ride": "mock", "day": "2027-01-05", "camera_name": "cam1", "split": "train", "consent_ref": "c-1"}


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
    p = tmp_path / "seats.json"
    p.write_text(SEATS)
    return imp.load_camera(p, None)


def film(path: Path, shade: int) -> Path:
    """2 seconds, 10 pictures a second, no two alike."""
    path.parent.mkdir(exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for i in range(20):
        w.write(np.full((180, 320, 3), shade + 3 * i, np.uint8))
    w.release()
    return path


@pytest.fixture
def clips(tmp_path):
    return [film(tmp_path / "footage" / f"day1_setup0{n}_phone.mp4", 60 * n) for n in (1, 2, 3)]


def clip_id(imp, path: Path) -> str:
    return imp.C.sha256_bytes(path.read_bytes())[:10]


def rows(imp) -> list[dict]:
    return imp.C.read_manifest("restraint") + imp.C.read_manifest("belt")


# --- point 1: withdrawn consent stays withdrawn


def test_a_withdrawn_clip_cannot_come_back(imp, undo, clips, camera, tmp_path):
    for c in clips:
        imp.import_clip(c, camera, **META)
    assert undo.main(["--clip", str(clips[0]), "--consent-withdrawn", "--yes"]) == 0
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    renamed = clips[0].rename(clips[0].with_name("day1_setup09_mixed.mp4"))
    for fps in (1.0, 2.0):  # 2.0: more pictures, that nobody has seen yet
        with pytest.raises(SystemExit, match="day1_setup09_mixed.mp4.*took back their consent") as e:
            imp.import_clip(renamed, camera, **META, fps=fps)
        assert "Delete" in str(e.value)
    renamed.rename(clips[0])
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before  # nothing was written
    assert clip_id(imp, clips[0]) not in {r["clip_id"] for r in rows(imp)}
    imp.import_clip(clips[1], camera, **META)  # the other clips are not touched


def test_the_saved_list_holds_clip_ids_and_no_file_names(imp, undo, clips, camera):
    imp.import_clip(clips[0], camera, **META)
    named = clips[0].rename(clips[0].with_name("Jane_Doe.mp4"))
    assert undo.main(["--clip", str(named), "--consent-withdrawn", "--yes"]) == 0
    text = imp.withdrawn_path().read_text(encoding="utf-8")
    assert "Jane" not in text and imp.withdrawn_clips() == {clip_id(imp, named)}
    assert [x for x in text.splitlines() if not x.startswith("#")] == [clip_id(imp, named)]


def test_an_undo_for_a_wrong_date_stays_importable(imp, undo, clips, camera, capsys):
    imp.import_clip(clips[0], camera, **META)
    assert undo.main(["--clip", str(clips[0]), "--yes"]) == 0
    assert not imp.withdrawn_path().exists()
    assert "--consent-withdrawn" in capsys.readouterr().out  # says what to do if it was about consent after all
    imp.import_clip(clips[0], camera, **{**META, "day": "2027-01-06"})


def test_it_works_when_the_pictures_were_taken_out_earlier(imp, undo, clips, camera, capsys):
    imp.import_clip(clips[0], camera, **META)
    assert undo.main(["--clip", str(clips[0]), "--yes"]) == 0
    assert undo.main(["--clip", str(clips[0]), "--consent-withdrawn", "--yes"]) == 0
    with pytest.raises(SystemExit, match="took back their consent"):
        imp.import_clip(clips[0], camera, **META)
    saved = imp.withdrawn_path().read_bytes()
    assert undo.main(["--clip", str(clips[0]), "--consent-withdrawn", "--yes"]) == 0  # again: fine, nothing doubles
    assert imp.withdrawn_path().read_bytes() == saved


def test_undo_never_promises_that_a_withdrawn_clip_can_come_back(imp, undo, clips, camera, capsys):
    imp.import_clip(clips[0], camera, **META)
    lists = {t: imp.C.read_manifest(t) for t in undo.TASKS}
    assert undo.main(["--clip", str(clips[0]), "--consent-withdrawn", "--yes"]) == 0
    for args in (["--clip", str(clips[0])], ["--day", "2027-01-05"]):
        for task, recs in lists.items():  # an older list came back through git
            imp.C.write_manifest(task, recs)
        capsys.readouterr()
        assert undo.main([*args, "--yes"]) == 0
        out = capsys.readouterr().out
        assert "can be imported again" not in out and "stay refused" in out


def test_a_second_withdrawal_keeps_the_first(imp, undo, clips):
    for c in clips[:2]:
        assert undo.main(["--clip", str(c), "--consent-withdrawn", "--yes"]) == 0
    assert imp.withdrawn_clips() == {clip_id(imp, c) for c in clips[:2]}


def test_no_means_no(imp, undo, clips, camera, monkeypatch):
    imp.import_clip(clips[0], camera, **META)
    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert undo.main(["--clip", str(clips[0]), "--consent-withdrawn"]) == 1
    assert not imp.withdrawn_path().exists() and rows(imp)


def test_the_clip_is_blocked_before_its_pictures_go(imp, undo, clips, camera, monkeypatch):
    """If deleting fails half way, the clip must already be refused, and the same command can run again."""
    imp.import_clip(clips[0], camera, **META)

    def fails(*_):
        raise PermissionError("a picture is open")

    with monkeypatch.context() as m:
        m.setattr(undo, "take_out", fails)
        with pytest.raises(PermissionError):
            undo.main(["--clip", str(clips[0]), "--consent-withdrawn", "--yes"])
    assert imp.withdrawn_clips() == {clip_id(imp, clips[0])}
    assert undo.main(["--clip", str(clips[0]), "--consent-withdrawn", "--yes"]) == 0 and rows(imp) == []


@pytest.mark.parametrize(
    "broken",
    [b"", b"# only a comment\n", b"0123456789\nJane Doe\n", b"0123456789\n01234\n", b"\xff\xfe\x00",
     b"<<<<<<< HEAD\n0123456789\n=======\nabcdef0123\n>>>>>>> x\n"],
)  # fmt: skip
def test_a_broken_list_stops_every_import_and_is_not_overwritten(imp, undo, clips, camera, capsys, broken):
    imp.import_clip(clips[1], camera, **META)
    imp.withdrawn_path().write_bytes(broken)
    before = rows(imp)
    with pytest.raises(SystemExit, match="withdrawn_clips.txt.*Nothing was imported"):
        imp.import_clip(clips[0], camera, **META)
    with pytest.raises(SystemExit, match="withdrawn_clips.txt"):
        undo.main(["--clip", str(clips[1]), "--consent-withdrawn", "--yes"])
    assert rows(imp) == before and imp.withdrawn_path().read_bytes() == broken


def test_a_list_saved_by_a_windows_editor_still_works(imp, clips, camera):
    imp.withdrawn_path().write_bytes(b"\xef\xbb\xbf# ids\r\n" + clip_id(imp, clips[0]).upper().encode() + b"\r\n\r\n")
    with pytest.raises(SystemExit, match="took back their consent"):
        imp.import_clip(clips[0], camera, **META)


def test_a_whole_day_cannot_be_withdrawn_because_the_lists_may_not_know_all_its_clips(imp, undo, clips, camera, capsys):
    imp.import_clip(clips[0], camera, **META)
    with pytest.raises(SystemExit):
        undo.main(["--day", "2027-01-05", "--consent-withdrawn", "--yes"])
    assert "--clip" in capsys.readouterr().err and rows(imp)


# --- point 2: a * that the terminal did not fill in (Windows)


def test_a_star_is_filled_in(imp, undo, clips, camera):
    for c in clips:
        imp.import_clip(c, camera, **META)
    assert undo.main(["--clip", str(clips[0].parent / "day1_setup0[12]_*.mp4"), "--yes"]) == 0
    assert {r["clip_id"] for r in rows(imp)} == {clip_id(imp, clips[2])}


def test_a_star_that_matches_nothing_stops_everything(imp, undo, clips, camera, capsys):
    imp.import_clip(clips[0], camera, **META)
    before = rows(imp)
    nothing = str(clips[0].parent / "day1_setup07_*.mp4")
    assert undo.main(["--clip", str(clips[0]), nothing, "--consent-withdrawn", "--yes"]) == 1
    err = capsys.readouterr().err
    assert "No file matches" in err and "day1_setup07_*.mp4" in err
    assert rows(imp) == before and not imp.withdrawn_path().exists()


def test_a_file_with_brackets_in_its_name_is_taken_as_it_is(imp, undo, clips, camera):
    odd = clips[0].rename(clips[0].with_name("clip [1].mp4"))
    imp.import_clip(odd, camera, **META)
    assert undo.main(["--clip", str(odd), "--yes"]) == 0 and rows(imp) == []
