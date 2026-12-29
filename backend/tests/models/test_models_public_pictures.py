"""Task 14, point 3: a public picture that is no longer online is left out and counted. One of our own, or a public val or
test picture whose label a person confirmed, still stops the data check, the trainers and the safety gate."""

from __future__ import annotations

import json
import sys

import pytest
from test_models_belt_trainer import BRIGHT, DARK, GOOD, TRAINING, _write  # noqa: F401
from test_models_belt_trainer import _crops as belt_crops
from test_models_belt_trainer import _run as belt_run
from test_models_belt_trainer import ev as belt_ev  # noqa: F401 (fixture)
from test_models_train_all import fakes, repo, run_name, ta, write_manifest  # noqa: F401 (fixtures)
from test_models_training_data_safety import (  # noqa: F401 (fixtures)
    DARK_OPEN_BRIGHT_LOCKED,
    _crops,
    _load,
    _model,
    _png,
    _rec,
    _run,
    common,
    ev,
    write_history,
)

PUBLIC = {"source": "wikimedia_commons", "license": "CC BY 4.0", "label_source": "ai_assisted"}
OWN = {"source": "own_footage", "license": "own footage, consented"}


def put(root, task, recs):
    (root / f"{task}_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")


def lose(root, recs, split, **kw):
    """The first record of a split gets these fields and its picture disappears."""
    r = next(r for r in recs if r["split"] == split and (root / r["path"]).exists())
    r.update(kw)
    (root / r["path"]).unlink()
    return r


@pytest.mark.parametrize("split", ["train", "val", "test"])
@pytest.mark.parametrize(("kw", "goes_on"), [
    (PUBLIC, "all"), ({**PUBLIC, "source": "open_images", "label_source": "open_images_bbox"}, "all"), ({**PUBLIC, "source": "clip"}, "all"),
    ({**PUBLIC, "label_source": "human"}, "train"),  # confirmed by a person: only a train picture may go
    ({**PUBLIC, **OWN}, "none"), ({**PUBLIC, "source": None}, "none"), ({**PUBLIC, "source": "Clip "}, "none"),
    ({**PUBLIC, "source": ["clip"]}, "none"), ({**PUBLIC, "license": "own footage, consented"}, "none"),
    ({**PUBLIC, "where": "phone/own/day1"}, "none")])
def test_only_a_public_picture_may_be_left_out(common, tmp_path, split, kw, goes_on, capsys):  # noqa: F811
    kw = dict(kw)
    where = kw.pop("where", "public")
    r = _rec(tmp_path, "gone.jpg", split, write=False, **kw)
    r["path"] = f"data/train/{where}/gone.jpg"
    put(tmp_path, "phone", [{**r, "label": "phone"}])
    stats = {}
    common.load_real("phone", stats=stats)
    from train import data_checks as D

    out_is_ok = goes_on in ("all", split)
    want = {"listed": 1, "found": 0, "missing": 0, "public_missing": 1} if out_is_ok else {"listed": 1, "found": 0, "missing": 1}
    assert stats[split] == want and ("LEFT OUT: 1 public" in capsys.readouterr().out) is out_is_ok
    assert stats["manifest"]["skipped_by_split"][split] == ({"public_missing": 1} if out_is_ok else {})
    if split == "test":
        assert D.test_files(common, "phone", (tmp_path / "phone_manifest.jsonl").read_bytes()) == want
    elif out_is_ok:
        assert common.require_files(stats, False)[split] == want
    else:
        with pytest.raises(SystemExit, match="missing on this disk"):
            common.require_files(stats, False)


def test_many_left_out_pictures_are_said_louder(common, tmp_path, capsys):  # noqa: F811
    recs = [_rec(tmp_path, f"{i}.jpg", "train", **PUBLIC) for i in range(20)]
    put(tmp_path, "restraint", recs)
    lose(tmp_path, recs, "train")
    common.load_real("restraint")
    assert "LEFT OUT: 1 public" in (out := capsys.readouterr().out) and "that is many" not in out
    lose(tmp_path, recs, "train")
    common.load_real("restraint")
    assert "that is many" in capsys.readouterr().out


def test_train_all_goes_on_without_public_pictures_and_counts_them(ta, repo, fakes, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(ta.D, "MIN_VAL", 9)
    recs = write_manifest(repo, "phone", train=21)
    for split in ("train", "test"):
        lose(repo, recs, split, **PUBLIC)
    val = lose(repo, recs, "val", **PUBLIC)
    put(repo, "phone", recs)
    ta.main(["--check-only"])
    out = capsys.readouterr().out
    assert "phone LEFT OUT: 3 public pictures that are not on this disk (train 1, val 1, test 1)" in out
    assert "phone real pictures: listed=58 found=55 missing=0" in out
    assert "check passed: 0 missing. Ready to train: restraint, belt, phone" in out
    ta.main(["--tasks", "phone"])
    folder = repo / "data/runs" / run_name(repo)
    text, state = (folder / "table_val.txt").read_text(), json.loads((folder / "run.json").read_text())
    assert "phone: records nobody scored, marked val: public_missing=1" in text
    assert state["data"]["phone"]["files"]["val"] == {"listed": 10, "found": 9, "missing": 0, "public_missing": 1}
    assert state["data"]["phone"]["classes"]["train"]["no_phone"]["n"] == 20
    assert val["sha256"] not in state["seen"]["phone"]["val"]  # what was left out was not seen either
    fakes.calls.clear()
    lose(repo, recs, "train", **OWN)
    put(repo, "phone", recs)
    with pytest.raises(SystemExit, match="phone: 1 missing"):  # the one of our own, not the three public ones
        ta.main(["--check-only"])
    assert not fakes.calls


@pytest.mark.parametrize("script", ["restraint", "phone"])
def test_the_gate_goes_on_without_public_pictures_but_never_without_ours(ev, monkeypatch, capsys, script):  # noqa: F811
    label = {"restraint": "OPEN", "phone": "no_phone"}[script]
    m = _model(ev.dir / "m.onnx", *(DARK_OPEN_BRIGHT_LOCKED if script == "restraint" else ([-1, 1], [0, 0])))
    recs = _crops(ev, (200, 10, label), (3, 10, label, "test"), (3, 10, label, "train"), task=script)
    lose(ev.dir, recs, "train", **PUBLIC)
    lose(ev.dir, recs, "test", **PUBLIC)
    put(ev.dir, script, recs)
    e = _run(ev, monkeypatch, m, script=script)
    assert e["n_human_test"] == 202 and e["test_files"] == {"listed": 203, "found": 202, "missing": 0, "public_missing": 1}
    assert e["left_out"]["train"] == e["left_out"]["test"] == {"public_missing": 1}
    assert f"{script} test: listed=203 found=202 missing=0; LEFT OUT: 1 public" in capsys.readouterr().out
    ev.gate.unlink()
    for split, kw in (("test", {**PUBLIC, "label_source": "human"}), ("train", OWN), ("val", OWN)):
        again = [dict(r) for r in recs]
        r = lose(ev.dir, again, split, **kw)
        put(ev.dir, script, again)
        with pytest.raises(SystemExit, match=f"not on this disk: {{'{split}': 1}}"):
            _run(ev, monkeypatch, m, script=script)
        i = int(r["id"][1:-4])
        (ev.dir / r["path"]).write_bytes(_png(10, i))
    assert not ev.gate.exists()


def test_the_gate_refuses_when_val_is_not_what_the_model_was_made_with(ev, monkeypatch):  # noqa: F811
    m = _model(ev.dir / "m.onnx", *DARK_OPEN_BRIGHT_LOCKED)
    recs = _crops(ev, (4, 10, "OPEN"), (2, 10, "OPEN", "train"))
    write_history(ev, m, "restraint")
    r = lose(ev.dir, recs, "val", **PUBLIC)
    put(ev.dir, "restraint", recs)
    with pytest.raises(SystemExit, match="val pictures are not the ones.*not on this disk now"):
        _run(ev, monkeypatch, m, history=False)
    write_history(ev, m, "restraint")  # trained without it: consistent, so the gate is measured
    assert r["sha256"] not in json.loads((ev.dir / "seen.json").read_text())["val"]
    assert _run(ev, monkeypatch, m, history=False)["val_files"]["public_missing"] == 1


def test_a_left_out_val_picture_never_lowers_the_belt_limit(belt_ev, monkeypatch, capsys):  # noqa: F811
    recs = belt_crops(belt_ev, (20, DARK, "UNBUCKLED", "val"), (3, BRIGHT, "BUCKLED", "val"))
    lose(belt_ev.dir, recs, "val", **PUBLIC)
    _write(belt_ev, recs)
    belt_run(belt_ev, monkeypatch, _model(belt_ev.dir / "m.onnx", *GOOD))
    assert "INCOMPLETE: 1 of 23 listed pictures missing" in capsys.readouterr().out
    h = json.loads((belt_ev.dir / "training" / "eval" / "history.jsonl").read_text().splitlines()[-1])
    assert h["threshold"] >= 0.95 and h["files"]["public_missing"] == 1


def test_the_mistakes_tool_counts_them_too(common, repo, monkeypatch):  # noqa: F811
    monkeypatch.setitem(sys.modules, "common", common)
    mf = _load("ctd_mine_under_test", TRAINING / "eval" / "mine_failures.py")
    recs = write_manifest(repo, "phone", test=None)
    lost = lose(repo, recs, "val", **PUBLIC)
    put(repo, "phone", recs)
    stats: dict = {}
    real = common.load_real("phone", splits=("val",), stats=stats)["val"]
    lines, d = mf.left_out("phone", "val", stats, real, {r["id"]: r for r in recs})
    assert (d["listed"], d["missing"], d["missing_by_label"]) == (10, 1, {lost["label"]: 1})
    assert any("1 of 10 listed pictures are missing" in x for x in lines)


# ------------------------------------------------------------------ task 15, point 3: our own pictures that no label lists


def test_own_pictures_that_no_label_lists_are_said(ta, repo, fakes, capsys):  # noqa: F811
    own = repo / "data" / "train" / "restraint" / "own" / "ride_day1"
    own.mkdir(parents=True)
    recs = [json.loads(x) for x in (repo / "restraint_manifest.jsonl").read_text().splitlines()]
    recs += [_rec(repo, "restraint/own/ride_day1/a.png", "train", data=_png(40, 1) + b"own", **OWN),
             _rec(repo, "restraint/own/ride_day1/B.png", "test", data=b"never open me", **OWN),
             _rec(repo, "restraint/own/ride_day1/c.png", "train", label="unsure", **OWN)]
    recs[-2]["path"] = recs[-2]["path"].replace("B.png", "b.png")  # one file on Windows and on a Mac
    if not (repo / recs[-2]["path"]).is_file():
        recs[-2]["path"] = recs[-2]["path"].replace("b.png", "B.png")
    put(repo, "restraint", recs)
    (own / "note.txt").write_text("not a picture")
    ta.main(["--check-only", "--tasks", "restraint", "phone"])
    out = capsys.readouterr().out
    assert "restraint own footage: listed 2, found 2\nrestraint pictures under data/train/restraint/own that no restraint label lists: 0" in out
    assert "phone own footage: listed 0, found 0" in out and "NOT used" not in out
    (own / "d.png").write_bytes(b"new, and the labels are old")
    ta.main(["--check-only"])
    out = capsys.readouterr().out
    assert "that no restraint label lists: 1\nWARNING: they are NOT used, e.g. 'data/train/restraint/own/ride_day1/d.png'" in out
    assert "belt own footage: listed 0, found 0\nbelt pictures under data/train/restraint/own that no belt label lists: 4\nWARNING" in out
    assert "check passed: 0 missing" in out and not fakes.calls
