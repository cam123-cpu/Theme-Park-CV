"""Task 14, point 2: ``train_all.py --draw`` makes the practice pictures with the real generators, a few at a time here.
A set that is half drawn or was drawn with other settings is never used, changed or deleted."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from test_models_train_all import RECIPE, TRAINING, fakes, repo, ta  # noqa: F401 (fixtures)
from test_models_training_data_safety import common  # noqa: F401 (fixture)

SETS = {"synth": [{"out": "data/synth/restraint/n1", "n": 3, "seed": 5, "conditions": {}},
                  {"out": "data/synth/restraint/n2", "n": 3, "seed": 6, "conditions": {"dark": 1.5}}],
        "belt": {"synth": [{"out": "data/synth/belt/n3", "n": 3, "seed": 7, "conditions": {"buckled": 4.0}}],
                 "args": ["--synth", "data/synth/belt/n3"], "synth_test": "data/synth/b2"}}


@pytest.fixture
def drawing(ta, common, tmp_path):  # noqa: F811
    f = tmp_path / "training" / "train" / "recipe.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({**RECIPE, **SETS}), encoding="utf-8")
    return tmp_path / "data" / "synth"


@pytest.fixture
def here(ta, monkeypatch):  # noqa: F811
    """The same generators without a new process for each set, which takes seconds on a busy computer."""
    from train import draw as W

    def run(cmd, **kw):
        m, opt = W._renderer(Path(cmd[2]).stem[:-6]), dict(zip(cmd, cmd[1:], strict=False))
        m.generate(int(opt["--n"]), int(opt["--seed"]), Path(opt["--out"]), json.loads(opt["--conditions"]), 1)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(W.subprocess, "run", run)
    return run


def snapshot(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.rglob("*") if p.is_file() and p.name != "lock"}


def test_draws_what_is_not_there_and_keeps_what_is(ta, drawing, capsys):  # noqa: F811
    (drawing / "restraint" / "n2").mkdir(parents=True)  # an empty folder is not a set
    ta.main(["--draw", "--tasks", "belt"])
    assert not (drawing / "restraint" / "n1").exists()
    belt = snapshot(drawing / "belt")
    ta.main(["--draw"])
    out = capsys.readouterr().out
    assert "data/synth/belt/n3: already there" in out and "all 3 drawn sets are there (2 new)" in out
    assert snapshot(drawing / "belt") == belt
    for d, n in (("restraint/n1", 3), ("restraint/n2", 3), ("belt/n3", 3)):
        assert len((drawing / d / "labels.jsonl").read_text().splitlines()) == n
    assert json.loads((drawing / "restraint/n2/meta.json").read_text())["conditions"]["dark"] == 1.5
    ta.main(["--draw", "--tasks", "phone"])
    assert "nothing to draw" in capsys.readouterr().out
    assert not list(drawing.glob("*/*_drawing_*"))


def change(folder: Path, how: str) -> str:
    meta = json.loads((folder / "meta.json").read_text())
    if how == "conditions":  # as the shared r3: drawn when recipe.json still asked for photo textures
        meta["conditions"]["real_texture"] = 0.35
    elif how == "old generator":  # as t2_b1: the setting did not exist
        del meta["conditions"]["dark"]
    elif how == "n":
        meta["n"] = 4
    elif how == "seed":
        meta["seed"] = 9
    elif how == "marker":
        (folder / "INCOMPLETE").write_text("")
    elif how == "no labels":
        (folder / "labels.jsonl").unlink()
    elif how == "short":
        (folder / "labels.jsonl").write_text((folder / "labels.jsonl").read_text().splitlines()[0] + "\n")
    elif how.startswith("row "):  # valid JSON, but not a record
        rows = (folder / "labels.jsonl").read_text().splitlines()
        (folder / "labels.jsonl").write_text("\n".join([how[4:], *rows[1:]]) + "\n")
        return "its labels.jsonl cannot be used"
    elif how == "gone":
        next(folder.glob("*.jpg")).unlink()
    (folder / "meta.json").write_text("" if how == "no meta" else json.dumps(meta))
    return {"conditions": "real_texture 0.35 instead of 0", "old generator": "dark 0 instead of 1", "n": "n 4 instead of 3",
            "seed": "seed 9 instead of 5", "marker": "half drawn", "no labels": "half drawn", "short": "1 pictures instead of 3",
            "gone": "1 of its pictures are gone", "no meta": "no readable meta.json"}[how]


@pytest.mark.parametrize("how", ["conditions", "old generator", "n", "seed", "marker", "no labels", "short", "gone", "no meta",
                                 "row [1]", "row 5", "row null"])
def test_a_set_that_is_not_the_one_asked_for_is_named_and_never_touched(ta, drawing, here, how):  # noqa: F811
    ta.main(["--draw", "--tasks", "restraint"])
    why = change(drawing / "restraint" / "n1", how)
    kept = snapshot(drawing / "restraint")
    with pytest.raises(SystemExit) as e:
        ta.main(["--draw"])  # the others are still drawn
    assert "data/synth/restraint/n1: " in str(e.value) and why in str(e.value) and "move or rename that folder yourself" in str(e.value)
    assert snapshot(drawing / "restraint") == kept and (drawing / "belt" / "n3" / "labels.jsonl").is_file()


@pytest.mark.parametrize("how", ["conditions", "marker", "no labels"])
def test_training_never_starts_with_such_a_set(ta, repo, fakes, drawing, here, how):  # noqa: F811
    recipe = {**RECIPE, "synth": SETS["synth"][:1], "restraint_stages": [
        {"name": "r1", "args": ["--name", "r1", "--synth", "data/synth/restraint/n1"]}]}
    (repo / "training/train/recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    ta.main(["--draw"])
    ta.main(["--check-only"])
    change(drawing / "restraint" / "n1", how)
    for argv in (["--check-only"], []):
        with pytest.raises(SystemExit, match="nothing was trained: drawn pictures cannot be used"):
            ta.main(argv)
    assert not fakes.calls


def test_stopping_halfway_leaves_nothing_that_looks_finished(ta, drawing, here, monkeypatch, capsys):  # noqa: F811
    from train import draw as W

    def stopped(cmd, **kw):  # the generator was ended while it was writing
        out = Path(cmd[cmd.index("--out") + 1])
        if "n2" in out.name:
            out.mkdir()
            (out / "INCOMPLETE").write_text("")
            (out / "6_000000.jpg").write_bytes(b"x")
            raise KeyboardInterrupt
        return here(cmd, **kw)

    monkeypatch.setattr(W.subprocess, "run", stopped)
    with pytest.raises(SystemExit, match="stopped while drawing data/synth/restraint/n2. Finished sets are kept"):
        ta.main(["--draw"])
    first = snapshot(drawing / "restraint" / "n1")
    assert not (drawing / "restraint" / "n2").exists() and len(first) == 5
    left = next((drawing / "restraint").glob("n2_drawing_*"))
    monkeypatch.setattr(W.subprocess, "run", here)
    ta.main(["--draw"])
    assert f"note: {left.name} was left by a drawing that was stopped" in capsys.readouterr().out
    assert snapshot(drawing / "restraint" / "n1") == first and left.is_dir() and (drawing / "restraint/n2/labels.jsonl").is_file()


def test_a_failed_generator_is_a_failure(ta, drawing, monkeypatch):  # noqa: F811
    from train import draw as W

    monkeypatch.setattr(W.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1))
    with pytest.raises(SystemExit, match="FAILED: drawing data/synth/restraint/n1"):
        ta.main(["--draw"])
    for argv in (["--draw", "--check-only"], ["--draw", "--final-test"], ["--draw", "--resume", "x"], ["--draw", "--smoke"]):
        with pytest.raises(SystemExit) as e:
            ta.main(argv)
        assert e.value.code == 2


def test_two_windows_do_not_draw_together(ta, drawing):  # noqa: F811
    from train.run_files import only_window

    drawing.mkdir(parents=True)
    with only_window(drawing), pytest.raises(SystemExit, match="another window is working on synth"):
        ta.main(["--draw"])


def test_shipped_recipe_draws_every_set_without_photos(ta):  # noqa: F811
    from train import draw as W

    r = json.loads((TRAINING / "train" / "recipe.json").read_text(encoding="utf-8"))
    sets = W.sets(r, ta.TASKS)
    assert [Path(s["out"]).name for _, s in sets] == ["r1", "r2", "r3", "t3_b1", "t2_b2"]
    for task, s in sets:
        m = W._renderer(task)
        cond = m.IO.check_conditions(s["conditions"], m.DEFAULT_COND)
        assert not any(cond.get(k) for k in ("real_texture", "real_bg", "real_crop_bg", "allow_eval_bg"))
