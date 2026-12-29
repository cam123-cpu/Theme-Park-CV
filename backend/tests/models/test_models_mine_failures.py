"""Task 6: training/eval/mine_failures.py runs for all three tasks, never opens the test split, never writes where git
would pick the file up, puts the dangerous mistakes first and claims no pattern on a handful of pictures.
All pictures here are made up."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tracemalloc
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_models_training_data_safety import (  # noqa: F401 (common is a fixture)
    _link_dir,
    _load,
    _model,
    _png,
    _rec,
    _sha,
    common,
)

EVAL = Path(__file__).resolve().parents[3] / "training" / "eval"
DARK, BRIGHT = 10, 245
# scores = brightness * w + b: which answers a dark and a bright picture get
MODELS = {"restraint": ([-9, -9, 9, 9, 0], [1, 0, 0, 1, 0]),  # dark OPEN, bright LOCKED
          "belt": ([-9, 9, 0], [0, 0, 0]),  # dark UNBUCKLED, bright BUCKLED
          "phone": ([9, -9], [0, 0])}  # dark phone, bright no_phone
DANGER = {"restraint": ("OPEN", "LOCKED"), "belt": ("UNBUCKLED", "BUCKLED"), "phone": ("phone", "no_phone")}
FINE = {"restraint": "LOCKED", "belt": "BUCKLED", "phone": "no_phone"}  # the true label of a bright picture


def _git(folder, *args):
    subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True)


@pytest.fixture
def mine(common, tmp_path, monkeypatch):  # noqa: F811
    pytest.importorskip("onnxruntime")
    monkeypatch.setitem(sys.modules, "common", common)
    m = _load("ctd_mine_failures_under_test", EVAL / "mine_failures.py")
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("data/*\n", encoding="utf-8")

    def run(task, *args, name="x"):
        monkeypatch.setattr(sys, "argv", ["x", "--task", task, "--name", name, "--model", f"{task}.onnx", *args])
        m.main()
        return tmp_path / "data" / "runs" / f"t6_{task}_{name}_{'val' if 'val' in args else 'train'}"

    for task, (w, b) in MODELS.items():
        _model(tmp_path / f"{task}.onnx", w, b)
    return types.SimpleNamespace(m=m, C=common, dir=tmp_path, run=run)


def _crops(mine, task, *groups):
    recs = []
    for n, v, label, split, *kw in groups:
        for _ in range(n):
            i = len(recs)
            recs.append(_rec(mine.dir, f"i{i}.png", split, data=_png(v, i), label=label, **(kw[0] if kw else {})))
    (mine.dir / f"{task}_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    return recs


# ------------------------------------------------------------------ all three tasks


@pytest.mark.parametrize("task", ["restraint", "belt", "phone"])
@pytest.mark.parametrize("split", [None, "val"])
def test_runs_for_every_task_and_never_opens_the_test_split(mine, capsys, task, split):
    unsafe, said = DANGER[task]
    other = "val" if split is None else "train"
    recs = _crops(mine, task, (3, BRIGHT, unsafe, split or "train"), (4, BRIGHT, FINE[task], split or "train"),
                  (2, BRIGHT, unsafe, other), (2, BRIGHT, unsafe, "test"))
    for r in recs[-4:]:  # the other splits are not only left out, their pictures are not opened: these would stop the run
        (mine.dir / r["path"]).write_bytes(b"damaged")
    out = mine.run(task, *(["--split", split] if split else []))
    d = json.loads((out / "mistakes.json").read_text())
    assert (d["real"]["n"], d["real"]["wrong"], d["real"]["dangerous"], d["split"]) == (7, 3, 3, split or "train")
    assert {(x["true"], x["says"]) for x in d["real"]["mistakes"]} == {(unsafe, said)}
    img = cv2.imread(str(out / "sheet_real.png"))
    assert img.shape[1] == 1280 and tuple(img[44 + 1, 1]) == (60, 60, 255)  # first picture: red frame
    text = capsys.readouterr().out
    assert "3 of 3 (too few to tell)" in text and "private drive" in text and text.count("DANGEROUS") >= 1
    assert "more often" not in text
    assert {f.name for f in out.iterdir()} == {"sheet_real.png", "summary.txt", "mistakes.json"}
    assert not (mine.dir / "training").exists()


@pytest.mark.parametrize("args", [["--split", "test"], ["--split", "all"], ["--max-tiles", "0"]])
def test_bad_options_are_refused(mine, args):
    with pytest.raises(SystemExit) as e:
        mine.run("restraint", *args)
    assert e.value.code == 2 and not (mine.dir / "data" / "runs").exists()


@pytest.mark.parametrize("name", ["../x", "..", "a/b", "a\\b", "C:x", "/x", "x."])
def test_name_cannot_leave_the_folder(mine, name):
    with pytest.raises((SystemExit, mine.C.UnsafeData)):
        mine.run("restraint", name=name)
    assert not (mine.dir / "data" / "runs").exists()


def test_old_lap_bar_command_still_works(mine, monkeypatch):
    _crops(mine, "restraint", (1, BRIGHT, "OPEN", "train"))
    monkeypatch.setattr(sys, "argv", ["x", "--model", "restraint.onnx", "--name", "r2"])
    mine.m.main()
    assert (mine.dir / "data" / "runs" / "t6_restraint_r2_train" / "sheet_real.png").is_file()


def test_no_belt_pictures_yet_is_a_clear_message(mine):
    with pytest.raises(SystemExit, match="does not exist yet(.|\n)*Nothing to look at"):
        mine.run("belt")
    assert not (mine.dir / "data" / "runs").exists()


def test_missing_and_unreadable_pictures_are_reported(mine, capsys):
    recs = _crops(mine, "restraint", (3, BRIGHT, "LOCKED", "train"))
    (mine.dir / recs[0]["path"]).unlink()
    bad = b"\xff\xd8\xff\xe0 not a real picture"
    (mine.dir / recs[1]["path"]).write_bytes(bad)
    recs[1]["sha256"] = _sha(bad)
    (mine.dir / "restraint_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    mine.run("restraint")
    text = capsys.readouterr().out
    assert "1 of 3 listed pictures are missing" in text and "1 of 2 pictures cannot be read" in text and "0 of 1 (too few" in text


def test_an_old_sheet_does_not_pass_for_a_new_one_and_other_files_are_kept(mine):
    _crops(mine, "restraint", (1, BRIGHT, "OPEN", "train"))
    out = mine.run("restraint")
    _crops(mine, "restraint", (1, BRIGHT, "LOCKED", "train"))
    mine.run("restraint")
    assert not (out / "sheet_real.png").exists() and "no mistakes" in (out / "summary.txt").read_text()
    (out / "best.pt").write_bytes(b"a model")
    with pytest.raises(SystemExit, match="did not write"):
        mine.run("restraint")
    assert (out / "best.pt").read_bytes() == b"a model"


# ------------------------------------------------------------------ never into a place git publishes


def _no_ignore(d):
    (d / ".gitignore").write_text("", encoding="utf-8")


def _ignore_taken_back(d):
    (d / ".gitignore").write_text("data/*\n!data/runs/\n", encoding="utf-8")


def _tracked_by_force(d):
    f = d / "data" / "runs" / "t6_restraint_x_train" / "sheet_real.png"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"old")
    _git(d, "add", "-f", str(f))


def _folder_leads_to_reports(d):
    (d / "training" / "eval" / "reports").mkdir(parents=True)
    (d / "data" / "runs").mkdir(parents=True)
    _link_dir(d / "data" / "runs" / "t6_restraint_x_train", d / "training" / "eval" / "reports")


def _runs_leads_to_another_repo(d):
    other = d.parent / (d.name + "_other")
    other.mkdir()
    _git(other, "init", "-q")
    _link_dir(d / "data" / "runs", other)


def _where_a_sheet_could_land(d):
    """Every file of this test: its own folder and the second repo beside it. Not the rest of pytest's shared temp folder: another
    test can write a file there late."""
    return {f: f.read_bytes() for top in (d, d.parent / (d.name + "_other")) for f in top.rglob("*") if f.is_file() and ".git" not in f.parts}


@pytest.mark.parametrize("trap", [_no_ignore, _ignore_taken_back, _tracked_by_force, _folder_leads_to_reports,
                                  _runs_leads_to_another_repo])
def test_a_sheet_never_lands_where_git_would_pick_it_up(mine, monkeypatch, trap):
    _crops(mine, "restraint", (1, BRIGHT, "OPEN", "train"))
    trap(mine.dir)
    monkeypatch.setenv("GIT_DIR", str(mine.dir / "nowhere"))  # as inside a git hook: must not blind the check
    before = _where_a_sheet_could_land(mine.dir)
    with pytest.raises(SystemExit, match="REFUSED"):
        mine.run("restraint")
    assert _where_a_sheet_could_land(mine.dir) == before


def test_the_writer_itself_refuses_a_public_place(mine, monkeypatch):
    target = mine.dir / "training" / "eval" / "reports" / "sheet.png"
    with pytest.raises(SystemExit, match="REFUSED"):
        mine.m.write_private(target, b"x")
    assert not target.parent.exists()

    def no_git(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(mine.m.subprocess, "run", no_git)
    with pytest.raises(SystemExit, match="cannot ask git"):
        mine.m.write_private(mine.dir / "data" / "runs" / "a.png", b"x")


def test_a_program_called_git_in_the_current_folder_is_never_asked(mine, monkeypatch):
    planted = mine.dir / ("git.exe" if os.name == "nt" else "git")
    planted.write_bytes(b"not a program")
    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)
    monkeypatch.chdir(mine.dir)
    asked, real_run = [], mine.m.subprocess.run
    monkeypatch.setattr(mine.m.subprocess, "run", lambda cmd, **k: asked.append(cmd[0]) or real_run(cmd, **k))
    with pytest.raises(SystemExit, match="REFUSED"):
        mine.m.refuse_if_git_sees(mine.dir / "training" / "eval" / "x.json")
    assert asked and all(os.path.isabs(a) and os.path.normcase(a) != os.path.normcase(planted) for a in asked)
    monkeypatch.setenv("PATH", str(mine.dir))
    with pytest.raises(SystemExit, match="no git found"):
        mine.m.refuse_if_git_sees(mine.dir / "training" / "eval" / "x.json")


def test_every_picture_goes_through_the_checked_writer_and_the_real_repo_ignores_the_folder(mine):
    text = (EVAL / "mine_failures.py").read_text(encoding="utf-8")
    assert "imwrite" not in text and "REPORTS" not in text and "write_text" not in text
    assert text.count("write_bytes") == 0 and text.count(".open(") == 1  # the one inside write_private
    repo = EVAL.parents[1]
    if not (repo / ".git").exists():
        pytest.skip("not a git checkout")
    mine.m.refuse_if_git_sees(repo / "data" / "runs" / "t6_restraint_x_train" / "sheet_real.png")
    # files git would pick up: new ones it does not ignore, tracked ones, and a picture named as an exception in .gitignore
    for public in ("training/eval/x.json", "docs/x.md", "data/clips/manifest.json", "models/README.md", "docs/img/hold.png"):
        with pytest.raises(SystemExit, match="REFUSED"):
            mine.m.refuse_if_git_sees(repo / public)


# ------------------------------------------------------------------ order


def test_dangerous_mistakes_come_first_even_with_low_confidence(mine):
    y = np.array([3, 4, 1, 0, 2, 0])
    p = np.array([[.99, 0, .01, 0, 0], [0, 0, .5, .45, .05], [.2, .1, .3, .2, .2], [.1, 0, .4, .5, 0],
                  [0, 0, .9, 0, .1], [.1, .1, 0, 0, .8]])
    j = mine.m.judge("restraint", y, p, 0.0)
    assert j["order"].tolist() == [3, 2, 1, 0, 5]  # secured x2, secured without seeing a bar, then the rest
    assert j["conf"][3] == pytest.approx(0.9) and not j["wrong"][4]  # CLOSED + LOCKED, as the app adds them


def test_phone_uses_the_threshold_of_the_app(mine):
    y, p1 = np.array([1, 1, 1, 0, 0, 0]), np.array([.95, .7, .2, .95, .6, .4])
    j = mine.m.judge("phone", y, np.stack([1 - p1, p1], 1), 0.9)
    # 0.7 is "phone" as top answer, but the app misses it
    assert j["order"].tolist() == [2, 1, 3, 4] and j["rank"][[2, 1, 3, 4]].tolist() == [0, 0, 1, 2]


# ------------------------------------------------------------------ patterns


def _verdict(mine, e, a, y=None, groups=None):
    e, a = np.array(e, bool), np.array(a, bool)
    y = np.zeros(len(e), int) if y is None else np.array(y)
    groups = np.arange(len(e)).astype(str) if groups is None else np.array(groups)
    return mine.m.compare(e, y, groups, {"dark": a})[0]


def test_a_real_pattern_is_found_with_its_counts(mine):
    r = _verdict(mine, [1] * 12 + [0] * 28 + [1] * 5 + [0] * 85, [1] * 40 + [0] * 90)
    assert (r["wrong"], r["n"], r["others_wrong"], r["others_n"], r["verdict"]) == (12, 40, 5, 90, "more often")
    line = mine.m.pattern_lines("wrong", [r])[0]
    assert "12 of 40" in line and "5 of 90" in line and "could be up to" in line
    assert _verdict(mine, [1] * 10 + [0] * 100, [1] * 10 + [0] * 100)["verdict"] == "more often"  # a perfect split


@pytest.mark.parametrize(("n", "others"), [(9, 200), (200, 9)])
def test_tiny_counts_say_too_few_and_nothing_else(mine, n, others):
    r = _verdict(mine, [1] * n + [0] * others, [1] * n + [0] * others)
    assert r["verdict"] == "too few"
    text = "\n".join(mine.m.pattern_lines("wrong", [r]))
    assert "too few" in text and "more often" not in text and "%" not in text


def test_no_claim_from_chance_from_one_photo_or_from_a_harder_class(mine):
    assert _verdict(mine, [1] * 3 + [0] * 17 + [1] * 2 + [0] * 28, [1] * 20 + [0] * 30)["verdict"] == "no clear difference"
    # 40 dark crops from 2 photos are 2 facts, not 40
    photos = ["a"] * 20 + ["b"] * 20 + [str(i) for i in range(90)]
    assert _verdict(mine, [1] * 20 + [0] * 110, [1] * 40 + [0] * 90, groups=photos)["verdict"] == "too few"
    # 12 dark photos, but all mistakes in one of them
    photos = ["a"] * 20 + [str(i) for i in range(110)]
    assert _verdict(mine, [1] * 20 + [0] * 110, [1] * 31 + [0] * 99, groups=photos)["verdict"] == "no clear difference"
    # OPEN is always wrong and mostly dark; within one true answer, dark makes no difference
    y = [0] * 40 + [4] * 100
    assert _verdict(mine, [1] * 40 + [0] * 100, [1] * 30 + [0] * 10 + [1] * 10 + [0] * 90, y=y)["verdict"] == "no clear difference"


def test_random_mistakes_rarely_give_a_pattern(mine):
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(200):
        conds = {str(k): rng.random(300) < 0.3 for k in range(10)}
        rows = mine.m.compare(rng.random(300) < 0.1, np.zeros(300, int), np.arange(300).astype(str), conds)
        hits += any(r["verdict"] == "more often" for r in rows)
    assert hits <= 16  # about 5 % would be 10


def test_facts_from_a_data_file_are_printed_safely(mine, capsys):
    _crops(mine, "phone", (12, BRIGHT, "phone", "train", {"held_object": "\x1b[2J<script>\n" + "A" * 500}),
           (12, BRIGHT, "no_phone", "train"))
    out = mine.run("phone")
    text = capsys.readouterr().out + (out / "summary.txt").read_text()
    assert "\x1b" not in text and "A" * 60 not in text and "held_object: ?[2J<script>?" in (out / "mistakes.json").read_text()


# ------------------------------------------------------------------ drawn pictures


def _synth(mine, task="belt", n=100, folder="data/synth/belt/s1", **meta):
    d = mine.dir / folder
    d.mkdir(parents=True)
    rows = []
    for i in range(n):
        data = _png(BRIGHT, i)
        (d / f"{i}.png").write_bytes(data)
        rows.append({"idx": i, "path": f"{i}.png", "class": 0, "label": mine.C.TASKS[task].classes[0], "sha256": _sha(data), **meta})
    (d / "labels.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return folder


def test_belt_runs_on_drawn_pictures(mine, capsys):
    f = _synth(mine)
    out = mine.run("belt", "--synth", f)
    assert json.loads((out / "mistakes.json").read_text())["synthetic"]["n"] == 15  # only the part kept out of training
    assert "DRAWN" in capsys.readouterr().out and (out / "sheet_synthetic.png").is_file()
    mine.run("belt", "--synth", f, "--synth-all", "--max-tiles", "8")
    assert "sheet shows 8 of 100" in (out / "summary.txt").read_text()
    (mine.dir / "summary.json").write_text(json.dumps({"data": {"synth_dirs": [f]}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="trained on"):
        mine.run("belt", "--synth", f, "--synth-all")


def test_synth_folder_must_be_drawn_pictures_of_this_task(mine):
    _synth(mine, folder="data/train/belt")
    with pytest.raises(SystemExit, match="must be a folder in data/synth/belt"):
        mine.run("belt", "--synth", "data/train/belt")


def test_hand_over_the_bar_only_where_it_was_recorded(mine):
    facts = mine.m.recorded_facts
    assert facts({"arm_pose": "on_bar"}, True)["hand on the bar"] is True
    assert "hand on the bar" not in facts({"arm_pose": "side"}, True) and "hand on the bar" not in facts({"arm_pose": "on_bar"}, False)


# ------------------------------------------------------------------ what the model was trained on


def _record(mine, path="summary.json", model="belt.onnx", init="imagenet", **data):
    sha = mine.C.sha256_file(mine.dir / model) if model else "0" * 64
    (mine.dir / path).parent.mkdir(parents=True, exist_ok=True)
    (mine.dir / path).write_text(json.dumps({"onnx_sha256": sha, "init": init, "data": data}), encoding="utf-8")


def _trained_on_s1(mine, path="summary.json", train=85, val=15, **data):
    f = _synth(mine)
    _record(mine, path, synth_dirs=[f], synth_labels_sha256=[mine.C.sha256_file(mine.dir / f / "labels.jsonl")],
            n_synth_train=train, n_synth_val=val, **data)
    return f


@pytest.mark.parametrize("hashes", [True, False])
def test_a_copy_of_the_training_folder_is_still_training_data(mine, hashes):
    f = _trained_on_s1(mine)
    if not hashes:  # the lap bar trainer did not record them: the listed folder itself is compared
        _record(mine, synth_dirs=[f.replace("/", "\\")], n_synth_train=85)
    shutil.copytree(mine.dir / f, mine.dir / "data/synth/belt/s1copy")
    for folder in (f, "data/synth/belt/s1copy"):
        with pytest.raises(SystemExit, match="trained on"):
            mine.run("belt", "--synth", folder, "--synth-all")


def test_the_record_of_a_copied_model_is_found_by_its_hash(mine):
    f = _trained_on_s1(mine, path="data/runs/b9/summary.json")  # models/ holds a copy without a summary.json
    with pytest.raises(SystemExit, match="trained on"):
        mine.run("belt", "--synth", f, "--synth-all")


def test_what_is_not_known_about_the_training_is_said(mine, capsys):
    f = _synth(mine)
    other = _synth(mine, folder="data/synth/belt/other")
    (mine.dir / other / "labels.jsonl").write_text("{}", encoding="utf-8")

    def text(*args):
        mine.run("belt", "--synth", f, *args)
        return capsys.readouterr().out

    known = {"synth_dirs": [other], "synth_labels_sha256": ["1" * 64], "n_synth_train": 1}
    _record(mine, **known)
    assert "no record" not in text("--synth-all") and "not trained on this folder" in text()
    for change in ({"model": None}, {"init": "data/runs/old/best.pt"}):  # another model's record; a model trained further
        _record(mine, **change, **known)
        assert "no record of what this model was trained on" in text("--synth-all")
        assert "keeps out by default; no record of what this model was trained on" in text()
    (mine.dir / "summary.json").write_text("[" * 100_000, encoding="utf-8")
    assert "no record of what this model was trained on" in text()


def test_the_held_out_part_is_the_one_the_run_really_kept_out(mine, capsys):
    f = _trained_on_s1(mine)
    out = mine.run("belt", "--synth", f)
    assert "the part kept out of training" in capsys.readouterr().out
    _record(mine, synth_dirs=[f], n_synth_train=95, n_synth_val=5)
    before = (out / "summary.txt").read_bytes()
    with pytest.raises(SystemExit, match="kept another part"):
        mine.run("belt", "--synth", f)
    assert (out / "summary.txt").read_bytes() == before
    _record(mine, synth_dirs=[f], n_synth_train=95, n_synth_val=5, synth_val_frac=0.05)
    mine.run("belt", "--synth", f)
    assert json.loads((out / "mistakes.json").read_text())["synthetic"]["n"] == 5
    _record(mine, synth_dirs=[f], n_synth_train=85, synth_labels_sha256=["1" * 64])
    with pytest.raises(SystemExit, match="changed since"):
        mine.run("belt", "--synth", f)


# ------------------------------------------------------------------ nothing is left out in silence


def test_a_rare_condition_with_only_dangerous_mistakes_is_found_among_many(mine, capsys):
    many = [(20, DARK, "UNBUCKLED", "val", {"source": f"cam{i}"}) for i in range(41)]
    _crops(mine, "belt", *many, (12, BRIGHT, "UNBUCKLED", "val", {"source": "badcam"}))
    mine.run("belt", "--split", "val")
    assert "UNBUCKLED called secured more often: source: badcam: 12 of 12" in capsys.readouterr().out


def test_conditions_that_are_not_checked_are_counted(mine, capsys):
    _crops(mine, "belt", *[(1, DARK, "UNBUCKLED", "train", {"source": f"cam{i}"}) for i in range(60)],
           (3, BRIGHT, "UNBUCKLED", "train", {"source": "badcam"}))
    out = mine.run("belt")
    d = json.loads((out / "mistakes.json").read_text())["real"]
    text = capsys.readouterr().out
    assert "source: badcam (n=3, 3 mistakes)" in text  # the worst are named first
    assert d["conditions_not_checked"] > 0 and f"{d['conditions_not_checked']} more conditions" in text


def test_one_clip_gives_no_rate_and_no_limit(mine, capsys):
    _crops(mine, "belt", (60, DARK, "UNBUCKLED", "val", {"group_id": "one-clip"}), (60, BRIGHT, "BUCKLED", "val"))
    out = mine.run("belt", "--split", "val")
    line = next(x for x in capsys.readouterr().out.splitlines() if "DANGEROUS" in x)
    assert "0 of 60" in line and "from 1 photo or clip" in line and "too few" in line and "%" not in line
    d = json.loads((out / "mistakes.json").read_text())["real"]
    assert d["dangerous_by_class"] == {"UNBUCKLED": {"wrong": 0, "n": 60, "n_groups": 1, "upper95": None}}


def test_records_left_out_are_in_both_files(mine):
    recs = _crops(mine, "belt", (1, BRIGHT, "UNBUCKLED", "train"), (2, BRIGHT, "unsure", "train"), (4, BRIGHT, "BUCKLED", "train"),
                  (1, BRIGHT, "BUCKLED", "train", {"label_source": "staged"}), (5, BRIGHT, "unsure", "val"),
                  (1, DARK, "BUCKLED", "train", {"excluded": ""}))
    for r in (recs[0], recs[-1]):  # the second is excluded (the key counts, not its value), so it is not a missing picture
        (mine.dir / r["path"]).unlink()
    out = mine.run("belt")
    d = json.loads((out / "mistakes.json").read_text())["real"]
    assert (d["listed"], d["missing"], d["missing_by_label"]) == (5, 1, {"UNBUCKLED": 1})
    assert d["left_out"] == {"unsure": 2, "staged": 1, "excluded": 1}
    text = (out / "summary.txt").read_text()
    assert "left out: unsure 2, staged 1, excluded 1" in text and "1 of 5 listed pictures are missing" in text and "UNBUCKLED 1" in text
    for r in recs:
        (mine.dir / r["path"]).unlink(missing_ok=True)
    out = mine.run("belt", "--synth", _synth(mine))
    d = json.loads((out / "mistakes.json").read_text())["real"]
    assert (d["n"], d["listed"], d["missing"], d["left_out"]) == (0, 5, 5, {"unsure": 2, "staged": 1, "excluded": 1})


def test_secured_where_nothing_can_be_seen_has_its_own_line_and_frame(mine, capsys):
    _crops(mine, "belt", (12, BRIGHT, "no_belt_visible", "train"), (3, DARK, "no_belt_visible", "train"))
    out = mine.run("belt")
    d = json.loads((out / "mistakes.json").read_text())["real"]
    assert (d["dangerous"], d["secured_unseen"]["wrong"], d["secured_unseen"]["n"]) == (0, 12, 15)
    assert "NOT_VISIBLE called BUCKLED (secured although nothing can be seen): 12 of 15" in capsys.readouterr().out
    img = cv2.imread(str(out / "sheet_real.png"))
    first, last = tuple(img[45, 1]), tuple(img[45 + 216, 1 + 160 * 6])  # the 1st and the 15th picture
    assert first not in (last, (60, 60, 255), (40, 40, 40)) and last == (40, 40, 40)
    assert [m["secured_unseen"] for m in d["mistakes"]] == [True] * 12 + [False] * 3


# ------------------------------------------------------------------ odd files


def test_long_ids_and_large_pictures_do_not_eat_memory(mine, monkeypatch):
    recs = _crops(mine, "belt", (60, BRIGHT, "UNBUCKLED", "train"))
    recs[0]["group_id"] = "g" * 1_000_000
    big = cv2.imencode(".png", np.full((1500, 1500, 3), BRIGHT, np.uint8))[1].tobytes()
    (mine.dir / recs[1]["path"]).write_bytes(big)
    recs[1]["sha256"] = _sha(big)
    (mine.dir / "belt_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    sides, sheet = [], mine.m.sheet
    monkeypatch.setattr(mine.m, "sheet", lambda crops, title: sides.extend(max(c[0].shape) for c in crops) or sheet(crops, title))
    load = mine.C.load_onnx
    # reading a model takes a 256 MB buffer for a moment, whatever the pictures are: measure what comes after it
    monkeypatch.setattr(mine.C, "load_onnx", lambda p: (load(p), tracemalloc.reset_peak())[0])
    tracemalloc.start()
    try:
        mine.run("belt")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert max(sides) <= 152 and peak < 100e6  # one padded row per crop would be 240 MB


def test_another_model_does_not_replace_the_mistakes_of_the_first(mine):
    _crops(mine, "belt", (1, BRIGHT, "UNBUCKLED", "train"))
    out = mine.run("belt")
    mine.run("belt")  # the same model again is fine
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    _model(mine.dir / "belt.onnx", [9, -9, 0], [0, 0, 0])
    with pytest.raises(SystemExit, match="another --name"):
        mine.run("belt")
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before
    for bad in (b"[" * 100_000, b"[]", b"\xff", None):  # not known whose it is
        (out / "mistakes.json").unlink() if bad is None else (out / "mistakes.json").write_bytes(bad)
        with pytest.raises(SystemExit, match="another --name"):
            mine.run("belt")


BAD_LINES = [b"{bad", b"[1]", b"[" * 100_000, b"\xff\xfe"]


@pytest.mark.parametrize("bad", BAD_LINES, ids=["not-json", "not-a-record", "nested", "not-text"])
def test_a_broken_data_file_is_one_plain_sentence(mine, bad):
    recs = _crops(mine, "belt", (1, BRIGHT, "UNBUCKLED", "train"))
    good = json.dumps(recs[0]).encode()
    (mine.dir / "belt_manifest.jsonl").write_bytes(good + b"\n\n" + bad)
    with pytest.raises(SystemExit, match="belt manifest: line 3 ") as e:
        mine.run("belt")
    assert str(mine.dir) not in str(e.value)
    (mine.dir / "belt_manifest.jsonl").unlink()
    f = _synth(mine, n=2)
    (mine.dir / f / "labels.jsonl").write_bytes(bad)
    with pytest.raises(SystemExit, match="line 1 ") as e:
        mine.run("belt", "--synth", f)
    assert str(mine.dir) not in str(e.value)


def test_a_name_that_gets_too_long_is_a_plain_sentence(mine):
    with pytest.raises(SystemExit, match="shorter --name"):
        mine.run("belt", name="n" * 60)


def test_no_contact_sheet_is_tracked_by_git():
    repo = EVAL.parents[1]
    if not (repo / ".git").exists():
        pytest.skip("not a git checkout")
    r = subprocess.run(["git", "-C", str(repo), "ls-files", "training/eval"], capture_output=True, text=True, check=True)
    assert [f for f in r.stdout.split() if f.endswith((".png", ".jpg", ".jpeg")) and "learning_curve" not in f] == []
