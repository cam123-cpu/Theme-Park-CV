"""Task 4, training/train/train_all.py: a missing picture stops everything, a task without enough data is skipped and
says so, the test split stays closed, and a failed or stale step is never shown as a result. Pictures and models are
made up, torch is a stub, and the training and scoring scripts are replaced by small fakes (the real ones run in
``--smoke``)."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest
from test_models_training_data_safety import (  # noqa: F401 (common is a fixture)
    _load,
    _png,
    _rec,
    _sha,
    common,
)

TRAINING = Path(__file__).resolve().parents[3] / "training"
sys.path.insert(0, str(TRAINING))
from train import run_record  # noqa: E402

LABELS = {"restraint": ("OPEN", "PARTIAL", "CLOSED_UNVERIFIED", "no_restraint_visible"),
          "belt": ("UNBUCKLED", "BUCKLED", "no_belt_visible"), "phone": ("no_phone", "phone")}
RECIPE = {
    "restraint_stages": [{"name": "r1", "args": ["--name", "r1", "--synth", "data/synth/r"]},
                         {"name": "r2", "args": ["--name", "r2", "--synth", "data/synth/r", "--real", "--init", "data/runs/r1/best.pt"]}],
    "phone": {"args": ["--name", "p1"]},
    "belt": {"args": ["--synth", "data/synth/b"], "synth_test": "data/synth/b2"},
}


@pytest.fixture
def ta(common, monkeypatch):  # noqa: F811
    monkeypatch.setitem(sys.modules, "common", common)
    sys.path.insert(0, str(TRAINING / "train"))
    return _load("ctd_train_all_under_test", TRAINING / "train" / "train_all.py")


@pytest.fixture
def repo(tmp_path):
    """Enough data for all three tasks; belts are drawn only. The test pictures are damaged: opening one stops."""
    (tmp_path / "training" / "train").mkdir(parents=True)
    (tmp_path / "training" / "eval" / "reports").mkdir(parents=True)
    (tmp_path / "training" / "train" / "recipe.json").write_text(json.dumps(RECIPE), encoding="utf-8")
    for folder, classes in (("r", ("OPEN", "PARTIAL", "CLOSED", "LOCKED", "NOT_VISIBLE")),
                            ("b", ("UNBUCKLED", "BUCKLED", "NOT_VISIBLE")), ("b2", ("UNBUCKLED", "BUCKLED", "NOT_VISIBLE"))):
        d = tmp_path / "data" / "synth" / folder
        d.mkdir(parents=True)
        write_drawn(d, classes, {"r": 22, "b": 25, "b2": 20}[folder])  # 20 per class are left to train on
    for task in ("restraint", "phone"):
        write_manifest(tmp_path, task)
    return tmp_path


def write_drawn(d, classes, n):
    rows = []
    for idx in range(n * len(classes)):
        y = idx % len(classes)
        data = _png(100 + len(d.name) + 20 * (d.name == "r"), idx) + d.name.encode()
        rows.append({"path": f"{classes[y]}{idx}.png", "idx": idx, "class": y, "label": classes[y], "sha256": _sha(data),
                     "bg": "procedural", "photo_content": False})
        (d / rows[-1]["path"]).write_bytes(data)
    (d / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def write_manifest(root, task, test="damaged", train=20, labels=None):
    recs, i = [], 0
    for label in labels or LABELS[task]:
        for split, n in (("train", train), ("val", 5), ("test", 0 if test is None else 3)):
            for _ in range(n):
                i += 1
                name, data = f"{task}{i}.png", _png(60 + i % 100, i) + task.encode()
                recs.append(_rec(root, name, split, data=data, label=label))
                if split == "test" and test == "damaged":
                    (root / "data" / "train" / name).write_bytes(b"never open me")
    (root / f"{task}_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    return recs


def put(root, task, recs):
    (root / f"{task}_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")


def tally(k, n):
    """As if every crop had a filming day of its own."""
    import numpy as np
    from eval.metrics import tally as real

    return real(np.arange(n) < n, np.arange(n) < k, np.arange(n))


class Fakes:
    """Stands in for the train_*.py and eval_*.py processes: same files, same fields, no learning."""

    def __init__(self, ta, C, monkeypatch):
        self.ta, self.C, self.calls, self.break_at, self.lie = ta, C, [], None, {}
        monkeypatch.setattr(ta, "run_step", self)

    def __call__(self, C, script, args, log):
        self.calls.append((Path(script).stem, args))
        if self.break_at and Path(script).stem == self.break_at:
            raise SystemExit("FAILED: made up")
        opt = dict(zip(args, args[1:], strict=False))
        kind, task = Path(script).stem.split("_", 1)
        m = C.MANIFESTS / f"{task}_manifest.jsonl"
        manifest = {"sha256": _sha(m.read_bytes())} if m.is_file() else None
        spec = self.ta.TASKS[task]
        if kind == "train":  # reads its data with the real loaders, like the real trainers
            folders = [C.REPO / f for f in self.ta.synth_of(args)]
            drawn = C.load_synth(folders, {"belt": 0.15}.get(task, 0.05), spec.classes)[0] if folders else []
            stats = {}
            both = C.load_real(task, splits=("train", "val"), stats=stats)
            real = both["train"]
            y = [s.y for s in drawn + (real if task == "phone" or "--real" in args else [])]
            data = {"manifest": manifest, "files": {s: stats[s] for s in ("train", "val")},
                    "synth_labels_sha256": [_sha((f / "labels.jsonl").read_bytes()) for f in folders],
                    "train_class_counts": [y.count(i) for i in range(len(spec.classes))]}
            d = C.new_run_dir(opt["--name"])
            (d / "best.pt").write_bytes(f"weights {opt['--name']}".encode())
            onnx = d / self.ta.TASKS[task].onnx
            onnx.write_bytes(f"model {opt['--name']}".encode())
            (d / "summary.json").write_text(json.dumps({
                "task": task, "name": opt["--name"], "onnx_sha256": _sha(onnx.read_bytes()), "data": data,
                "selection_on": "real", "best_epoch": 0} | self.lie))
            init = C.REPO / opt["--init"] if "--init" in opt else None
            run_record.write_seen(d, both, onnx, C.RUNS, init, run_record.drawn_sources(folders, C.MANIFESTS, C.DATA_TRAIN, C.REPO))
            return
        split = "synth" if "--synth" in args else opt["--split"]
        k = len(self.ta.TASKS[task].classes)
        if split == "synth":
            n = [20] * k
            labels = _sha((C.REPO / opt["--synth"] / "labels.jsonl").read_bytes())
        else:
            recs = [json.loads(x) for x in m.read_text().splitlines()]
            y = [self.ta.TASKS[task].label_map[r["label"]] for r in recs
                 if r["split"] == split and (C.REPO / r["path"]).is_file()]
            n = [y.count(i) for i in range(k)]
        cm = [[0] * k for _ in range(k)]
        for i in range(k):
            cm[i][i] = n[i]
        bad, good = self.ta.TASKS[task].unsafe[0], self.ta.TASKS[task].secure[0]
        if n[bad]:
            cm[bad][bad], cm[bad][good] = n[bad] - 1, 1  # one dangerous mistake
        ov = {"confusion": {"matrix": cm}, "top_answer": {"matrix": cm}, "accepted": {},
              "danger": {c: {"best_guess": tally(sum(cm[i][s] for s in spec.secure), n[i]),
                             "at_limit": tally(2 if task == "phone" else 0, n[i])}
                         for i, c in enumerate(spec.classes) if i in spec.unsafe or c == "NOT_VISIBLE"}}
        r = {"model_sha256": _sha((C.REPO / opt["--model"]).read_bytes()), "data": {"manifest": manifest}, "threshold": 0.9, "overall": ov,
             "threshold_works": True, "synth_labels_sha256": labels if split == "synth" else None}
        tag = {"synth": "_synth", "val": "_val", "test": "_test" if task == "belt" else ""}[split]
        path = C.REPO / "training/eval/reports" / f"{task}_{opt['--name']}{tag}.json"
        r["data"]["n"] = sum(n)
        if path.is_file() and any(json.loads(path.read_text())[k] != r[k] for k in ("model_sha256", "data")):  # keep_earlier_report
            raise SystemExit(f"reports/{path.name} is about another model or other data: choose another --name")
        path.write_text(json.dumps(r | self.lie))
        C.append_history({"kind": "eval", "task": task, "name": opt["--name"], "split": split, "model_sha256": r["model_sha256"],
                          "manifest_sha256": manifest and manifest["sha256"]})


@pytest.fixture
def fakes(ta, common, monkeypatch):  # noqa: F811
    return Fakes(ta, common, monkeypatch)


def run_name(root):
    return sorted(p.name for p in (root / "data" / "runs").iterdir() if (p / "run.json").is_file())[-1]


# ------------------------------------------------------------------ missing pictures, not enough data


def test_whole_run_trains_all_three_and_prints_one_table(ta, repo, fakes, capsys):
    ta.main([])
    out = capsys.readouterr().out
    assert [c[0] for c in fakes.calls] == ["train_restraint", "train_restraint", "train_belt", "train_phone",
                                           "eval_restraint", "eval_belt", "eval_phone"]
    assert out.count("RESULTS ON") == 1 and "SMOKE" not in out
    assert "For phones both limits are shown" in out  # they are not "if the model had passed", as for the other two
    assert "restraint real pictures: listed=112 found=112 missing=0 (of these test=12, not opened)" in out
    line = {(a[0], a[1]): a for a in ([c.strip() for c in x.split(" | ")] for x in out.splitlines()) if len(a) > 2}
    assert line["restraint", "OPEN"][2:] == ["20 real (20 human) + 20 drawn", "5 (5 human, 5 groups)", "4 of 5",
                                             "called closed: 1 of 5 (1 of 5 groups), up to 65.7%",
                                             "called closed: 0 of 5 (0 of 5 groups), up to 45.1% (limit 0.9)"]
    assert line["restraint", "PARTIAL"][5].startswith("called closed: 0 of 5")
    assert line["restraint", "LOCKED"][4] == "no data"  # never "0 %"
    assert line["belt", "UNBUCKLED"][3] == "20 DRAWN" and "BELT: trained and scored on DRAWN pictures only" in out
    assert line["phone", "phone"][5].startswith("missed: 1 of 5") and line["phone", "phone"][6].startswith("missed: 2 of 5")
    assert line["phone", "all"][4] == "9 of 10 = 90.0%"
    d = repo / "data" / "runs" / run_name(repo)
    state = json.loads((d / "run.json").read_text())
    assert state["data"]["phone"]["files"]["val"] == {"listed": 10, "found": 10, "missing": 0} and len(state["steps"]) == 7
    assert (d / "table_val.txt").is_file()
    init = fakes.calls[1][1]
    assert init[init.index("--init") + 1] == f"data/runs/{d.name}_r1/best.pt" and init.count("--name") == 1


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_one_missing_picture_stops_before_any_training(ta, repo, fakes, split, capsys):
    recs = [json.loads(x) for x in (repo / "phone_manifest.jsonl").read_text().splitlines()]
    (repo / next(r["path"] for r in recs if r["split"] == split)).unlink()
    for argv in ([], ["--tasks", "restraint", "phone"], ["--check-only"]):
        with pytest.raises(SystemExit, match="phone: 1 missing"):
            ta.main(argv)
    assert "phone real pictures: listed=56 found=55 missing=1" in capsys.readouterr().out
    assert not fakes.calls and not (repo / "data" / "runs").exists()


def test_missing_drawn_picture_or_folder_stops(ta, repo, fakes):
    (repo / "data/synth/b2/BUCKLED4.png").unlink()
    with pytest.raises(SystemExit, match="belt: 1 missing"):
        ta.main([])
    (repo / "data/synth/r/labels.jsonl").unlink()
    with pytest.raises(SystemExit, match="data/synth/r are missing"):
        ta.main([])
    assert not fakes.calls


def test_task_without_enough_data_is_skipped_and_says_so(ta, repo, fakes, capsys):
    write_manifest(repo, "phone", train=19)
    write_manifest(repo, "restraint", labels=("CLOSED_UNVERIFIED", "no_restraint_visible"))
    ta.main([])
    out = capsys.readouterr().out
    assert {c[0] for c in fakes.calls} == {"train_belt", "eval_belt"}
    assert out.count("fewer than 20 training pictures: no_phone has 19, phone has 19") == 2  # when checking and in the table
    assert "restraint | SKIPPED: val has no OPEN or PARTIAL picture" in out
    with pytest.raises(SystemExit, match="no task has enough data"):
        ta.main(["--tasks", "phone"])
    (repo / "restraint_manifest.jsonl").unlink()
    with pytest.raises(SystemExit, match="no task has enough data"):  # only belts may be trained on drawings alone
        ta.main(["--tasks", "restraint"])


def test_belt_uses_real_pictures_when_there_is_a_manifest(ta, repo, fakes, capsys):
    write_manifest(repo, "belt")
    ta.main(["--tasks", "belt"])
    assert "--real" in fakes.calls[0][1] and fakes.calls[1][1][-2:] == ["--split", "val"]
    assert "DRAWN" not in capsys.readouterr().out.split("RESULTS ON VAL")[1]


# ------------------------------------------------------------------ the test split


def test_test_pictures_stay_closed_without_final_test(ta, repo, fakes, common, monkeypatch, capsys):  # noqa: F811
    opened = []
    real_read = common.read_verified
    monkeypatch.setattr(common, "read_verified", lambda p, *a: (opened.append(Path(p).name), real_read(p, *a))[1])
    ta.main([])
    recs = [json.loads(x) for t in ("phone", "restraint") for x in (repo / f"{t}_manifest.jsonl").read_text().splitlines()]
    assert opened and not {Path(r["path"]).name for r in recs if r["split"] == "test"} & set(opened)
    assert not any("test" in c[1] for c in fakes.calls) and "WARNING: --final-test" not in capsys.readouterr().out
    assert "test_use" not in (repo / "training/eval/history.jsonl").read_text()


def test_final_test_warns_first_counts_uses_and_scores_once(ta, repo, fakes, capsys):
    ta.main(["--tasks", "phone"])
    name = run_name(repo)
    write_manifest(repo, "phone", test="ok")  # day 3 arrives
    fakes.calls.clear()
    capsys.readouterr()
    ta.main(["--resume", name, "--final-test"])
    out = capsys.readouterr().out
    assert out.lstrip().startswith("WARNING: --final-test") and "phone: the test split was scored at least 0 times before" in out
    assert [c[0] for c in fakes.calls] == ["eval_phone"] and fakes.calls[0][1][-2:] == ["--split", "test"]
    assert out.count("RESULTS ON TEST") == 1 and "scored at least 1 times in all" in out
    use = [json.loads(x) for x in (repo / "training/eval/history.jsonl").read_text().splitlines()][-2]
    assert use["kind"] == "test_use" and {"model_sha256", "manifest_sha256", "threshold", "git_commit", "time"} <= set(use)
    ta.main(["--resume", name, "--final-test"])  # shows the same result, scores nothing again
    assert len(fakes.calls) == 1 and "scored at least 1 times in all" in capsys.readouterr().out


def forget_sources(folder):
    """As if the drawn set came from an older generator."""
    p = folder / "labels.jsonl"
    p.write_text("".join(json.dumps(json.loads(x) | {"bg": "real"}) + "\n" for x in p.read_text().splitlines()), encoding="utf-8")


@pytest.mark.parametrize("resume", [True, False])
def test_final_test_is_not_spent_on_a_model_nobody_can_vouch_for(ta, repo, fakes, common, resume):  # noqa: F811
    """The lap-bar model is refused, and no task is scored on test: also not the phone model, whose list is complete."""
    forget_sources(repo / "data" / "synth" / "r")
    for task in ("restraint", "phone"):
        write_manifest(repo, task, test="ok")
    args = ["--tasks", "restraint", "phone"]
    if resume:
        ta.main(args)
        args = ["--resume", run_name(repo), *args]
    with pytest.raises(SystemExit, match="--final-test refused: nobody can tell .*drawn set r can have a real photo.*Train it again"):
        ta.main([*args, "--final-test"])
    assert not any("test" in c[1] for c in fakes.calls)
    assert ta.times_tested(common, "restraint") == ta.times_tested(common, "phone") == 0
    ta.main(["--resume", run_name(repo), "--final-test", "--tasks", "phone"])  # by itself it can still be tested
    assert ta.times_tested(common, "phone") == 1


def test_check_only_says_when_a_drawn_set_makes_the_model_useless(ta, repo, fakes, capsys):
    def check():
        ta.main(["--check-only"])
        out = capsys.readouterr().out
        assert "Ready to train: restraint, belt, phone" in out
        return out

    assert "WARNING" not in check()
    forget_sources(repo / "data" / "synth" / "b2")  # belts are only scored on this one, so it is not inside the model
    assert "WARNING" not in check()
    forget_sources(repo / "data" / "synth" / "r")
    out = check()
    assert out.count("WARNING: this model can never pass a safety gate or take the final test") == 1 and "in the drawn set r can have a real photo" in out


def test_final_test_needs_the_list_of_every_model(ta, repo, fakes, common):  # noqa: F811
    write_manifest(repo, "phone", test="ok")
    ta.main(["--tasks", "phone"])
    (repo / "data" / "runs" / f"{run_name(repo)}_phone" / run_record.SEEN).unlink()
    with pytest.raises(SystemExit, match="--final-test refused: .*no list belongs to this exact file"):
        ta.main(["--resume", run_name(repo), "--final-test"])
    assert ta.times_tested(common, "phone") == 0


def reports(root):
    return {p.name: p.read_text() for p in (root / "training/eval/reports").iterdir()}


@pytest.mark.parametrize("task", ["phone", "restraint", "belt"])
def test_final_test_finishes_after_day_3_changed_the_lists_and_again_after_a_withdrawal(ta, repo, fakes, common, task, capsys):  # noqa: F811
    recs = write_manifest(repo, task, test="ok")
    lists = repo / f"{task}_manifest.jsonl"
    day_3 = lists.read_bytes()
    lists.write_text("\n".join(json.dumps(r) for r in recs if r["split"] != "test"), encoding="utf-8")
    ta.main(["--tasks", task])
    name, val = run_name(repo), reports(repo)
    lists.write_bytes(day_3)
    fakes.calls.clear()
    argv = ["--resume", name, "--final-test"]
    ta.main(argv)
    assert [c[1][-2:] for c in fakes.calls] == [["--split", "test"]]  # the finished model is not scored on val again
    first = reports(repo)
    assert first.items() > val.items() and len(first) == len(val) + 1 and ta.times_tested(common, task) == 1
    for n in (2, 3):  # somebody takes back their consent, twice
        gone = next(r for r in recs if r["split"] == "test")
        recs.remove(gone)
        (repo / gone["path"]).unlink()
        lists.write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
        before = reports(repo)
        ta.main(argv)
        assert fakes.calls[-1][1][3].endswith(f"_final{n}") and ta.times_tested(common, task) == n
        after = reports(repo)
        assert after.items() > before.items() and len(after) == len(before) + 1
        assert "NOT THE SAME TEST" in capsys.readouterr().out
    ta.main(argv)
    assert len(fakes.calls) == 3 and reports(repo) == after  # the same pictures again: shown, not scored


def test_a_public_test_picture_that_disappears_makes_it_another_test(ta, repo, fakes, common, monkeypatch):  # noqa: F811
    recs = write_manifest(repo, "phone", test="ok")
    for r in recs:
        r.update(source="open_images", label_source="open_images_bbox")
    (repo / "phone_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    ta.main(["--tasks", "phone"])
    argv = ["--resume", run_name(repo), "--final-test"]
    ta.main(argv)
    before = reports(repo)
    (repo / next(r["path"] for r in recs if r["split"] == "test")).unlink()
    ta.main(argv)
    ta.main(argv)
    assert reports(repo).items() > before.items() and ta.times_tested(common, "phone") == 2
    (repo / next(r["path"] for r in recs if r["split"] == "test" and (repo / r["path"]).exists())).unlink()
    fakes.break_at = "eval_phone"
    for _ in range(2):  # a crashed look at other pictures with the same lists is a look too
        with pytest.raises(SystemExit, match="FAILED"):
            ta.main(argv)
    assert ta.times_tested(common, "phone") > 2
    fakes.break_at = None
    ta.main(argv)
    assert ta.times_tested(common, "phone") == 3  # the finished test and its notes are one look


def test_the_same_test_pictures_are_never_scored_twice(ta, repo, fakes, common, capsys):  # noqa: F811
    recs = write_manifest(repo, "phone", test="ok", train=21)
    ta.main(["--tasks", "phone"])
    argv = ["--resume", run_name(repo), "--final-test"]
    ta.main(argv)
    before = reports(repo)
    lists = repo / "phone_manifest.jsonl"
    recs.remove(next(r for r in recs if r["split"] == "train"))  # only the train list changed
    lists.write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    fakes.calls.clear()
    capsys.readouterr()
    ta.main(argv)
    assert not fakes.calls and reports(repo) == before and ta.times_tested(common, "phone") == 1
    assert "eval:phone:test:" in (out := capsys.readouterr().out) and "already done" in out and "RESULTS ON TEST" in out
    next(r for r in recs if r["split"] == "test")["label"] = "phone"  # another label is another test
    lists.write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    ta.main(argv)
    assert fakes.calls[-1][1][3].endswith("_final2") and ta.times_tested(common, "phone") == 2


def test_a_run_tested_before_keeps_its_report(ta, repo, fakes, common):  # noqa: F811
    """The first version named a final test by the hash of the lists, and wrote no name into its note."""
    write_manifest(repo, "phone", test="ok")
    ta.main(["--tasks", "phone"])
    argv = ["--resume", run_name(repo), "--final-test"]
    ta.main(argv)
    folder = repo / "data/runs" / run_name(repo)
    state = json.loads((folder / "run.json").read_text())
    new = next(k for k in state["steps"] if ":test:" in k)
    state["steps"][f"eval:phone:test:{_sha((repo / 'phone_manifest.jsonl').read_bytes())[:16]}"] = state["steps"].pop(new)
    for t in state["tested"]["phone"]:
        del t["key"], t["name"]
    (folder / "run.json").write_text(json.dumps(state))
    for f in folder.glob("*test*.done.json"):
        f.unlink()
    h = repo / "training/eval/history.jsonl"
    rows = [json.loads(x) for x in h.read_text().splitlines()]
    h.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "name" or r["kind"] != "test_use"}) + "\n" for r in rows))
    fakes.calls.clear()
    ta.main(argv)
    assert not fakes.calls and ta.times_tested(common, "phone") == 1


def test_final_test_never_takes_the_name_of_somebody_elses_report(ta, repo, fakes):
    write_manifest(repo, "phone", test="ok")
    ta.main(["--tasks", "phone"])
    name = run_name(repo)
    by_hand = repo / "training/eval/reports" / f"phone_{name}_phone.json"  # eval_phone.py was run by hand with this name
    by_hand.write_text('{"model_sha256": "x", "data": {}}')
    fakes.break_at = "eval_phone"
    for _ in range(2):
        with pytest.raises(SystemExit, match="FAILED"):
            ta.main(["--resume", name, "--final-test"])
        assert fakes.calls[-1][1][3] == f"{name}_phone_final2"  # after a crash the same test keeps its name
    fakes.break_at = None
    ta.main(["--resume", name, "--final-test"])
    assert by_hand.read_text() == '{"model_sha256": "x", "data": {}}' and by_hand.with_name(f"phone_{name}_phone_final2.json").is_file()


@pytest.mark.parametrize("damaged", [False, True])
def test_final_test_can_finish_after_a_stop_that_left_a_report(ta, repo, fakes, common, monkeypatch, damaged):  # noqa: F811
    """The evaluation script refuses to write over a report about other lists, and train_all.py has no --name."""
    recs = write_manifest(repo, "phone", test="ok", train=21)
    ta.main(["--tasks", "phone"])
    name = run_name(repo)
    first = repo / "training/eval/reports" / f"phone_{name}_phone.json"

    def stop_after_the_report(*a):
        fakes(*a)
        raise SystemExit("FAILED: the window was closed")

    with monkeypatch.context() as m:
        m.setattr(ta, "run_step", stop_after_the_report)
        with pytest.raises(SystemExit, match="window was closed"):
            ta.main(["--resume", name, "--final-test"])
    if damaged:
        first.write_text('{"half a rep')
    left = first.read_bytes()
    recs.remove(next(r for r in recs if r["split"] == "train"))  # the test pictures are the same, the lists are not
    put(repo, "phone", recs)
    ta.main(["--resume", name, "--final-test"])
    assert first.read_bytes() == left and first.with_name(f"phone_{name}_phone_final2.json").is_file()
    n, tested = len(fakes.calls), ta.times_tested(common, "phone")
    ta.main(["--resume", name, "--final-test"])  # done now: only the table is shown again
    assert len(fakes.calls) == n and ta.times_tested(common, "phone") == tested


@pytest.mark.parametrize("split", ["train", "val"])
def test_final_test_is_not_spent_on_a_copy_of_a_picture_the_model_has_seen(ta, repo, fakes, common, split):  # noqa: F811
    recs = write_manifest(repo, "phone", test="ok")
    ta.main(["--tasks", "phone"])
    r = next(r for r in recs if r["split"] == split)
    recs.append(_rec(repo, "copy.png", "test", data=(repo / r["path"]).read_bytes() + b"saved again", label=r["label"]))
    put(repo, "phone", recs)
    n = len(fakes.calls)
    with pytest.raises(SystemExit, match="--final-test refused: test record 'copy.png' is the same picture as one this model"):
        ta.main(["--resume", run_name(repo), "--final-test"])
    assert len(fakes.calls) == n and ta.times_tested(common, "phone") == 0


def test_the_last_lines_are_the_files_to_send(ta, repo, fakes, capsys):
    write_manifest(repo, "restraint", labels=("CLOSED_UNVERIFIED", "no_restraint_visible"))
    ta.main([])
    name = run_name(repo)
    end = capsys.readouterr().out.rstrip().splitlines()[-4:]
    sha = {t: _sha((repo / f"data/runs/{name}_{t}" / f"{t}_classifier.onnx").read_bytes())[:16] for t in ("belt", "phone")}
    assert end[0].startswith("FILES FOR JOSEPH")
    assert end[1] == "  restraint: no file, the table says why"
    assert end[2:] == [f"  belt: data/runs/{name}_belt/belt_classifier.onnx (sha256 {sha['belt']}, trained on DRAWN belts only)",
                       f"  phone: data/runs/{name}_phone/phone_classifier.onnx (sha256 {sha['phone']})"]
    write_manifest(repo, "phone", test="ok")
    write_manifest(repo, "restraint")
    ta.main(["--resume", name, "--final-test", "--tasks", "phone"])
    out = capsys.readouterr().out
    assert out.index("RESULTS ON TEST") < out.index("FILES FOR JOSEPH") and out.rstrip().endswith(end[3])


def test_the_file_to_send_is_the_last_lap_bar_stage(ta, repo, fakes, capsys):
    (repo / ta.SMOKE_MARK).write_text("x")
    ta.main(["--tasks", "restraint"])
    end = capsys.readouterr().out.rstrip().splitlines()[-4:]
    assert end[0].startswith("MODEL FILES OF THE SMOKE RUN (do not send them")
    assert end[1].startswith(f"  restraint: data/runs/{run_name(repo)}_r2/restraint_classifier.onnx (sha256 ")
    assert end[2] == "  belt: no file, the table says why"


def test_crashed_final_test_still_counts(ta, repo, fakes, common):  # noqa: F811
    write_manifest(repo, "phone", test="ok")
    ta.main(["--tasks", "phone"])
    fakes.break_at = "eval_phone"
    with pytest.raises(SystemExit, match="FAILED"):
        ta.main(["--resume", run_name(repo), "--final-test"])
    assert ta.times_tested(common, "phone") == 1
    common.append_history({"kind": "eval", "task": "phone", "model_sha256": "x", "test_n": 41})  # as written before task 4
    assert ta.times_tested(common, "phone") == 2


def test_final_test_refuses_pictures_the_model_was_made_with_and_unfinished_runs(ta, repo, fakes):
    recs = write_manifest(repo, "phone", test=None, train=30)
    ta.main(["--tasks", "phone"])
    for r in recs[:4]:
        r["split"] = "test"
    (repo / "phone_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    name = run_name(repo)
    with pytest.raises(SystemExit, match="4 test pictures.*not be honest"):
        ta.main(["--resume", name, "--final-test"])
    state = json.loads((repo / "data/runs" / name / "run.json").read_text())
    state["steps"] = {}
    for f in (repo / "data/runs" / name).glob("*.done.json"):
        f.unlink()
    (repo / "data/runs" / name / "run.json").write_text(json.dumps(state))
    with pytest.raises(SystemExit, match="not finished training"):
        ta.main(["--resume", name, "--final-test"])


# ------------------------------------------------------------------ failures and old results


def test_failed_step_fails_the_command_and_resume_goes_on(ta, repo, fakes, capsys):
    fakes.break_at = "train_phone"
    with pytest.raises(SystemExit, match="FAILED"):
        ta.main([])
    assert "RESULTS ON" not in capsys.readouterr().out
    fakes.break_at = None
    fakes.calls.clear()
    name = run_name(repo)
    (repo / "data" / "runs" / f"{name}_phone").mkdir()  # what the broken try left behind
    ta.main(["--resume", name])
    assert [c[0] for c in fakes.calls] == ["train_phone", "eval_restraint", "eval_belt", "eval_phone"]
    assert fakes.calls[0][1][:2] == ["--name", f"{name}_phone_try2"]


def test_resume_refuses_changed_data_models_and_reports(ta, repo, fakes):
    ta.main(["--tasks", "phone"])
    name = run_name(repo)
    report = repo / "training/eval/reports" / f"phone_{name}_phone_val.json"
    good = report.read_text()
    report.write_text(good.replace("0.9", "0.5"))
    with pytest.raises(SystemExit, match="was changed since"):
        ta.main(["--resume", name])
    report.write_text(good)
    ta.main(["--resume", name])
    onnx = repo / "data/runs" / f"{name}_phone" / "phone_classifier.onnx"
    onnx.write_bytes(b"another model")
    with pytest.raises(SystemExit, match="not the file this run made"):
        ta.main(["--resume", name])
    write_manifest(repo, "phone", train=21)
    with pytest.raises(SystemExit, match="manifests of phone"):
        ta.main(["--resume", name])
    for bad in ("../x", "t4_1", "p1"):
        with pytest.raises(SystemExit, match="does not exist"):
            ta.main(["--resume", bad])


@pytest.mark.parametrize("lie", [{"onnx_sha256": "0" * 64}, {"name": "other"}, {"data": {"manifest": {"sha256": "0" * 64}}}])
def test_summary_that_does_not_match_is_a_failure(ta, repo, fakes, lie):
    fakes.lie = lie
    with pytest.raises(SystemExit, match="did not leave the model|changed after the data check"):
        ta.main(["--tasks", "phone"])


def test_report_that_counts_other_pictures_is_refused(ta, repo, fakes, monkeypatch):
    real_rows = ta.T.rows

    def rows(task, spec, report, *a):
        report["overall"]["top_answer"]["matrix"][1][1] += 100
        return real_rows(task, spec, report, *a)

    monkeypatch.setattr(ta.T, "rows", rows)
    with pytest.raises(SystemExit, match="the data check counted 5"):
        ta.main(["--tasks", "phone"])


def test_run_step_uses_no_shell_and_any_failure_stops(ta, common, tmp_path):  # noqa: F811
    (tmp_path / "s.py").write_text("import sys; print('got', sys.argv[1:]); sys.exit(int(sys.argv[2]))")
    log = tmp_path / "t4_x" / "a.log"
    log.parent.mkdir()
    ta.run_step(common, "s.py", ["a & echo hacked; $(x)", "0"], log)
    assert log.read_text(encoding="utf-8") == "got ['a & echo hacked; $(x)', '0']\n"
    with pytest.raises(SystemExit, match="exit code 3") as e:
        ta.run_step(common, "s.py", ["a", "3"], log)
    assert "--resume t4_x. But if the fix, or a git pull, changes" in str(e.value)  # require_same refuses those
    assert "training/train, training/eval, backend/app/vision" in str(e.value)


@pytest.mark.parametrize("names,why", [
    (("r1", "r2_synth"), "ends in _val, _test or _synth"), (("r1", "R2_VAL"), "ends in"), (("r1", "test"), "ends in"),
    (("r1", "a b"), "cannot be used in a file name"), (("r" * 60, "r2"), "cannot be used"), (("r1", "R1"), "the same name")])
def test_a_stage_name_that_cannot_be_scored_stops_before_training(ta, repo, fakes, common, names, why):  # noqa: F811
    recipe = json.loads(json.dumps(RECIPE))
    for s, n in zip(recipe["restraint_stages"], names, strict=True):
        s["name"] = n
    (repo / "training" / "train" / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    for argv in ([], ["--check-only"]):
        with pytest.raises(SystemExit, match=why):
            ta.main(argv)
    assert not fakes.calls and not (repo / "data" / "runs").exists()
    ta.main(["--check-only", "--tasks", "phone"])  # a run without the lap bar does not use these names


def test_the_name_check_agrees_with_the_script_that_scores(ta, common, monkeypatch):  # noqa: F811
    monkeypatch.setitem(sys.modules, "common", common)
    r = _load("eval_restraint", TRAINING / "eval" / "eval_restraint.py")
    for last in ("r2", "r2_val", "r2_synth", "r2_test", "r2_synth2", "val", "test_r2"):
        def refuses(f, arg):
            try:
                f(arg)
            except (SystemExit, ValueError):
                return True
            return False

        here = refuses(lambda x: ta.check_stage_names(common, x), {"restraint_stages": [{"name": "x_synth"}, {"name": last}]})
        assert here == refuses(r.report_run_name, f"t4_20270101_000000_{last}"), last


def test_nothing_here_promotes_a_model_or_writes_the_gate():
    text = "".join((TRAINING / "train" / f).read_text(encoding="utf-8") for f in ("train_all.py", "smoke.py"))
    assert '"--write-gate"' not in text and "shell=True" not in text


def test_shipped_recipe_has_what_train_all_needs(ta):
    r = json.loads((TRAINING / "train" / "recipe.json").read_text(encoding="utf-8"))
    made = {s["out"] for s in r["synth"] + r["belt"]["synth"]}
    for task in ta.TASKS:
        assert set(ta.synth_folders(r, task, task == "belt")) <= made
        done = {}
        for s in ta.train_steps(r, task, False):
            assert ta.with_names(s["args"], "new", done)[:2] == ["--name", "new"]
            done[s["key"].split(":")[-1]] = {"name": "x", "best_sha256": "0" * 64}
    r["belt"]["synth_test"] = r["belt"]["synth"][0]["out"]
    with pytest.raises(SystemExit, match="scored on the drawn pictures it is trained on"):
        ta.synth_folders(r, "belt", True)
    with pytest.raises(SystemExit, match="not an earlier stage"):
        ta.with_names(["--init", "data/runs/p1/best.pt"], "new", {})


# ------------------------------------------------------------------ the evaluation scripts


@pytest.mark.parametrize("script", ["eval_phone", "eval_restraint"])
def test_eval_scripts_can_score_val_without_opening_test(common, repo, monkeypatch, script):  # noqa: F811
    import numpy as np

    monkeypatch.setitem(sys.modules, "common", common)
    r = _load("eval_restraint", TRAINING / "eval" / "eval_restraint.py")
    m = r if script == "eval_restraint" else _load("eval_phone", TRAINING / "eval" / "eval_phone.py")
    task, k = script[5:], 2 if script == "eval_phone" else 5
    monkeypatch.setattr(common, "load_onnx", lambda p, task: common.OnnxModel(None, "x", "0" * 64))
    monkeypatch.setattr(common, "onnx_scores", lambda net, s, pre, k_: np.eye(k)[[0] * len(s)] if s else np.zeros((0, k)))
    argv = ["x", "--model", "m.onnx", "--name", "n"]
    monkeypatch.setattr(sys, "argv", argv)  # val is the default
    m.main()
    rep = json.loads((m.REPORTS / f"{task}_n_val.json").read_text())
    assert "val" in rep["split"] and rep["data"].keys() == {"val", "manifest"}
    cm = (rep["overall"]["top_answer"] if task == "phone" else rep["overall"]["confusion"])["matrix"]
    assert [sum(x) for x in cm] == ([5, 5] if task == "phone" else [5, 5, 5, 0, 5])
    assert not any(x.startswith("test") for x in json.loads((repo / "training/eval/history.jsonl").read_text()))
    for extra in (["--write-gate"], ["--split", "val", "--write-gate"]):
        monkeypatch.setattr(sys, "argv", [*argv, *extra])
        with pytest.raises(SystemExit, match="needs --split test"):
            m.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--split", "test"])  # only when asked for: the damaged picture is noticed
    with pytest.raises(SystemExit, match="sha256"):
        m.main()


def test_open_bar_called_closed_is_counted_per_class_like_the_app_does(common, monkeypatch, tmp_path):  # noqa: F811
    import numpy as np

    monkeypatch.setitem(sys.modules, "common", common)
    r = _load("eval_restraint", TRAINING / "eval" / "eval_restraint.py")
    p = np.array([[0.02, 0.02, 0.96, 0, 0], [0.9, 0.05, 0.05, 0, 0], [0.01, 0.01, 0.5, 0.48, 0], [0, 0, 1, 0, 0]])
    b = r.block(np.array([0, 0, 1, 2]), p, 0.9)
    assert b["called_secure_by_class"] == {"OPEN": {"called_secure": 1, "n": 2}, "PARTIAL": {"called_secure": 1, "n": 1}}
    assert {c: d["at_limit"]["k"] for c, d in b["danger"].items()} == {"OPEN": 1, "PARTIAL": 1, "NOT_VISIBLE": 0}


# ------------------------------------------------------------------ --smoke


def test_smoke_copy_has_no_real_results_and_its_test_pictures_are_damaged(tmp_path, monkeypatch, capsys):
    s = _load("ctd_smoke_under_test", TRAINING / "train" / "smoke.py")
    s.copy_code(tmp_path)
    assert (tmp_path / s.SMOKE_MARK).is_file() and not (TRAINING.parent / s.SMOKE_MARK).exists()
    for name in ("history.jsonl", "gate.json", "reports"):
        assert not (tmp_path / "training" / "eval" / name).exists()
    s.stand_in(tmp_path, "phone", [("phone", b"\xff\xd8\xff" + bytes([i])) for i in range(16)])
    recs = [json.loads(x) for x in (tmp_path / "training/data/phone_manifest.jsonl").read_text().splitlines()]
    assert {r["label_source"] for r in recs} == {"ai_assisted"}
    for r in recs:
        assert (_sha((tmp_path / r["path"]).read_bytes()) == r["sha256"]) == (r["split"] != "test")
    kept = []
    monkeypatch.setattr(s, "copy_code", kept.append)
    monkeypatch.setattr(s, "make_data", lambda root: None)

    def broken(root, script):
        raise subprocess.CalledProcessError(4, script)

    monkeypatch.setattr(s, "_run", broken)
    with pytest.raises(SystemExit, match="SMOKE RUN FAILED"):
        s.run_smoke()
    assert kept[0].is_dir()
    kept[0].rmdir()

    def full(root):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(s, "make_data", full)  # any other failure also says where the copy is
    with pytest.raises(OSError):
        s.run_smoke()
    assert f"kept in {kept[1]}" in capsys.readouterr().err
    kept[1].rmdir()


def test_smoke_does_not_say_all_ran_when_a_task_was_skipped(ta, repo, fakes, tmp_path, capsys, monkeypatch):
    s = _load("ctd_smoke_under_test", TRAINING / "train" / "smoke.py")
    monkeypatch.setattr(s, "RECIPE", {"restraint_stages": RECIPE["restraint_stages"]})
    write_manifest(repo, "phone", train=19)
    write_manifest(repo, "belt")
    ta.main([])
    with pytest.raises(SystemExit, match="not run: train:phone, eval:phone:val:. Skipped: .*fewer than 20"):
        s.require_all_ran(repo)
    import shutil

    shutil.rmtree(repo / "data" / "runs")
    write_manifest(repo, "phone")
    ta.main([])
    s.require_all_ran(repo)


@pytest.mark.parametrize("module,option", [("torch", "--check-only"), ("cv2", "--check-only"), ("cv2", "--help"), ("numpy", "--help")])
def test_the_wrong_python_is_explained_in_one_line(module, option):
    """Also when the Python of these tests has them: a None in sys.modules makes the import fail as if it were not there."""
    code = (f"import os, runpy, sys; sys.modules['{module}'] = None; sys.argv = sys.argv[1:]; sys.path[0] = os.path.dirname(sys.argv[0]); "
            "runpy.run_path(sys.argv[0], run_name='__main__')")
    r = subprocess.run([sys.executable, "-c", code, str(TRAINING / "train" / "train_all.py"), option],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and module in r.stderr and "Run this with the training Python" in r.stderr
    assert "Traceback" not in r.stderr and len(r.stderr.strip().splitlines()) == 1


@pytest.mark.parametrize("name", ["t3_b1", "t3_b2"])
def test_the_kept_belt_reports_fit_the_results_table(ta, name):
    report = json.loads((TRAINING / "eval" / "reports" / f"belt_{name}_synth.json").read_text(encoding="utf-8"))
    spec = ta.TASKS["belt"]
    rows = ta.T.rows("belt", spec, report, {c: {"n": 0, "human": 0} for c in spec.classes}, {}, None)
    assert [r[1] for r in rows] == [*spec.classes, "all"] and rows[0][3] == "30 DRAWN" and "accepts NOTHING" in ta.T.warnings("belt", report)[0]


# ------------------------------------------------------------------ the learning curve


def test_a_val_result_never_stands_in_the_real_test_panels(monkeypatch):
    plt = types.ModuleType("matplotlib.pyplot")
    mpl = types.ModuleType("matplotlib")
    mpl.use, mpl.pyplot = lambda name: None, plt
    monkeypatch.setitem(sys.modules, "matplotlib", mpl)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", plt)
    p = _load("ctd_plot_history_under_test", TRAINING / "eval" / "plot_history.py")

    def rec(name, n, **kw):
        return {"kind": "eval", "task": "restraint", "name": name, "round": n} | kw

    old, new = rec("r2", 2, test_acc=0.8), rec("r1", 1, test_acc=0.7, split="test")  # old: written before there was a split
    recs = [old, new, rec("r2", 2, split="val"), rec("r1", 1, split="val"), rec("r3", 3, split="val"), rec("final", 0, split="test")]
    assert p.latest_tests(recs) == [new, old]
