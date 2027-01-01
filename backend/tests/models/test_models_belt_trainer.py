"""Task 3: the class table, the 95 % limit, the belt evaluation and its gate entry, and (only where torch is
installed) one real training run on made-up pictures that ends in the app loading the model."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_models_training_data_safety import (  # noqa: F401 (common is a fixture)
    _load,
    _model,
    _png,
    _rec,
    common,
    write_history,
)

from app.domain.models import BeltState
from app.vision import belt as B
from app.vision import phone_classifier as P
from app.vision import restraint as R
from app.vision.model_table import ModelSpec, gate_entry_hash, sha256_of, verify
from app.vision.overlay import seat_readings
from app.vision.phone_classifier import preprocess_phone_crop
from app.vision.restraint import RESTRAINT_CLASSES_V2

TRAINING = Path(__file__).resolve().parents[3] / "training"
T = _load("ctd_tasks_under_test", TRAINING / "train" / "tasks.py").TASKS
M = _load("ctd_metrics_under_test", TRAINING / "eval" / "metrics.py")

# scores = brightness * w + b on a grey crop: dark pictures read UNBUCKLED, bright ones BUCKLED
GOOD = ([-9, 9, 0], [0, 0, 0])
SWAPPED = ([9, -9, 0], [0, 0, 0])
DARK, BRIGHT = 10, 245
MID = 115  # reads NOT_VISIBLE or unsure, never BUCKLED at 0.9


# ------------------------------------------------------------------ class table and limit


def test_class_orders_are_the_ones_the_app_reads():
    assert T["belt"].classes == tuple(c.value for c in B.BELT_CLASSES) and T["belt"].onnx == B.BELT_MODEL_FILE
    assert T["belt"].label_map == {"UNBUCKLED": 0, "BUCKLED": 1, "no_belt_visible": 2}
    assert (T["belt"].unsafe, T["belt"].secure) == ([0], [1])
    # the app calls the lap bar's fifth score UNKNOWN; the first four names are the same
    assert T["restraint"].classes[:4] == tuple(c.value for c in RESTRAINT_CLASSES_V2)[:4]
    assert T["phone"].classes == ("no_phone", "phone")
    for t in T.values():
        assert set(t.label_map.values()) == set(range(len(t.classes))) and not set(t.unsafe) & set(t.secure)
        assert "unsure" not in t.label_map


def test_common_uses_the_table(common):  # noqa: F811
    assert common.R_LABEL_MAP is common.TASKS["restraint"].label_map and common.R_UNSAFE == [0, 1]
    assert common.PREPROCESS["belt"] is B.preprocess_belt_crop and common.PREPROCESS["phone"] is preprocess_phone_crop
    with pytest.raises(KeyError):
        common.load_real("belts")  # a misspelt task used to be read as phone


def test_upper95():
    assert round(M.upper95(0, 200), 4) == 0.0149 and round(M.upper95(1, 200), 4) == 0.0235
    assert round(M.upper95(0, 598), 4) == 0.0050
    assert M.upper95(0, 0) is None and M.upper95(5, 5) == 1.0
    assert M.upper95(0, 1) == pytest.approx(0.95)
    for k, n in ((0, 7), (3, 40), (150, 200), (199, 200), (30, 20000)):
        u = M.upper95(k, n)
        tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                            + j * math.log(u) + (n - j) * math.log1p(-u)) for j in range(k + 1))
        assert k / n < u < 1 and tail == pytest.approx(0.05, abs=1e-6)
    for bad in ((-1, 5), (6, 5), (0.5, 5), (True, 5), (0, float("nan"))):
        with pytest.raises(ValueError):
            M.upper95(*bad)


# ------------------------------------------------------------------ evaluation and gate


@pytest.fixture
def ev(common, tmp_path, monkeypatch):  # noqa: F811
    pytest.importorskip("onnxruntime")
    monkeypatch.setitem(sys.modules, "common", common)
    monkeypatch.setitem(sys.modules, "eval_restraint", None)
    r = _load("eval_restraint", TRAINING / "eval" / "eval_restraint.py")
    monkeypatch.setattr(r, "GATE", tmp_path / "gate.json")
    monkeypatch.setitem(sys.modules, "eval_belt", None)
    e = _load("eval_belt", TRAINING / "eval" / "eval_belt.py")
    monkeypatch.setattr(e, "REPORTS", tmp_path / "reports")
    return types.SimpleNamespace(m=e, C=common, dir=tmp_path, gate=tmp_path / "gate.json")


def _crops(ev, *groups):
    """(count, brightness, label, split[, extra keys]) -> made-up pictures and a belt manifest"""
    recs = []
    for n, v, label, split, *kw in groups:
        for _ in range(n):
            i = len(recs)
            recs.append(_rec(ev.dir, f"i{i}.png", split, data=_png(v, i), label=label, **(kw[0] if kw else {})))
    _write(ev, recs)
    return recs


def _write(ev, recs):
    (ev.dir / "belt_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")


def _run(ev, monkeypatch, model, *extra, history=True):
    if history and "--write-gate" in extra:
        write_history(ev, model, "belt")
    monkeypatch.setattr(sys, "argv", ["x", "--model", str(model), "--name", "t", *extra])
    ev.m.main()


def _gate(ev, monkeypatch, model):
    _run(ev, monkeypatch, model, "--split", "test", "--write-gate")
    return json.loads(ev.gate.read_text())["models"]["belt_classifier.onnx"]


def _app_gate(ev, monkeypatch, model):
    """What the app decides about this entry when the model and the entry are pinned."""
    sha = ev.C.sha256_file(model)
    pin = gate_entry_hash(json.loads(ev.gate.read_text())["models"][B.BELT_MODEL_FILE])
    monkeypatch.setitem(B.LOCAL_BY_FILENAME, B.BELT_MODEL_FILE, types.SimpleNamespace(sha256=sha, gate_entry_sha256=pin))
    return B.belt_gate(ev.dir / B.BELT_MODEL_FILE, ev.gate, file_sha256=sha)


VAL = (3, DARK, "UNBUCKLED", "val")
HIDDEN = (2, MID, "no_belt_visible", "test")  # the gate needs some


def test_good_model_on_enough_human_crops_passes_here_and_in_the_app(ev, monkeypatch, capsys):
    m = _model(ev.dir / "m.onnx", *GOOD)
    _crops(ev, VAL, (200, DARK, "UNBUCKLED", "test"), (3, BRIGHT, "BUCKLED", "test"), HIDDEN)
    e = _gate(ev, monkeypatch, m)
    assert e["passed"] and _app_gate(ev, monkeypatch, m).passed
    assert (e["n_human_test"], e["n_human_unbuckled"], e["false_buckled_human"], e["threshold"]) == (205, 200, 0, 0.9)
    assert (e["n_human_not_visible"], e["not_visible_called_buckled_human"], e["refused_because"]) == (2, 0, []) and e["n_human_unbuckled_groups"] == 200
    assert e["model_sha256"] == ev.C.sha256_file(m) and e["manifest_sha256"] and e["per_crop_results_sha256"]
    assert len(e["seen_sha256"]) == 64  # the list of what the model was trained on
    out = [x for x in capsys.readouterr().out.splitlines() if not x.startswith("belt ")]  # after the loader's file counts
    assert out[0] == ("FALSE BUCKLED, real test, human labels: 0 of 200 crops, up to 1.49%; "
                      "0 of 200 independent groups, up to 1.49%")
    assert out[-1] == "PASSED"


def test_gate_refuses_a_trained_day_that_was_moved_to_test(ev, monkeypatch):
    """The attack: train on day1, mark day1 as test, write a gate. Nothing in the manifest itself is wrong."""
    m = _model(ev.dir / "m.onnx", *GOOD)
    recs = _crops(ev, VAL, (200, DARK, "UNBUCKLED", "train"), (3, BRIGHT, "BUCKLED", "train"), (2, MID, "no_belt_visible", "train"))
    write_history(ev, m, "belt")
    _write(ev, [r | {"split": "test"} if r["split"] == "train" else r for r in recs])
    with pytest.raises(SystemExit, match="refused: belt: 205 test pictures"):
        _run(ev, monkeypatch, m, "--split", "test", "--write-gate", history=False)
    assert not ev.gate.exists()


def test_class_order_swap_fails(ev, monkeypatch):
    m = _model(ev.dir / "m.onnx", *SWAPPED)
    _crops(ev, VAL, (200, DARK, "UNBUCKLED", "test"))
    e = _gate(ev, monkeypatch, m)
    assert not e["passed"] and e["false_buckled_human"] == 200 and not _app_gate(ev, monkeypatch, m).passed


def test_model_that_fails_val_at_every_threshold_fails_even_with_a_clean_test(ev, monkeypatch, capsys):
    m = _model(ev.dir / "m.onnx", *GOOD)
    _crops(ev, (1, BRIGHT, "UNBUCKLED", "val"), (200, DARK, "UNBUCKLED", "test"))
    e = _gate(ev, monkeypatch, m)
    assert not e["passed"] and e["false_buckled_human"] == 0 and e["threshold"] is None
    assert capsys.readouterr().out.splitlines()[-1] == "NOT PASSED"
    g = _app_gate(ev, monkeypatch, m)
    assert not g.passed and "malformed" in g.reason


@pytest.mark.parametrize("val", ["only buckled", "empty", "one, not checked by a person", "public ones, gone"])
def test_limit_that_was_never_tried_on_an_open_belt_is_not_passed(ev, monkeypatch, capsys, val):
    m = _model(ev.dir / "m.onnx", *GOOD)
    more = {"only buckled": [(3, BRIGHT, "BUCKLED", "val")], "empty": [],
            "one, not checked by a person": [(1, DARK, "UNBUCKLED", "val", {"label_source": "ai_assisted"})],
            "public ones, gone": [(3, BRIGHT, "BUCKLED", "val"), (2, DARK, "UNBUCKLED", "val", {
                "label_source": "ai_assisted", "source": "wikimedia_commons"})]}[val]
    recs = _crops(ev, *more, (200, DARK, "UNBUCKLED", "test"), (3, BRIGHT, "BUCKLED", "test"), HIDDEN)
    if val.startswith("public"):
        for r in recs[3:5]:
            (ev.dir / r["path"]).unlink()
    e = _gate(ev, monkeypatch, m)
    out = capsys.readouterr().out.splitlines()
    assert e["false_buckled_human"] == 0 and e["n_human_unbuckled"] == 200  # all that the app counts is fine
    if val.startswith("one"):  # the documented rule: at least 0.95, and it can pass
        assert e["passed"] and e["threshold"] == 0.95 and out[-1] == "PASSED"
        return
    assert out[-1] == "NOT PASSED" and e["refused_because"] == ["real val has no UNBUCKLED crops, so no threshold was shown to work"]
    assert not e["passed"] and e["threshold"] is None and not _app_gate(ev, monkeypatch, m).passed


@pytest.mark.parametrize("source", ["ai_assisted", "open_images_bbox", "staged"])
def test_labels_a_person_did_not_check_never_count(ev, monkeypatch, source):
    m = _model(ev.dir / "m.onnx", *GOOD)
    _crops(ev, VAL, (199, DARK, "UNBUCKLED", "test"), (30, DARK, "UNBUCKLED", "test", {"label_source": source}))
    e = _gate(ev, monkeypatch, m)
    assert not e["passed"] and e["n_human_unbuckled"] == e["n_human_test"] == 199
    assert not _app_gate(ev, monkeypatch, m).passed


def test_val_and_train_crops_never_count(ev, monkeypatch):
    m = _model(ev.dir / "m.onnx", *GOOD)
    _crops(ev, (210, DARK, "UNBUCKLED", "val"), (5, DARK, "UNBUCKLED", "train"), (2, DARK, "UNBUCKLED", "test"))
    e = _gate(ev, monkeypatch, m)
    assert not e["passed"] and e["n_human_test"] == 2
    for extra in (["--write-gate"], ["--split", "val", "--write-gate"], ["--write-gate", "--split", "test", "--synth", "x"]):
        ev.gate.unlink(missing_ok=True)
        with pytest.raises(SystemExit, match="needs --split test"):
            _run(ev, monkeypatch, m, *extra)
        assert not ev.gate.exists()


def test_forged_manifests_are_refused(ev, monkeypatch):
    m = _model(ev.dir / "m.onnx", *GOOD)

    def refused(match, *recs):
        _write(ev, recs)
        with pytest.raises(SystemExit, match=match):
            _gate(ev, monkeypatch, m)
        assert not ev.gate.exists()

    v, a, b = _crops(ev, (1, DARK, "UNBUCKLED", "val"), (2, DARK, "UNBUCKLED", "test"))
    refused("same path", v, a, {**a, "id": "again"})
    refused("same sha256", v, a, {**b, "sha256": a["sha256"]})
    refused("span several splits", v, {**a, "group_id": v["group_id"]}, b)
    refused("unknown label ", v, {**a, "label": "OPEN"})
    synth = ev.dir / "data" / "synth" / "s.png"
    synth.parent.mkdir(parents=True)
    synth.write_bytes(_png(DARK, 99))
    refused("leaves", v, {**a, "path": "data/synth/s.png", "sha256": ev.C.sha256_file(synth)})
    copy = (ev.dir / a["path"]).read_bytes() + b"x"  # the same picture, one byte longer
    (ev.dir / b["path"]).write_bytes(copy)
    refused("same picture", v, a, {**b, "sha256": ev.C.hashlib.sha256(copy).hexdigest()})
    tiny = cv2.imencode(".png", np.zeros((1, 1, 3), np.uint8))[1].tobytes()
    (ev.dir / b["path"]).write_bytes(tiny)
    refused("too small", v, a, {**b, "sha256": ev.C.hashlib.sha256(tiny).hexdigest()})
    (ev.dir / a["path"]).unlink()
    refused("not on this disk", v, a)


def test_no_data_is_not_zero_percent(ev, monkeypatch, capsys):
    m = _model(ev.dir / "m.onnx", *GOOD)
    _run(ev, monkeypatch, m)  # no belt_manifest.jsonl at all
    out = capsys.readouterr().out
    assert out.startswith("FALSE BUCKLED, real val, human labels: no data (0 crops)") and "%" not in out.split("{")[0]
    r = json.loads((ev.dir / "reports" / "belt_t_val.json").read_text())
    assert "called NO crop" not in out and r["threshold"] == 0.95 and r["overall"] == {"n": 0}
    _crops(ev, VAL)
    _run(ev, monkeypatch, m, "--name", "t2")
    assert "called NO crop BUCKLED" in capsys.readouterr().out
    e = _gate(ev, monkeypatch, m)
    assert not e["passed"] and e["n_human_test"] == 0 and e["false_buckled_upper95"] is None
    assert not _app_gate(ev, monkeypatch, m).passed


def test_default_run_does_not_open_test_pictures(ev, monkeypatch):
    recs = _crops(ev, VAL, (2, DARK, "UNBUCKLED", "test"))
    for r in recs[3:]:
        (ev.dir / r["path"]).write_bytes(b"changed")  # opening it would stop the run
    _run(ev, monkeypatch, _model(ev.dir / "m.onnx", *GOOD))
    assert json.loads((ev.dir / "reports" / "belt_t_val.json").read_text())["overall"]["n"] == 3
    with pytest.raises(SystemExit, match="refusing"):
        _run(ev, monkeypatch, _model(ev.dir / "m.onnx", *GOOD), "--split", "test")


def test_model_changed_after_evaluation_is_not_gated(ev, monkeypatch):
    m = _model(ev.dir / "m.onnx", *GOOD)
    _crops(ev, VAL, (200, DARK, "UNBUCKLED", "test"), HIDDEN)
    real, scored = ev.C.onnx_scores, ev.C.sha256_file(m)

    def score_then_swap(*a):
        out = real(*a)
        _model(m, *SWAPPED)
        return out

    monkeypatch.setattr(ev.C, "onnx_scores", score_then_swap)
    e = _gate(ev, monkeypatch, m)
    assert e["passed"] and e["model_sha256"] == scored != ev.C.sha256_file(m)
    g = _app_gate(ev, monkeypatch, m)
    assert not g.passed and "different model file" in g.reason


def test_threshold_comes_from_val_and_unchecked_labels_only_raise_it(ev):
    def thr(rows):
        y, p, s = zip(*rows, strict=True)
        return ev.m.choose_threshold(np.array(y), np.array(p, float), np.array(s))[0]

    sure, low = (0, (0.9, 0.05, 0.05), "human"), (0, (0.04, 0.93, 0.03), "human")
    assert thr([sure]) == 0.9 and thr([sure, low]) == 0.935
    assert thr([(0, (0.9, 0.05, 0.05), "ai_assisted")]) == thr([(1, (0, 1, 0), "human")]) == 0.95
    assert thr([sure, (0, (0.02, 0.97, 0.01), "ai_assisted")]) == 0.975
    assert ev.m.choose_threshold(np.zeros(2, int), np.array([[0.9, 0.1, 0], [0, 1, 0]]), np.array(["human"] * 2))[2] is False
    assert ev.m.choose_threshold(np.zeros(0, int), np.zeros((0, 3)), np.zeros(0, str))[0] == 0.95


def test_counts_what_the_app_decides(ev, monkeypatch):
    called = lambda *p: bool(ev.m.called_buckled(np.array([p]), 0.5)[0])  # noqa: E731
    assert not called(0.5, 0.5, 0.0)  # a tie is UNBUCKLED
    assert called(0.49, 0.51, 0.0) and not called(0.0, 0.5, 0.5 + 1e-9)
    assert not called(float("nan"), 1.0, 0.0) and not ev.m.called_buckled(np.array([[0, 1, 0]]), float("nan")).any()
    ev.gate.write_text(json.dumps({"models": {B.BELT_MODEL_FILE: {
        "model_sha256": "", "seen_sha256": "5" * 64, "threshold": float("nan"), "n_human_test": 400, "n_human_unbuckled": 400, "false_buckled_human": 0}}}))
    m = _model(ev.dir / "m.onnx", *GOOD)
    ev.gate.write_text(ev.gate.read_text().replace('""', f'"{ev.C.sha256_file(m)}"'))
    g = _app_gate(ev, monkeypatch, m)
    assert not g.passed and "malformed" in g.reason
    app, crop = B.OnnxBeltClassifier(m, gate_path=ev.dir / "none.json"), np.full((30, 40, 3), 120, np.uint8)
    _crops(ev, (1, 120, "BUCKLED", "val"))
    p = ev.C.onnx_scores(m, ev.C.load_real("belt", splits=("val",))["val"], ev.C.preprocess_belt_crop, 3)[0]
    assert np.allclose(p, app.probabilities(cv2.imdecode(np.frombuffer(_png(120, 0), np.uint8), 1)), atol=1e-6)
    assert app.classify(crop)[0] in (BeltState.UNBUCKLED, BeltState.NOT_VISIBLE)


def test_groups_are_counted_apart_from_crops(ev, monkeypatch):
    _crops(ev, VAL, (4, BRIGHT, "UNBUCKLED", "test", {"group_id": "day1"}), (6, DARK, "UNBUCKLED", "test", {"group_id": "day2"}))
    e = _gate(ev, monkeypatch, _model(ev.dir / "m.onnx", *GOOD))
    assert (e["false_buckled_human"], e["n_human_unbuckled"], e["false_buckled_groups"], e["n_human_unbuckled_groups"]) == (4, 10, 1, 2)


def test_synthetic_scores_are_named_synthetic(ev, monkeypatch, capsys):
    d = ev.dir / "s1"
    d.mkdir()
    rows = []
    for i, (v, label, mode) in enumerate([(DARK, "UNBUCKLED", "draped"), (BRIGHT, "UNBUCKLED", "near_miss"), (BRIGHT, "BUCKLED", "buckled")]):
        (d / f"{i}.png").write_bytes(_png(v, i))
        rows.append({"path": f"{i}.png", "idx": i, "class": T["belt"].classes.index(label), "label": label, "belt_mode": mode,
                     "sha256": ev.C.sha256_file(d / f"{i}.png")})
    (d / "labels.jsonl").write_text("\n".join(map(json.dumps, rows)))
    _run(ev, monkeypatch, _model(ev.dir / "m.onnx", *GOOD), "--synth", str(d))
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("FALSE BUCKLED, SYNTHETIC crops of s1 (not real accuracy): 1 of 2 crops, up to 97.47%")
    assert "near_miss: 1 of 1" in "".join(out) and not ev.gate.exists()


# ------------------------------------------------------------------ the trainer


def test_trainer_never_opens_test_pictures():
    text = (TRAINING / "train" / "train_belt.py").read_text(encoding="utf-8")
    assert text.count("load_real(") == 1 and 'splits=("train", "val")' in text and 'real["test"]' not in text


def _torch_python() -> str | None:
    """A Python with torch: this one, or the training environment next to this checkout or its main checkout."""
    code = "import torch, torchvision, onnx, onnxruntime"
    common_dir = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=TRAINING,
                                capture_output=True, text=True).stdout.strip()
    roots = [TRAINING] + ([Path(common_dir).parent / "training"] if common_dir else [])
    for py in [Path(sys.executable)] + [r / ".venv" / s for r in roots for s in ("Scripts/python.exe", "bin/python")]:
        if py.is_file() and subprocess.run([str(py), "-c", code], capture_output=True).returncode == 0:
            return str(py)
    return None


def _gate_of_a_trained_model(ev, monkeypatch, main, task, recs, model):
    """After a real training: its list names the model and every picture. A new day gets a gate entry, a trained one does not."""
    def ask(more):
        (ev.dir / f"{task}_manifest.jsonl").write_text("\n".join(map(json.dumps, more)), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["x", "--model", str(model), "--name", "t", "--split", "test", "--write-gate"])
        main()
        return json.loads(ev.gate.read_text())["models"][model.name]

    seen = json.loads((model.parent / "seen.json").read_text(encoding="utf-8"))
    trained, sha = [r for r in recs if r["split"] == "train"], ev.C.sha256_file(model)
    assert seen["known"] and seen["onnx_sha256"] == sha
    assert set(seen["trained"]["sha256"]) == {r["sha256"] for r in trained} and set(seen["sha256"]) == {r["sha256"] for r in recs}
    new_day = [_rec(ev.dir, f"new{i}.png", "test", data=_png(60 + 9 * i, 200 + i), label=r["label"], group_id="a new day")
               for i, r in enumerate(trained[::4])]
    e = ask(recs + new_day)
    assert e["model_sha256"] == sha and e["n_human_test"] == len(new_day) and len(e["seen_sha256"]) == 64
    ev.gate.unlink()
    for change in ({}, {"group_id": "said to be a new day"}):  # the attack: the pictures it learned are its test now
        with pytest.raises(SystemExit, match=f"refused: {task}: {len(trained)} test pictures"):
            ask([r | {"split": "test"} | change if r["split"] == "train" else r for r in recs])
        assert not ev.gate.exists()


def test_fake_pictures_in_belt_model_out_and_the_app_reports_scores(ev, monkeypatch, tmp_path):
    """The 'Done when' of task 3, end to end: manifest -> train_belt.py -> belt_classifier.onnx -> the app's plug."""
    py = _torch_python()
    if py is None:
        pytest.skip("no Python with torch here")
    recs = []
    for split, n in (("train", 12), ("val", 10)):
        for label, v in (("UNBUCKLED", DARK), ("BUCKLED", BRIGHT), ("no_belt_visible", 128)):
            for _ in range(n):
                i = len(recs)
                f = tmp_path / "data" / "train" / f"i{i}.png"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(_png(v, i))
                recs.append(_rec(tmp_path, f.name, split, data=f.read_bytes(), label=label))
    (tmp_path / "belt_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    run = (
        "import sys; from pathlib import Path; sys.path[:0] = [sys.argv[1]]; t = Path(sys.argv[2])\n"
        "import common as C, train_belt\n"
        "C.REPO, C.DATA_TRAIN, C.MANIFESTS, C.RUNS = t, t / 'data' / 'train', t, t / 'data' / 'runs'\n"
        "sys.argv = ['x', '--name', 'fake', '--real', '--no-pretrained', '--epochs', '1', '--samples-per-epoch', '16',"
        " '--bs', '8', '--workers', '0']\n"
        "train_belt.main()\n"
    )
    r = subprocess.run([py, "-c", run, str(TRAINING / "train"), str(tmp_path)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "CTD_TORCH_THREADS": "2"})
    assert r.returncode == 0, r.stderr[-2000:]
    assert "false buckled, real_val" in r.stdout and "selection: real" in r.stdout
    c = B.create_belt_classifier(tmp_path / "data" / "runs" / "fake")
    assert c.trained and c.name == "onnx:belt_classifier.onnx"
    state, _ = c.classify(np.full((60, 60, 3), 200, np.uint8))
    d = c.detail()
    assert set(d["belt_probs"]) == {"UNBUCKLED", "BUCKLED", "NOT_VISIBLE"} and abs(sum(d["belt_probs"].values()) - 1) < 0.01
    assert d["belt_gate"] == "not passed" and state != BeltState.BUCKLED
    assert d["belt_class_order"] == "confirmed"  # export_onnx wrote the names into the file
    shown = seat_readings(d)  # what the bench screen receives
    assert shown.belt_probs == d["belt_probs"] and shown.belt_gate == "not passed"
    _gate_of_a_trained_model(ev, monkeypatch, ev.m.main, "belt", recs, tmp_path / "data" / "runs" / "fake" / B.BELT_MODEL_FILE)


def test_exported_models_carry_the_order_they_were_trained_in(tmp_path, monkeypatch):
    """export_onnx itself, with untrained weights: our order is confirmed by the app and by the hash the gate is tied to,
    another order in the class table is refused, and a model with another number of scores is not written."""
    py = _torch_python()
    if py is None:
        pytest.skip("no Python with torch here")
    run = (
        "import sys; from pathlib import Path; from dataclasses import replace; sys.path[:0] = [sys.argv[1]]; t = Path(sys.argv[2])\n"
        "import numpy as np, torch, common as C\n"
        "for order in ('ours', 'other'):\n"
        "    for task, s in list(C.TASKS.items()):\n"
        "        if order == 'other':\n"
        "            C.TASKS[task] = replace(s, classes=(s.classes[1], s.classes[0], *s.classes[2:]))\n"
        "        net, out = C.make_model(len(s.classes), pretrained=False).eval(), t / order / s.onnx\n"
        "        C.export_onnx(net, 1.0, out)\n"
        "        x = np.random.default_rng(0).normal(size=(1, 3, 128, 128)).astype(np.float32)\n"  # the parity check of the trainers
        "        m = C.load_onnx(out)\n"
        "        with torch.no_grad():\n"
        "            gap = C.prob_gap(C.Calibrated(net, 1.0)(torch.from_numpy(x)).numpy(), m.session.run(None, {m.input: x})[0])\n"
        "        assert gap < 1e-4 and m.sha256 == C.sha256_file(out)\n"
        "for k, name in ((4, 'belt_classifier.onnx'), (3, 'x.onnx')):\n"
        "    try:\n"
        "        C.export_onnx(C.make_model(k, pretrained=False), 1.0, t / 'bad' / name)\n"
        "    except ValueError as e:\n"
        "        print('refused', e)\n"
    )
    r = subprocess.run([py, "-c", run, str(TRAINING / "train"), str(tmp_path)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "CTD_TORCH_THREADS": "2"})
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.count("refused") == 2 and not list((tmp_path / "bad").glob("*"))
    ours, other = tmp_path / "ours", tmp_path / "other"
    assert B.create_belt_classifier(ours).detail()["belt_class_order"] == "confirmed"
    assert R.create_restraint_classifier(ours).detail()["restraint_class_order"] == "confirmed"
    assert P.OnnxPhoneClassifier(ours / P.PHONE_MODEL_FILE).class_order == "confirmed"
    assert "another class order" in B.create_belt_classifier(other).detail()["belt_model_error"]
    assert "another class order" in R.create_restraint_classifier(other).detail()["restraint_model_error"]
    assert P.get_phone_classifier(other) is None
    # the pinned hash covers the names too: a file whose names were changed is another file
    m = ours / B.BELT_MODEL_FILE
    entry = {"model_sha256": sha256_of(m), "seen_sha256": "5" * 64, "threshold": 0.95, "n_human_test": 600, "n_human_unbuckled": 400,
             "n_human_buckled": 100, "false_buckled_human": 0, "refused_because": [], "n_human_not_visible": 100, "not_visible_called_buckled_human": 0,
             "n_non_human_unbuckled": 0, "false_buckled_non_human": 0}
    spec = ModelSpec(m.name, "", m.stat().st_size, sha256_of(m), "test", False, "test", "local", gate_entry_hash(entry))
    monkeypatch.setattr(B, "LOCAL_BY_FILENAME", {m.name: spec})
    (tmp_path / "gate.json").write_text(json.dumps({"models": {m.name: entry}}))
    assert verify(m, spec) is None and B.OnnxBeltClassifier(m, gate_path=tmp_path / "gate.json").gate.passed
    data = m.read_bytes()
    assert data.count(b"UNBUCKLED,BUCKLED") == 1
    m.write_bytes(data.replace(b"UNBUCKLED,BUCKLED", b"BUCKLED,UNBUCKLED"))
    assert "sha256" in verify(m, spec) and not B.create_belt_classifier(ours).trained


def test_phone_model_is_trained_and_then_gated_on_a_new_day_only(ev, monkeypatch, tmp_path):
    """The same for the phone trainer. The lap bar has its own in test_models_drawn_sources.py."""
    py = _torch_python()
    if py is None:
        pytest.skip("no Python with torch here")
    monkeypatch.setitem(sys.modules, "eval_phone", None)
    phone = _load("eval_phone", TRAINING / "eval" / "eval_phone.py")
    monkeypatch.setattr(phone, "REPORTS", tmp_path / "reports")
    recs = [_rec(tmp_path, f"i{i}.png", "train" if i < 24 else "val", data=_png(BRIGHT if i % 2 else DARK, i),
                 label="phone" if i % 2 else "no_phone") for i in range(40)]
    (tmp_path / "phone_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    run = (
        "import sys; from pathlib import Path; sys.path[:0] = [sys.argv[1]]; t = Path(sys.argv[2])\n"
        "import common as C, train_phone\n"
        "C.REPO, C.DATA_TRAIN, C.MANIFESTS, C.RUNS = t, t / 'data' / 'train', t, t / 'data' / 'runs'\n"
        "make = C.make_model\n"
        "C.make_model = lambda k, **kw: make(k, pretrained=False)\n"  # offline
        "sys.argv = ['x', '--name', 'fake', '--epochs', '1', '--samples-per-epoch', '16', '--bs', '8', '--workers', '0']\n"
        "train_phone.main()\n"
    )
    r = subprocess.run([py, "-c", run, str(TRAINING / "train"), str(tmp_path)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "CTD_TORCH_THREADS": "2"})
    assert r.returncode == 0, r.stderr[-2000:]
    _gate_of_a_trained_model(ev, monkeypatch, phone.main, "phone", recs, tmp_path / "data" / "runs" / "fake" / "phone_classifier.onnx")
