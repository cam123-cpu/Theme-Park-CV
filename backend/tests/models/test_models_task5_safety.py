"""Task 5 weaknesses found by the pen test: bad names, reused run folders, NaN models, missing pictures, and scores
that look good without evidence. Pictures, manifests and models are made up; torch is a stub unless a test says so."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import types

import numpy as np
import pytest
from test_models_belt_trainer import _torch_python
from test_models_training_data_safety import (  # noqa: F401  (common and ev are fixtures)
    DARK_OPEN_BRIGHT_LOCKED,
    TRAIN,
    _crops,
    _load,
    _manifest,
    _model,
    _png,
    _rec,
    _run,
    common,
    ev,
)

sys.path.insert(0, str(TRAIN.parent))

from eval import val_compare as V  # noqa: E402
from eval import val_noise as N  # noqa: E402

REPORTS = TRAIN.parent / "eval" / "reports"


def _compare(ev, model, *extra, task="restraint", name="t"):  # noqa: F811
    return V.main(["--task", task, "--name", name, "--model", str(model), *extra])


def _synth(ev, name, n, cls=0, root=None):  # noqa: F811
    """n synthetic crops that all belong to the val part"""
    d = (root or ev.dir / "synth") / name
    d.mkdir(parents=True)
    rows = []
    for i in range(n):
        (d / f"{i}.png").write_bytes(_png(10, i))
        rows.append(json.dumps({"path": f"{i}.png", "class": cls, "label": ev.C.R_CLASSES[cls], "idx": i * 100}))
    (d / "labels.jsonl").write_text("\n".join(rows))
    return str(d)


# ------------------------------------------------------------------ names, folders, paths


@pytest.mark.parametrize("name", ["../../models", "x/../../gate", "a:b", "C:/x", "NUL"])
def test_val_scripts_refuse_a_name_that_is_a_path(ev, name, capsys):  # noqa: F811
    def refused(option, script, *args):  # 2 and this message: refused for its name, not because there are no val pictures here
        with pytest.raises(SystemExit) as e:
            script(*args)
        assert e.value.code == 2 and f"argument {option}: invalid" in capsys.readouterr().err

    refused("--name", lambda: _compare(ev, "m.onnx", name=name))
    refused("--base", N.main, ["--base", name, "--runs", "a"])
    refused("--runs", N.main, ["--base", "a", "--runs", "b", name])


def test_training_never_reuses_a_run_folder(common, tmp_path):  # noqa: F811
    out = common.new_run_dir("casex")
    assert out == tmp_path / "data" / "runs" / "casex" and out.is_dir()
    with pytest.raises(SystemExit, match="already"):  # nothing saved yet, but another trainer may be at work in it
        common.new_run_dir("casex")
    (tmp_path / "data" / "runs" / "empty").mkdir()
    assert common.new_run_dir("empty").is_dir()  # an empty folder nobody claimed: nothing to lose
    (out / "best.pt").write_bytes(b"old")
    with pytest.raises(SystemExit, match="already"):
        common.new_run_dir("casex")
    if sys.platform == "win32":  # the same folder
        with pytest.raises(SystemExit, match="already"):
            common.new_run_dir("CASEX")
    with pytest.raises(common.UnsafeData):
        common.new_run_dir("../../models")
    assert (out / "best.pt").read_bytes() == b"old"
    for f in ("train_phone.py", "train_restraint.py", "train_belt.py"):
        text = (TRAIN / f).read_text(encoding="utf-8")
        assert "C.new_run_dir(a.name)" in text and "C.RUNS / a.name" not in text


def test_committed_reports_contain_no_local_path():
    for p in (REPORTS.parent / "history.jsonl", *REPORTS.glob("*.json")):
        assert not re.search(r"\b[A-Za-z]:[\\/]|Users|/home/", p.read_text(encoding="utf-8")), p.name


def test_val_report_does_not_contain_the_synthetic_folder(ev, tmp_path_factory):  # noqa: F811
    _crops(ev, (1, 10, "OPEN"))
    outside = tmp_path_factory.mktemp("private")
    rep = _compare(ev, _model(ev.dir / "m.onnx", *DARK_OPEN_BRIGHT_LOCKED), "--synth", _synth(ev, "s1", 1, root=outside))
    assert rep["synth_val"]["sets"] == [{"dir": "s1", "n": 1}] and outside.name not in json.dumps(rep)


# ------------------------------------------------------------------ what a score is based on


def test_val_compare_reads_a_logits_model_like_the_app(ev):  # noqa: F811
    _crops(ev, (4, 10, "OPEN", "val"))
    rep = _compare(ev, _model(ev.dir / "m.onnx", [0] * 5, [1, 1, 12, 1, 1], softmax=False), "--synth", _synth(ev, "s1", 2))
    assert rep["real_val"]["false_secure@0.9"]["false_secure"] == 7 and rep["real_val"]["unsafe_called_hazard"] == 0


def test_false_secure_counts_what_the_app_would_certify():
    from eval.metrics import false_secure

    from app.vision.restraint import RESTRAINT_CLASSES_V2, SECURE_STATES, GateDecision, decide

    p = np.random.default_rng(0).dirichlet([0.2, 0.2, 1.5, 0.2, 0.2], 2000)
    app = sum(decide(q, RESTRAINT_CLASSES_V2, GateDecision(True, 0.9, "t"))[0] in SECURE_STATES for q in p)
    assert app > 100 and false_secure(np.zeros(2000, int), p, [0, 1], [2, 3], 0.9)["false_secure"] == app


@pytest.mark.parametrize("task,b", [("restraint", [np.nan] * 5), ("restraint", [0, 0]), ("phone", [np.nan] * 2), ("phone", [0] * 5)])
def test_nan_or_wrong_kind_of_model_gets_no_score(ev, task, b):  # noqa: F811
    _crops(ev, (1, 10, "OPEN" if task == "restraint" else "phone"), task=task)
    m = _model(ev.dir / "m.onnx", [0] * len(b), b, softmax=False)
    with pytest.raises(SystemExit, match="finite scores"):
        _compare(ev, m, "--synth", task=task)
    assert not (ev.dir / "training").exists()


def test_val_compare_refuses_external_weights(ev):  # noqa: F811
    _crops(ev, (1, 10, "OPEN"))
    (ev.dir / "w.bin").write_bytes(np.zeros(5, np.float32).tobytes())
    with pytest.raises(ValueError, match="external data"):
        _compare(ev, _model(ev.dir / "m.onnx", [0] * 5, [0] * 5, external="w.bin"), "--synth")


@pytest.mark.parametrize("script", ["val_compare", "val_noise"])
def test_val_scores_stop_when_a_listed_picture_is_missing(ev, script):  # noqa: F811
    recs = _crops(ev, (3, 200, "no_phone", "val"), (2, 10, "phone", "val"), task="phone")
    (ev.dir / recs[-1]["path"]).unlink()
    m = _model(ev.dir / "m.onnx", [0, 0], [1, 0])
    with pytest.raises(SystemExit, match="1 of 8 .*missing"):
        _compare(ev, m, task="phone") if script == "val_compare" else N.main(["--base", "a", "--runs", "b"])


def test_val_scores_stop_without_val_data(ev):  # noqa: F811
    with pytest.raises(SystemExit, match="no val"):
        _compare(ev, _model(ev.dir / "m.onnx", [0, 0], [1, 0]), task="phone")


def test_val_noise_names_the_models_that_were_scored(ev, monkeypatch):  # noqa: F811
    _crops(ev, (3, 200, "no_phone", "val"), (3, 10, "phone", "val"), task="phone")
    recs = [json.loads(x) | {"crop_method": "wrist"} for x in (ev.dir / "phone_manifest.jsonl").read_text().splitlines()]
    (ev.dir / "phone_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)))
    want = {}
    for n, w in (("a", [0, 0]), ("b", [9, -9])):
        (ev.C.RUNS / n).mkdir(parents=True)
        want[n] = ev.C.sha256_file(_model(ev.C.RUNS / n / "phone_classifier.onnx", w, [0, 1]))
    real = ev.phone.onnx_p

    def swap(net, samples):
        out = real(net, samples)
        n = next(n for n in want if want[n] == net.sha256)
        (ev.C.RUNS / n / "phone_classifier.onnx").write_bytes(b"replaced right after scoring")
        return out

    monkeypatch.setattr(ev.phone, "onnx_p", swap)
    monkeypatch.setitem(sys.modules, "eval_phone", ev.phone)
    rep = N.main(["--base", "a", "--runs", "b"])
    assert rep["base_sha256"] == want["a"] and rep["runs"]["b"]["model_sha256"] == want["b"]


def test_all_synthetic_sets_are_scored_and_counted(ev):  # noqa: F811
    _crops(ev, (1, 10, "OPEN"))
    dirs = [_synth(ev, "s1", 3), _synth(ev, "s2", 2, cls=1)]
    rep = _compare(ev, _model(ev.dir / "m.onnx", *DARK_OPEN_BRIGHT_LOCKED), "--synth", *dirs)
    assert rep["synth_val"]["n"] == 5 and rep["synth_val"]["sets"] == [{"dir": "synth/s1", "n": 3}, {"dir": "synth/s2", "n": 2}]


def test_open_and_partial_are_counted_apart_with_their_photos():
    y = np.array([0, 0, 0, 1, 2])
    p = np.array([[0, 0, 1.0, 0, 0]] * 3 + [[0, 0.9, 0.1, 0, 0]] + [[0, 0, 0.6, 0, 0.4]])
    b = V.restraint_val_block(y, p, groups=["g", "g", "g", "h", "i"])["by_class"]
    assert b["OPEN"] == {"n": 3, "n_groups": 1, "called_secure@0.9": 3, "called_secure@0.5": 3, "called_hazard": 0}
    assert b["PARTIAL"] == {"n": 1, "n_groups": 1, "called_secure@0.9": 0, "called_secure@0.5": 0, "called_hazard": 1}
    assert b["CLOSED"]["called_secure@0.9"] == 0 and b["CLOSED"]["called_secure@0.5"] == 1


def _rep(open_secure, partial_secure, manifest="m"):
    def c(n, k):
        return {"n": n, "called_secure@0.9": k, "called_secure@0.5": k}

    block = {"by_class": {"OPEN": c(3, open_secure), "PARTIAL": c(0, 0)}}
    syn = {"by_class": {"OPEN": c(9, 0), "PARTIAL": c(9, partial_secure)}}
    return {"data": {"manifest": {"sha256": manifest}}, "name": "r", "model_sha256": "x", "real_val": block, "synth_val": syn}


def test_a_run_that_misses_more_open_or_partial_bars_is_not_eligible():
    base = _rep(1, 1)
    assert V.versus_base(_rep(1, 1), base)["eligible"] and V.versus_base(_rep(0, 0), base)["eligible"]
    for worse in (_rep(2, 0), _rep(0, 2)):
        r = V.versus_base(worse, base)
        assert r["eligible"] is False and r["worse_on"]
    assert V.versus_base(_rep(1, 1), base)["no_data"] == ["real_val PARTIAL"]
    with pytest.raises(SystemExit, match="different data"):
        V.versus_base(_rep(1, 1, manifest="other"), base)


def test_val_compare_writes_eligibility(ev):  # noqa: F811
    _crops(ev, (1, 10, "OPEN"))
    good = _model(ev.dir / "good.onnx", *DARK_OPEN_BRIGHT_LOCKED)
    bad = _model(ev.dir / "bad.onnx", [0] * 5, [0, 0, 12, 0, 0])
    s = ["--synth", _synth(ev, "s1", 2)]
    assert _compare(ev, good, *s, name="good")["versus_base"] is None
    assert _compare(ev, bad, *s, "--base", "good", name="bad")["versus_base"]["eligible"] is False
    with pytest.raises(SystemExit, match="no report"):
        _compare(ev, bad, *s, "--base", "nothere", name="bad")


def test_phone_score_needs_both_classes():
    no = np.zeros(100, int)
    b = V.phone_val_block(no, np.zeros(100), np.ones(100, bool))
    assert b["bal_acc@0.5"] is None and b["wrist_bal_acc@0.5"] is None and b["sel_score"] is None
    assert V.phone_val_block([], [], [])["sel_score"] is None
    y = np.array([1, 1, 0, 0])  # both phones missed, and no wrist-style crop has a phone
    b = V.phone_val_block(y, np.zeros(4), y == 0)
    assert b["bal_acc@0.5"] == 0.5 and b["wrist_bal_acc@0.5"] is None and b["sel_score"] is None


def test_gate_evidence_counts_independent_photos(ev, monkeypatch):  # noqa: F811
    recs = _crops(ev, (200, 10, "OPEN"))
    for r in recs:
        r["group_id"] = r["group_id"] if r["split"] == "val" else "one photo"
    (ev.dir / "restraint_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    g = _run(ev, monkeypatch, _model(ev.dir / "m.onnx", *DARK_OPEN_BRIGHT_LOCKED))
    assert g["n_human_unsafe"] == 200 and g["n_human_groups"] == 1 and g["n_human_groups_by_class"] == {"OPEN": 1}


# ------------------------------------------------------------------ training that went wrong


def test_nan_loss_or_nan_export_stops_training(common):  # noqa: F811
    assert common.finite_loss(types.SimpleNamespace(item=lambda: 0.5)) == 0.5
    for v in (float("nan"), float("inf")):
        with pytest.raises(SystemExit, match="not finite"):
            common.finite_loss(types.SimpleNamespace(item=lambda v=v: v))
    ok = np.array([[0.25, 0.75]])
    assert common.prob_gap(ok, ok) == 0.0
    for a, b in ((ok, ok * np.nan), (ok * np.nan, ok), (ok * np.nan, ok * np.nan), (ok, ok[:, :1])):
        with pytest.raises(SystemExit, match="ONNX parity"):
            common.prob_gap(a, b)
    with pytest.raises(ValueError):
        common.append_history({"train_loss": float("nan")})
    assert not (common.REPO / "training" / "eval" / "history.jsonl").exists()


@pytest.mark.parametrize("opt", ["degrade_p", "lowres_p", "zoomout_p", "crop_min_area"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 5.0, -1.0])
def test_dataset_options_must_be_probabilities(common, opt, bad):  # noqa: F811
    with pytest.raises(ValueError):
        common.CropDataset([], "phone", train=True, **{opt: bad})


@pytest.mark.parametrize("shape", [(1, 1), (40, 1), (1, 40), (2, 30)])
def test_random_crop_is_never_empty(common, shape):  # noqa: F811
    img = np.full((*shape, 3), 90, np.uint8)
    for seed in range(300):
        assert common.augment(img, np.random.default_rng(seed), crop_min_area=0.01).size


@pytest.mark.parametrize("bad", [{"unsafe_secure_penalty": float("nan")}, {"unsafe_secure_penalty": float("inf")},
                                 {"gamma": float("nan")}, {"gamma": float("inf")}, {"gamma": -2.0}, {"smoothing": float("nan")}])
@pytest.mark.parametrize("kind", ["ce", "focal"])
def test_loss_options_must_be_finite_and_not_negative(bad, kind, monkeypatch):
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            t, nn, f = (types.ModuleType(n) for n in ("torch", "torch.nn", "torch.nn.functional"))
            t.Tensor, t.nn, nn.functional = object, nn, f
            for m in (t, nn, f):
                monkeypatch.setitem(sys.modules, m.__name__, m)
    monkeypatch.delitem(sys.modules, "losses", raising=False)
    monkeypatch.syspath_prepend(str(TRAIN))
    import losses

    monkeypatch.delitem(sys.modules, "losses")
    with pytest.raises(ValueError):
        losses.make_loss(kind, unsafe=[0, 1], secure=[2, 3], **bad)


def test_trainers_check_every_loss_and_the_exported_model():
    for f in ("train_phone.py", "train_restraint.py", "train_belt.py"):
        text = (TRAIN / f).read_text(encoding="utf-8")
        assert "loss.item()" not in text and text.count("loss.backward()") == text.count("C.finite_loss(loss)") > 0 and "C.RUNS /" not in text
        assert "allow_nan=False" in text


@pytest.mark.parametrize("logits,below_one,want,edge", [
    ([[9, 0], [9, 0], [9, 0], [0, 9]], False, (4, 9), False),  # sure and one in four wrong: it gets less sure
    ([[1, 0]] * 9 + [[-1, 0]], False, (1, 1), False),  # right nine times in ten, but not that sure
    ([[1, 0]] * 9 + [[-1, 0]], True, (0.4, 0.6), False),
    ([[1, 0]] * 9, False, (1, 1), True),  # never wrong: the lower the better, to the end of the range
    ([[1, 0]] * 9, True, (0.25, 0.25), True),
    ([[-9, 0]] * 9, False, (10, 10), True),  # always wrong
])
def test_temperature_never_makes_a_model_surer_by_itself_and_an_edge_is_said(logits, below_one, want, edge, capsys):
    from eval.metrics import fit_temperature

    t, how = fit_temperature(np.array(logits, float), np.zeros(len(logits), int), below_one)
    out = capsys.readouterr().out
    assert want[0] - 1e-9 <= t <= want[1] + 1e-9 and how["at_edge"] == edge == ("WARNING: the temperature search ended at the edge" in out)
    assert ("but 1.0 is used" in out) == (how["best_in_search"] < 1 and not below_one)
    assert fit_temperature(np.zeros((0, 2)), np.zeros(0, int))[0] == 1.0


TRAIN_ALL_THREE = """
import json, sys
from pathlib import Path
training, t = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(training / "train"), str(training)]
import common as C, train_belt, train_phone, train_restraint
C.REPO, C.DATA_TRAIN, C.MANIFESTS, C.RUNS = t, t / "data" / "train", t, t / "data" / "runs"
make, gap, out = C.make_model, C.prob_gap, {}
C.make_model = lambda k, pretrained=True: make(k, pretrained=False)  # offline
for name, check in (("bad", lambda a, b: 0.5), ("good", gap)):
    C.prob_gap = check
    for task, m in (("belt", train_belt), ("phone", train_phone), ("restraint", train_restraint)):
        sys.argv = ["x", "--name", f"{task}_{name}", "--epochs", "1", "--samples-per-epoch", "16", "--bs", "8", "--workers", "0", "--seed", "3",
                    "--lr", "0.002", *([] if task == "phone" else ["--real"])]
        try:
            m.main()
            out[f"{task}_{name}"] = "made"
        except SystemExit as e:
            out[f"{task}_{name}"] = str(e)
(t / "out.json").write_text(json.dumps(out))
"""


def test_a_model_that_fails_the_export_check_never_gets_its_name_and_the_recipe_is_written_down(tmp_path):
    """The three trainers for real, on a few made-up pictures."""
    py = _torch_python()
    if py is None:
        pytest.skip("no Python with torch here")
    (tmp_path / "data" / "train").mkdir(parents=True)
    n = 0
    for task, labels in {"belt": ("UNBUCKLED", "BUCKLED", "no_belt_visible"), "phone": ("phone", "no_phone"),
                         "restraint": ("OPEN", "CLOSED_UNVERIFIED")}.items():
        recs = []
        for i in range(20 * len(labels)):
            n += 1
            recs.append(_rec(tmp_path, f"{task}{i}.png", "train" if i % 2 else "val", data=_png(n % 250, n), label=labels[i // 2 % len(labels)]))
        (tmp_path / f"{task}_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    r = subprocess.run([py, "-c", TRAIN_ALL_THREE, str(TRAIN.parent), str(tmp_path)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "CTD_TORCH_THREADS": "2"})
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads((tmp_path / "out.json").read_text())
    for task in ("belt", "phone", "restraint"):
        bad, good = (tmp_path / "data" / "runs" / f"{task}_{x}" for x in ("bad", "good"))
        assert out[bad.name].startswith("ONNX parity failed") and out[good.name] == "made"
        assert not list(bad.glob("*.onnx")) and not (bad / "summary.json").exists()
        assert [p.name for p in good.rglob("*.onnx")] == [f"{task}_classifier.onnx"] and not (good / "unchecked").exists()
        s = json.loads((good / "summary.json").read_text())
        want = {"seed": 3, "lr": 0.002, "epochs": 1, "bs": 8, "samples_per_epoch": 16, "patience": 3}
        assert s["recipe"].items() >= want.items()
        assert s["temperature"] >= 1.0 and s["temperature_search"]["below_one_allowed"] is False


# ------------------------------------------------------------------ the lists of pictures are read as Ryan's tools read them


@pytest.mark.parametrize("value", ["", None, False, 0, [], "blurry"])
def test_the_excluded_key_counts_whatever_its_value(common, tmp_path, value):  # noqa: F811
    keep, gone = _rec(tmp_path, "a.jpg", "train"), _rec(tmp_path, "b.jpg", "train")
    _manifest(tmp_path, keep, {**gone, "excluded": value})
    stats = {}
    assert [s.rid for s in common.load_real("restraint", stats=stats)["train"]] == ["a.jpg"]
    assert stats["manifest"]["skipped"]["excluded"] == 1 and stats["train"]["listed"] == 1
    assert _load("ctd_check_data_under_test", TRAIN.parent / "data" / "check_data.py").is_excluded({"excluded": value})


@pytest.mark.parametrize("char", ["\u2028", "\u2029", "\x85"])
def test_an_invisible_character_in_a_text_field_does_not_break_a_list(common, tmp_path, monkeypatch, char):  # noqa: F811
    recs = [_rec(tmp_path, f"{i}.jpg", "train", author=f"A{char}B") for i in range(2)]
    ryan = _load("ctd_data_common_under_test", TRAIN.parent / "data" / "common.py")
    monkeypatch.setattr(ryan, "MANIFEST_DIR", tmp_path)
    ryan.write_manifest("restraint", recs)  # as his tools write it: not escaped
    raw = (tmp_path / "restraint_manifest.jsonl").read_bytes()
    assert char.encode() in raw and common.json_records(raw, "x") == ryan.read_manifest("restraint") == recs
    assert common.json_records(raw.replace(b"\n", b"\r\n"), "x") == recs
    assert len(common.load_real("restraint")["train"]) == 2
    with pytest.raises(common.UnsafeData, match="x: line 3 is not a JSON record"):
        common.json_records(raw + b"{", "x")


# ------------------------------------------------------------------ building the models again


def test_the_gate_of_the_same_model_can_be_refreshed_after_the_list_changed(common, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setitem(sys.modules, "common", common)
    b = _load("ctd_build_models_under_test", TRAIN / "build_models.py")
    monkeypatch.setattr(b, "parity_reference", lambda *a: None)
    b.RECIPE = tmp_path / "recipe.json"
    b.RECIPE.write_text(json.dumps({"restraint_final_run": "r", "phone_final_run": "p"}))
    gate = tmp_path / "training" / "eval" / "gate.json"
    for d in (gate.parent, tmp_path / "models", common.RUNS / "r", common.RUNS / "p"):
        d.mkdir(parents=True, exist_ok=True)
    names = []

    def scored(script, *args):  # in place of eval_*.py
        assert args[-3:] == ("--split", "test", "--write-gate")
        names.append(common.run_name(args[args.index("--name") + 1]))
        sha = common.sha256_file(tmp_path / args[args.index("--model") + 1])
        gate.write_text(json.dumps({"models": {args[1].replace("\\", "/").split("/")[-1]: {"model_sha256": sha}}}))

    monkeypatch.setattr(b, "run", scored)
    monkeypatch.setattr(sys, "argv", ["x", "--promote-only"])
    lists = {t: common.MANIFESTS / f"{t}_manifest.jsonl" for t in ("restraint", "phone")}

    def build(model, listed):
        for (t, m), run in zip(lists.items(), "rp", strict=True):
            m.write_bytes(listed)
            (common.RUNS / run / f"{t}_classifier.onnx").write_bytes(model)
        names.clear()
        b.main()
        return tuple(names)

    first = build(b"model", b"one\n")
    assert len(set(first)) == 2 and first == build(b"model", b"one\n")
    for other in (build(b"model", b"one\ntwo\n"), build(b"other model", b"one\n")):
        assert not {*other} & {*first}
