"""Task 7: the timing and bad-picture scripts, with tiny made-up models. Nothing here checks how fast a computer is."""

from __future__ import annotations

import getpass
import hashlib
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from test_models_training_data_safety import DARK_OPEN_BRIGHT_LOCKED, _load, _model

EVAL = Path(__file__).resolve().parents[3] / "training" / "eval"
_path = list(sys.path)
B = _load("bench_models", EVAL / "bench_models.py")  # stress_models imports it under this name
S = _load("ctd_stress_under_test", EVAL / "stress_models.py")
sys.path[:] = _path  # the repo has two folders called "eval": do not decide which one other tests find
R_OPEN, R_PARTIAL, R_CLOSED, R_LOCKED, R_HIDDEN = np.eye(5)
RNG = np.random.default_rng(0)
PHOTO = cv2.GaussianBlur(RNG.integers(0, 256, (90, 150, 3), np.uint8), (0, 0), 2)


@pytest.fixture
def paths(tmp_path):
    return SimpleNamespace(
        restraint=_model(tmp_path / "restraint_classifier.onnx", *DARK_OPEN_BRIGHT_LOCKED),
        belt=_model(tmp_path / "belt_classifier.onnx", [-9, 9, 0], [0, 0, 0]),
        phone=_model(tmp_path / "phone_classifier.onnx", [9, -9], [0, 0]),
    )


# ------------------------------------------------------------------ timing


def test_a_round_is_two_of_each_and_goes_through_the_app(paths, monkeypatch):
    models, seen = B.load_models(paths), []
    for task, m in models.items():
        name = "evidence" if task == "phone" else "classify"
        real = getattr(m, name)
        monkeypatch.setattr(m, name, lambda crop, task=task, real=real: (seen.append((task, crop.shape)), real(crop))[1])
    ms = B.two_seats(models, np.zeros((540, 960, 3), np.uint8))
    assert {t: len(v) for t, v in ms.items()} == {"restraint": 2, "belt": 2, "phone": 2, "two_seats": 1}
    # full-size crops, so the resizing is part of the time, and the round is at least the sum of its parts
    assert sorted(seen) == [("belt", (540, 480, 3))] * 2 + [("phone", (243, 243, 3))] * 2 + [("restraint", (540, 480, 3))] * 2
    assert ms["two_seats"][0] >= sum(sum(ms[t]) for t in ("restraint", "belt", "phone"))


@pytest.mark.parametrize("task", ["restraint", "belt", "phone"])
def test_a_missing_model_is_not_a_fast_model(paths, task):
    getattr(paths, task).unlink()
    with pytest.raises(OSError):
        B.load_models(paths)


def test_summary_keeps_the_slowest_and_does_not_average():
    s = B.summary([1.0] * 98 + [70.0, 90.0])
    assert s == {"n": 100, "median": 1.0, "p90": 1.0, "p95": 1.0, "p99": 70.0, "slowest": 90.0}
    assert B.summary([3.0]) == {"n": 1, "median": 3.0, "p90": 3.0, "p95": 3.0, "p99": 3.0, "slowest": 3.0}


def test_a_miss_is_reported_and_no_run_is_hidden():
    def one(two):
        return {"times": {"two_seats": two}, "load_ms": 5.0, "other_cpu_percent": None}

    r = B.report([one([80.0] + [10.0] * 19), one([10.0] * 20)])
    assert r["two_seats_under_target"] == {"median": True, "p95": True, "p99": False, "slowest": False}
    assert r["two_seats_rounds_at_or_over_target"] == 1 and r["ms"]["two_seats"]["n"] == 40
    assert [x["first_round_ms"] for x in r["runs"]] == [80.0, 10.0]  # the first round is shown and counted
    assert [x["two_seats"]["slowest"] for x in r["runs"]] == [80.0, 10.0]
    assert B.report([one([50.0])])["two_seats_under_target"]["median"] is False  # the target is under 50, not 50


def test_whole_script_writes_no_private_names(paths, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(B, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(sys, "argv", ["x", "--name", "t", "--procs", "2", "--seconds", "0.05",
                                      *(x for t in ("restraint", "belt", "phone") for x in (f"--{t}", str(getattr(paths, t))))])
    B.main()
    text = (tmp_path / "reports" / "bench_t.json").read_text()
    out = json.loads(text)
    assert len(out["runs"]) == 2 and out["ms"]["restraint"]["n"] == 2 * out["ms"]["two_seats"]["n"]
    assert out["models"]["belt"]["file"] == "belt_classifier.onnx" and len(out["models"]["belt"]["sha256"]) == 64
    assert out["computer"]["threads_per_model"] == 1
    for private in (platform.node(), getpass.getuser(), str(tmp_path)):
        assert len(private) < 4 or private.lower() not in (text + capsys.readouterr().out).lower()


def test_other_programs_share():
    assert B.others_percent((0, 0, 0), (50, 100, 20)) == 30.0
    assert B.others_percent(None, None) is None and B.others_percent((0, 5, 0), (0, 5, 0)) is None


class _Broken:
    """A model that loads and then fails, or gives no numbers."""

    def __init__(self, scores=None):
        self.scores = scores

    def run(self, *_):
        if self.scores is None:
            raise RuntimeError("boom")
        return [np.array([self.scores], np.float32)]


@pytest.mark.parametrize("n, task", [(5, "restraint"), (3, "belt"), (2, "phone")])
@pytest.mark.parametrize("nan", [False, True])
def test_a_failing_model_is_not_a_fast_model(paths, task, n, nan):
    models = B.load_models(paths)
    models[task]._session = _Broken([np.nan] * n if nan else None)
    with pytest.raises(SystemExit, match=f"no real answer from: {task}"):
        B.two_seats(models, np.zeros((540, 960, 3), np.uint8))
    if nan:
        with pytest.raises(SystemExit, match="not numbers"):
            B.model_only(models, dict.fromkeys(models, np.zeros((1, 3, 128, 128), np.float32)))


def test_the_report_names_the_model_that_was_loaded(paths):
    want = {t: hashlib.sha256(getattr(paths, t).read_bytes()).hexdigest() for t in ("restraint", "belt", "phone")}
    models = B.load_models(paths)
    for t in want:
        getattr(paths, t).write_bytes(b"another model, copied over it during the run")
    assert {t: m["sha256"] for t, m in B.model_files(models).items()} == want


@pytest.mark.parametrize("mod, kind", [(B, "bench"), (S, "stress")])
def test_an_earlier_report_is_never_replaced(paths, tmp_path, monkeypatch, mod, kind):
    monkeypatch.setattr(B, "REPORTS", tmp_path)
    monkeypatch.setattr(mod, "load_models", lambda a: pytest.fail("must refuse before the long run"))
    monkeypatch.setattr(B.subprocess, "run", lambda *a, **k: pytest.fail("must refuse before the long run"))
    old = tmp_path / f"{kind}_run1.json"
    old.write_text("earlier slow result")
    monkeypatch.setattr(sys, "argv", ["x", "--name", "RUN1", "--belt", str(paths.belt)])
    with pytest.raises(SystemExit, match="already exists"):
        mod.main()
    with pytest.raises(FileExistsError):  # it appeared while the run was going on
        B.save(old, {})
    assert old.read_text() == "earlier slow result"


# ------------------------------------------------------------------ bad pictures


@pytest.mark.parametrize("kind", S.SPOIL)
def test_spoiling_is_repeatable_valid_and_gets_worse(kind):
    before = PHOTO.copy()
    small = cv2.resize(PHOTO, (128, 128)).astype(float)
    change = []
    for level in range(1, 6):
        a, b = S.spoil(PHOTO, kind, level, 7), S.spoil(PHOTO, kind, level, 7)
        assert np.array_equal(a, b) and a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3 and min(a.shape[:2]) >= 2
        assert max(a.shape) <= 48 if kind == "tiny" else a.shape == PHOTO.shape
        change.append(np.abs(cv2.resize(a, (128, 128)).astype(float) - small).mean())
    assert np.array_equal(PHOTO, before)  # the original is not touched
    assert change[4] > change[0] > 0
    for level in (0, 6):
        with pytest.raises(ValueError):
            S.spoil(PHOTO, kind, level, 7)


def test_cover_hides_the_share_it_says():
    img = np.zeros((100, 200, 3), np.uint8)
    for i in range(8):
        hidden = (S.spoil(img, "covered", 4, i) > 0).any(2).mean()
        assert 0.49 < hidden < 0.51


def test_scores_are_grouped_in_the_apps_class_order():
    assert S.by_answer("restraint", np.array([[0.1, 0.2, 0.3, 0.15, 0.25]])) == pytest.approx(np.array([[0.3, 0.45, 0.25]]))
    assert S.by_answer("belt", np.array([[0.7, 0.2, 0.1]])) == pytest.approx(np.array([[0.7, 0.2, 0.1]]))
    assert S.by_answer("phone", np.array([[0.7, 0.3]])) == pytest.approx(np.array([[0.3, 0.7, 0]]))


def test_mistakes_are_counted_by_how_bad_they_are():
    y = [0, 1, 0, 4, 2, 2, 2, 4]
    p = [R_CLOSED, 0.55 * R_LOCKED + 0.45 * R_PARTIAL, R_HIDDEN, 0.5 * R_CLOSED + 0.45 * R_LOCKED + 0.05 * R_OPEN,
         R_OPEN, R_LOCKED, R_HIDDEN, R_HIDDEN]
    r = S.score("restraint", y, p)
    assert (r["n"], r["n_unsafe"], r["n_secure"], r["n_hidden"]) == (8, 3, 3, 2)
    assert (r["dangerous"], r["dangerous_confident"], r["hidden_called_secure_confident"]) == (2, 1, 1)
    assert (r["false_alarm_confident"], r["wrong"], r["wrong_confident"]) == (1, 4, 3)
    assert (r["missed"], r["says_hidden"], r["cannot_score"]) == (2, 3, 0)


def test_half_covered_does_not_trust_the_old_label():
    #            open>closed, closed>closed, hidden>closed, closed>open, closed>hidden
    r = S.score("restraint", [0, 2, 4, 2, 2], [R_CLOSED, R_CLOSED, R_CLOSED, R_OPEN, R_HIDDEN], is_covered=True)
    assert (r["dangerous_confident"], r["wrong_confident"], r["cannot_score_confident"]) == (1, 3, 1)
    no, yes = [1, 0], [0, 1]
    r = S.score("phone", [1, 1, 0, 0], [no, yes, no, yes], is_covered=True)
    assert (r["wrong"], r["cannot_score"], r["false_alarm_confident"]) == (1, 2, 1)
    # no covered phone picture was scored: that is "not known", never "0 missed"
    assert r["dangerous"] is None and r["dangerous_confident"] is None
    assert (r["unscored_unsafe_called_secure"], r["unscored_unsafe_called_secure_confident"]) == (1, 1)
    assert S.score("phone", [0], [no], is_covered=True)["dangerous"] == 0  # there was no phone to miss
    assert S.score("phone", [1, 1, 0, 0], [no, yes, no, yes])["dangerous_confident"] == 1


def test_stress_reads_through_the_app_and_keeps_the_gate_apart(paths):
    models = B.load_models(paths)
    white, black = np.full((40, 40, 3), 255, np.uint8), np.zeros((40, 40, 3), np.uint8)
    samples = [SimpleNamespace(y=0, img=white), SimpleNamespace(y=3, img=white), SimpleNamespace(y=0, img=black)]
    res = S.stress(models["restraint"], "restraint", samples, lambda s: s.img)
    assert set(res) == {"as it was", *S.SPOIL} and all(len(v) == 5 for k, v in res.items() if k != "as it was")
    plain = res["as it was"]["level 0"]
    # the model's own mistake is counted although the app, without a passed gate, never says LOCKED
    assert (plain["n"], plain["dangerous_confident"]) == (3, 1) and plain["app_reports"] == {"UNKNOWN": 2, "OPEN": 1}
    listed = S.worst({"bar": {"results": res}})
    assert any(x.startswith("bar, as it was level 0: 1 of 3 confidently wrong; 1 of 2 unsafe called secure") for x in listed)
    # a refused picture must stop the script, not quietly shrink the total
    models["restraint"].classify = lambda img: (SimpleNamespace(value="UNKNOWN"), 0.0)
    models["restraint"].detail = lambda: {}
    with pytest.raises(SystemExit, match="could not read"):
        S.stress(models["restraint"], "restraint", samples, lambda s: s.img)


def test_empty_pictures_never_pass_in_the_app(paths):
    models = B.load_models(paths)
    for task, m in models.items():
        got = S.empty_answers(m, task)
        assert set(got) == set(S.empty_pictures())
        assert not {"CLOSED", "LOCKED", "BUCKLED"} & {r["app_reports"] for r in got.values()}
        for name in ("1x1 pixel", "1x300 pixels", "no pixels"):
            assert got[name]["model"] == "refused the picture"
        assert got["white"]["confidently_wrong"] is True  # these made-up models are sure about a white picture


def test_phones_the_app_misses_are_counted_also_when_the_model_was_unsure(paths):
    phone = B.load_models(paths)["phone"]
    scores = iter([0.95, 0.7, 0.2, 0.05, 0.05])  # P(phone); the app adds a phone only at 0.9 or more

    def as_it_was(model, task, img):
        p = next(scores)
        return np.array([1 - p, p]), "phone" if p >= 0.9 else S.NO_PHONE

    samples = [SimpleNamespace(y=y) for y in (1, 1, 1, 1, 0)]
    old, S.read = S.read, lambda m, t, img: as_it_was(m, t, img) if img is PHOTO else (np.array([0.5, 0.5]), S.NO_PHONE)
    try:
        r = S.stress(phone, "phone", samples, lambda s: PHOTO)["as it was"]["level 0"]
    finally:
        S.read = old
    assert (r["app_missed"], r["dangerous"], r["dangerous_confident"]) == (3, 2, 1)
    assert r["app_reports_by_truth"] == {"unsafe": {"phone": 1, S.NO_PHONE: 3}, "secure": {S.NO_PHONE: 1}}


def test_unscored_phones_are_not_listed_as_no_mistakes():
    r = S.score("phone", [1, 1, 0], [[1, 0], [0, 1], [1, 0]], is_covered=True) | {"app_missed": 2}
    (line,) = S.worst({"phone, real": {"results": {"covered": {"level 1": r}}}})
    assert "0 of 2" not in line and "the 2 unsafe ones could not be scored, 1 of them called secure" in line
    assert "the app adds nothing for 2 of 2 phones" in line


def test_tiny_sizes_that_training_hardly_reached_are_marked():
    assert S.SPOIL["tiny"][1][: S.SPOIL["tiny"][2]] == (48, 32)


@pytest.fixture
def data(paths, tmp_path, monkeypatch):
    """The whole script with a stand-in for common.py, which needs torch."""
    def sample(y, group="g"):
        return SimpleNamespace(y=y, group=group, label_source="ai_assisted", img=PHOTO)

    d = SimpleNamespace(
        real={"restraint": [sample(0), sample(0), sample(4, "h")], "phone": [sample(1), sample(0)], "belt": []},
        manifests={"restraint", "phone"}, fracs=[], left_out={"unsure": 2, "unlabelled": 3, "excluded": 0}, drawn=[sample(0)],
        folder=tmp_path / "drawn", report=lambda: json.loads((tmp_path / "reports" / "stress_t.json").read_text()),
    )  # fmt: skip

    def load_real(task, splits, stats):
        assert splits == ("val",)
        there = d.real[task] if task in d.manifests else []
        stats["val"] = {"listed": len(there), "found": len(there), "missing": 0}
        if task in d.manifests:
            stats["manifest"] = {"sha256": "ab", "skipped_by_split": {"val": d.left_out, "test": {"unsure": 99}}}
        return {"val": there}

    def load_synth(dirs, val_frac, classes):
        d.fracs.append(val_frac)
        return [], d.drawn

    fake = SimpleNamespace(load_real=load_real, load_synth=load_synth, read_image=lambda s: s.img)
    monkeypatch.setitem(sys.modules, "common", fake)
    monkeypatch.setattr(B, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(S, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(S, "SPOIL", {"dark": S.SPOIL["dark"]})
    monkeypatch.setattr(S, "empty_pictures", lambda: {"grey": PHOTO})
    monkeypatch.setattr(S.logging, "disable", lambda level: None)
    d.argv = ["x", "--name", "t", *(x for t in ("restraint", "belt", "phone") for x in (f"--{t}", str(getattr(paths, t))))]
    monkeypatch.setattr(sys, "argv", d.argv)
    d.folder.mkdir()
    (d.folder / "labels.jsonl").write_text("".join(f'{{"idx": {i}}}\n' for i in range(100)))
    d.summary = {"onnx_sha256": hashlib.sha256(paths.belt.read_bytes()).hexdigest(),
                 "data": {"synth_dirs": [str(d.folder)], "n_synth_train": 85, "n_synth_val": 15}}
    return d


def test_report_says_what_was_left_out_and_not_tested(data, capsys):
    S.main()
    out = data.report()
    assert out["sets"]["restraint, real"]["source"] == {"listed": 3, "found": 3, "missing": 0, "manifest_sha256": "ab",
                                                        "left_out": {"unsure": 2, "unlabelled": 3}}
    assert out["sets"]["restraint, real"]["groups_by_answer"] == {"unsafe": 1, "secure": 0, "hidden": 1}
    assert set(out["not_tested"]) == {"restraint, drawn", "belt, real", "belt, drawn", "phone, drawn"}
    assert "NOT TESTED: belt, real" in capsys.readouterr().out


@pytest.mark.parametrize("task", ["restraint", "phone"])
@pytest.mark.parametrize("no_manifest", [True, False])
def test_no_data_is_not_a_clean_report(data, task, no_manifest):
    data.real[task] = []
    if no_manifest:
        data.manifests.discard(task)
    with pytest.raises(SystemExit, match=f"{task}: .*nothing written"):
        S.main()
    with pytest.raises(FileNotFoundError):
        data.report()


@pytest.mark.parametrize("share, n_train", [(None, 85), (0.05, 95)])
def test_drawn_val_share_is_the_one_the_model_was_trained_with(data, tmp_path, share, n_train):
    data.summary["data"] |= {"n_synth_train": n_train, "n_synth_val": 100 - n_train}
    if share:
        data.summary["data"]["synth_val_frac"] = share
    (tmp_path / "summary.json").write_text(json.dumps(data.summary))
    data.argv += ["--synth-belt", str(data.folder)]
    S.main()
    assert data.fracs == [share or 0.15]
    assert data.report()["sets"]["belt, drawn"]["source"] == {"folders": ["drawn"], "val_share": share or 0.15}


@pytest.mark.parametrize("earlier", ["same share", "another share", "unknown", "another file"])
def test_the_model_it_went_on_from_must_have_kept_the_same_drawn_pictures(tmp_path, monkeypatch, earlier):
    monkeypatch.setattr(S, "REPO", tmp_path)
    first = tmp_path / "data" / "runs" / "first"
    first.mkdir(parents=True)
    (first / "best.pt").write_bytes(b"first")
    if earlier != "unknown":
        share = 0.05 if earlier == "another share" else 0.5
        (first / "summary.json").write_text(json.dumps({"init": "imagenet", "data": {"synth_val_frac": share}}))
    sha = hashlib.sha256(b"other" if earlier == "another file" else b"first").hexdigest()
    summary = {"init": "data/runs/first/best.pt", "init_sha256": sha}
    if earlier == "same share":
        S.require_same_share("belt", summary, 0.5)
        return
    with pytest.raises(SystemExit, match="another share" if earlier == "another share" else "not known") as stop:
        S.require_same_share("belt", summary, 0.5)
    if earlier != "another share":
        assert "leave out --synth-belt" in str(stop.value) and "no init_sha256" not in str(stop.value)


def test_the_stress_test_itself_asks_what_the_earlier_model_kept_apart(data, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REPO", tmp_path)
    data.summary["init"] = "data/runs/first/best.pt"  # nothing is known about that one
    (tmp_path / "summary.json").write_text(json.dumps(data.summary))
    data.argv += ["--synth-belt", str(data.folder)]
    with pytest.raises(SystemExit, match="not known"):
        S.main()
    with pytest.raises(FileNotFoundError):
        data.report()


def test_an_older_model_stops_with_advice_that_works(data, tmp_path, monkeypatch):
    """Like the shipped lap-bar model: the run before is there and everything fits, but its file hash was not written down."""
    monkeypatch.setattr(S, "REPO", tmp_path)
    first = tmp_path / "data" / "runs" / "first"
    first.mkdir(parents=True)
    (first / "best.pt").write_bytes(b"first")
    (first / "summary.json").write_text(json.dumps({"init": "imagenet", "data": data.summary["data"]}))
    data.summary["init"] = "data\\runs\\first\\best.pt"
    (tmp_path / "summary.json").write_text(json.dumps(data.summary))
    before = list(data.argv)
    data.argv += ["--synth-belt", str(data.folder)]
    with pytest.raises(SystemExit, match="went on from first(?s:.*)no init_sha256(?s:.*)leave out --synth-belt"):
        S.main()
    monkeypatch.setattr(sys, "argv", before)  # what the message says
    S.main()
    assert data.report()["not_tested"]["belt, drawn"] == "no folder was given"


@pytest.mark.parametrize("wrong", ["no summary", "another model", "another share", "changed", "folder is gone", "no val"])
def test_drawn_pictures_the_model_may_have_seen_are_refused(data, tmp_path, wrong):
    if wrong == "another model":
        data.summary["onnx_sha256"] = "0" * 64
    if wrong == "another share":  # an old summary without the share: only the numbers give it away
        data.summary["data"] |= {"n_synth_train": 95, "n_synth_val": 5}
    if wrong == "changed":
        data.summary["data"]["synth_labels_sha256"] = ["0" * 64]
    if wrong == "folder is gone":
        data.summary["data"]["synth_dirs"].append(str(tmp_path / "gone"))
    if wrong == "no val":
        data.drawn = []
    if wrong != "no summary":
        (tmp_path / "summary.json").write_text(json.dumps(data.summary))
    data.argv += ["--synth-belt", str(data.folder)]
    with pytest.raises(SystemExit, match="nothing written"):
        S.main()
