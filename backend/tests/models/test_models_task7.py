"""Task 7: the timing and bad-picture scripts, with tiny made-up models. Nothing here checks how fast a computer is."""

from __future__ import annotations

import getpass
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
    assert (r["dangerous"], r["wrong"], r["cannot_score"], r["false_alarm_confident"]) == (0, 1, 2, 1)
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
