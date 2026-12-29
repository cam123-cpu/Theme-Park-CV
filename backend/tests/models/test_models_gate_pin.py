"""The reviewed gate entry is pinned beside its model (task 16, review item 2).

A model may certify only when the exact entry of training/eval/gate.json is pinned in ``model_table.LOCAL_MODELS``. Counts
alone, another gate file or an environment variable never open a gate. Every model here is a stub: this proves the rule,
not that any model works.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from app.vision import belt as B
from app.vision import model_table as M
from app.vision import phone_classifier as P
from app.vision import restraint as R
from app.vision.paths import REPO_ROOT

MODEL = b"\x3a\x00"
SHA = hashlib.sha256(MODEL).hexdigest()
COMMON = {"model_sha256": SHA, "seen_sha256": "5" * 64, "refused_because": [], "passed": True, "criteria": "text",
          "evaluated": "2027-01-10T10:00:00", "n_human_test": 600}
MODELS = {
<<<<<<< ours
    R.RESTRAINT_MODEL_FILE: (R, R.restraint_gate, {**COMMON, "threshold": 0.95, "n_human_unsafe": 400, "false_secure_human": 0,
                                                       "n_human_open": 200, "false_secure_human_open": 0, "n_human_partial": 200,
                                                       "false_secure_human_partial": 0, "n_human_not_visible": 200,
                                                       "not_visible_called_secure_human": 0}),
    B.BELT_MODEL_FILE: (B, B.belt_gate, {**COMMON, "threshold": 0.95, "n_human_unbuckled": 400, "false_buckled_human": 0,
=======
    R.RESTRAINT_MODEL_FILE: (R, R.restraint_gate, {**COMMON, "threshold": 0.95, "n_human_unsafe": 400, "false_secure_human": 0}),
    B.BELT_MODEL_FILE: (B, B.belt_gate, {**COMMON, "threshold": 0.95, "n_human_unbuckled": 400, "n_human_buckled": 100, "false_buckled_human": 0,
>>>>>>> theirs
                                              "n_human_not_visible": 100, "not_visible_called_buckled_human": 0, "n_non_human_unbuckled": 0, "false_buckled_non_human": 0}),
    P.PHONE_MODEL_FILE: (P, P.phone_gate, {**COMMON, "threshold": 0.7, "n_human_positive": 120, "tp_human": 100, "fp_human": 0}),
}


@pytest.fixture(params=list(MODELS))
def case(request, tmp_path, monkeypatch):
    """(entry, ask): ``ask(entry, pin)`` is the app's answer about that entry with that pin."""
    monkeypatch.delenv(R.GATE_FILE_ENV, raising=False)
    monkeypatch.delenv(R.GATE_REVIEW_ENV, raising=False)
    name = request.param
    mod, gate, entry = MODELS[name]
    path, file = tmp_path / name, tmp_path / "gate.json"
    path.write_bytes(MODEL)

    def ask(entry, pin, *, by_env=False, text=None):
        monkeypatch.setattr(mod, "LOCAL_BY_FILENAME", {name: M.ModelSpec(name, "", 2, SHA, "t", False, "t", "l", pin)})
        file.write_text(text or json.dumps({"models": {name: entry}}), encoding="utf-8")
        return gate(path) if by_env else gate(path, file)

    ask.name = name
    return dict(entry), ask


def test_only_the_pinned_entry_passes(case):
    entry, ask = case
    pin = M.gate_entry_hash(entry)
    assert ask(entry, pin).passed
    for other in ("", "0" * 64, pin.upper(), pin[:-1]):
        d = ask(entry, other)
        assert not d.passed and "gate entry is not" in d.reason


def test_any_changed_added_or_missing_field_is_not_gated(case):
    entry, ask = case
    pin = M.gate_entry_hash(entry)
    changed = [{**entry, k: v} for k, old in entry.items()
               for v in ([old + 1, float(old)] if type(old) is int else [old + 0.01] if type(old) is float else
                         [not old, int(old)] if type(old) is bool else [old + "x"] if type(old) is str else [["x"], None])]
    changed += [{k: v for k, v in entry.items() if k != gone} for gone in entry]
    changed += [{**entry, "extra": None}, {**entry, "n_human_test ": 600}]
    for e in changed:
        d = ask(e, pin)
        assert not d.passed and d.reason, e
    assert "a field was changed" in ask({**entry, "criteria": "other"}, pin).reason


def test_the_pin_is_about_the_content_not_the_file(case):
    entry, ask = case
    pin = M.gate_entry_hash(entry)
    back = dict(reversed(entry.items()))
    text = json.dumps({"models": {"another.onnx": {"x": 1}, ask.name: back}}, indent=3).replace("\n", "\r\n")
    assert ask(None, pin, text=text).passed


def test_an_entry_that_has_no_canonical_form_is_never_pinned(case):
    entry, ask = case
    assert M.gate_entry_hash({"x": float("nan")}) is None
    for pin in ("", "None"):
        assert not ask({**entry, "note": float("nan")}, pin).passed
    deep = []
    for _ in range(100_000):
        deep = [deep]
    assert M.gate_entry_hash({"x": deep}) is None


@pytest.mark.parametrize("flag", [None, "", "0", "yes", "true"])
def test_the_variable_alone_gates_nothing(case, monkeypatch, tmp_path, flag):
    entry, ask = case
    monkeypatch.setenv(R.GATE_FILE_ENV, str(tmp_path / "gate.json"))
    if flag is not None:
        monkeypatch.setenv(R.GATE_REVIEW_ENV, flag)
    d = ask(entry, M.gate_entry_hash(entry), by_env=True)
    assert not d.passed and R.GATE_FILE_ENV in d.reason and R.GATE_REVIEW_ENV in d.reason
    assert str(tmp_path) not in d.reason


def test_the_review_flag_never_replaces_the_pin(case, monkeypatch, tmp_path):
    entry, ask = case
    monkeypatch.setenv(R.GATE_FILE_ENV, str(tmp_path / "gate.json"))
    monkeypatch.setenv(R.GATE_REVIEW_ENV, "1")
    assert ask(entry, M.gate_entry_hash(entry), by_env=True).passed
    d = ask(entry, "", by_env=True)
    assert not d.passed and "is not pinned" in d.reason


def test_a_refused_variable_does_not_fall_back_to_the_file_of_the_repo(case, monkeypatch, tmp_path):
    """Somebody may point it at an empty file to switch a gate off. That must never leave the gate open."""
    entry, ask = case
    monkeypatch.setattr(R, "REPO_ROOT", tmp_path)
    repo = tmp_path / "training" / "eval" / "gate.json"
    repo.parent.mkdir(parents=True)
    repo.write_text(json.dumps({"models": {ask.name: entry}}))
    pin = M.gate_entry_hash(entry)
    assert ask(entry, pin, by_env=True).passed  # no variable: the file of the repo
    monkeypatch.setenv(R.GATE_FILE_ENV, str(tmp_path / "nothing.json"))
    assert not ask(entry, pin, by_env=True).passed


def test_a_bad_phone_entry_without_a_pin_can_only_add_phones(tmp_path, monkeypatch):
    _, gate, entry = MODELS[P.PHONE_MODEL_FILE]
    file = tmp_path / "gate.json"
    (tmp_path / P.PHONE_MODEL_FILE).write_bytes(MODEL)
    monkeypatch.setattr(P, "LOCAL_BY_FILENAME", {P.PHONE_MODEL_FILE: M.ModelSpec(P.PHONE_MODEL_FILE, "", 2, SHA, "t", False, "t", "l")})
    for thr, used in ((0.7, 0.7), (0.98, P.DEFAULT_THRESHOLD)):
        file.write_text(json.dumps({"models": {P.PHONE_MODEL_FILE: {**entry, "threshold": thr}}}))
        d = gate(tmp_path / P.PHONE_MODEL_FILE, file)
        assert (d.passed, d.threshold) == (False, used)


def test_every_pin_of_today_belongs_to_a_passed_entry_of_that_model():
    """No entry is pinned today. A pin that comes later must be for the committed entry, and the app must agree with it."""
    entries = json.loads((REPO_ROOT / "training" / "eval" / "gate.json").read_text(encoding="utf-8"))["models"]
    for spec in M.LOCAL_MODELS:
        gate = MODELS[spec.filename][1]
        d = gate(REPO_ROOT / "models" / spec.filename, REPO_ROOT / "training" / "eval" / "gate.json", file_sha256=spec.sha256)
        assert d.passed is bool(spec.gate_entry_sha256), spec.filename
        if spec.gate_entry_sha256:
            assert spec.gate_entry_sha256 == M.gate_entry_hash(entries[spec.filename])


def test_downloaded_models_have_no_gate_entry():
    assert all(m.gate_entry_sha256 == "" for m in M.MODELS)
