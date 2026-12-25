"""Second labeller check (training/data/second_opinion.py): blind copy, comparison, real manifest untouched."""

from __future__ import annotations

import importlib
import json
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

TRAINING = Path(__file__).resolve().parents[3] / "training"
MODULES = ("common", "server", "second_opinion")
LABELS = ("UNBUCKLED", "BUCKLED")


@pytest.fixture
def so(tmp_path, monkeypatch):
    for d in ("data", "label_tool"):
        monkeypatch.syspath_prepend(str(TRAINING / d))
    for name in MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    mod = importlib.import_module("second_opinion")
    monkeypatch.setattr(mod.C, "REPO", tmp_path)
    monkeypatch.setattr(mod.C, "MANIFEST_DIR", tmp_path)
    monkeypatch.setattr(mod.server, "REPO", tmp_path)
    monkeypatch.setattr(mod.server, "DATA_ROOT", tmp_path / "data" / "train")
    monkeypatch.setattr(mod.server, "LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(mod, "FOLDER", tmp_path / "data" / "second_opinion")

    def row(i, **kw):
        path = f"data/train/{i}.png"
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(b"png")
        base = {"id": f"p{i:03d}", "path": path, "task": "belt", "source": "own_footage", "split": "train",
                "label": LABELS[i % 2], "label_source": "human", "label_note": "mine"}  # fmt: skip
        return mod.C.make_record(**{**base, **kw})

    mod.C.write_manifest("belt", [
        *(row(i) for i in range(10)), row(10, label_source="staged"), row(11, excluded="human_excluded"),
        row(12, source="open_images"), row(13, path="data/train/missing.png"), row(14, label=None, label_source=None)])  # fmt: skip
    yield mod
    for name in MODULES:
        sys.modules.pop(name, None)


def answer(so, answers, round_no=1):
    """What the label tool writes when the teammate answers. ``None`` means they excluded the picture."""
    rows = so.read_blind("belt", round_no)
    for r in rows:
        if r["id"] in answers:
            a = answers[r["id"]]
            r.update({"excluded": "human_excluded"} if a is None else {"label": a, "label_source": "human"})
    so.blind_path("belt", round_no).write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_only_our_own_confirmed_pictures_are_picked(so):
    assert {r["id"] for r in so.pick("belt", 1)} == {f"p{i:03d}" for i in range(10)}
    assert len(so.pick("belt", 2, 4)) == 4


def test_starting_again_keeps_the_answers(so):
    so.pick("belt", 1)
    answer(so, {"p000": "BUCKLED"})
    assert next(r for r in so.pick("belt", 1) if r["id"] == "p000")["label"] == "BUCKLED"


def test_compare_counts_from_the_start_and_shows_what_is_still_open(so, capsys):
    real = (so.C.MANIFEST_DIR / "belt_manifest.jsonl").read_bytes()
    so.pick("belt", 1)
    same = {f"p{i:03d}": LABELS[i % 2] for i in range(3, 9)}
    answer(so, {"p000": "BUCKLED", "p001": "unsure", "p002": "unsure", "p009": None, **same})
    c = so.compare("belt", 1)
    assert (c["asked"], c["answered"], len(c["disagreed"]), len(c["open"]), c["excluded"]) == (10, 9, 3, 3, ["p009"])
    so.main(["compare", "--task", "belt"])
    out = capsys.readouterr().out
    assert "disagreed on 3 (33%). 1 of those mix up safe and unsafe" in out  # "unsure" is not a mix-up
    assert "too many" in out and "NOT FINISHED" not in out
    assert (so.C.MANIFEST_DIR / "belt_manifest.jsonl").read_bytes() == real

    rows = so.C.read_manifest("belt")
    rows[0]["label"] = "BUCKLED"  # you agree after looking again
    so.C.write_manifest("belt", rows)
    c = so.compare("belt", 1)
    assert len(c["disagreed"]) == 3 and [r["id"] for r in c["open"]] == ["p001", "p002"]


def served(handler, path):
    http = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{http.server_port}{path}") as r:
            return r.read().decode()
    finally:
        http.shutdown()
        http.server_close()


def test_the_teammate_never_sees_your_answers(so, monkeypatch):
    seen = {}
    monkeypatch.setattr(so, "serve", lambda handler, port, hint: seen.update(body=served(handler, "/api/items?task=belt")))
    so.main(["start", "--task", "belt"])
    items = json.loads(seen["body"])["items"]
    assert len(items) == 10 and all(i["label"] is i["label_note"] is i["label_source"] is None for i in items)
    assert "own_label" not in seen["body"] and "mine" not in seen["body"]
    assert so.FOLDER in so.server.LOG.parents and so.FOLDER in so.C.MANIFEST_DIR.parents  # writes go to the copy


def test_fix_lists_only_open_disagreements(so):
    so.pick("belt", 1)
    answer(so, {"p000": "BUCKLED", "p001": "BUCKLED", "p002": None})
    d = json.loads(served(so.fix_handler(1), "/api/items?task=belt"))
    assert {i["id"]: (i["label"], i["label_note"]) for i in d["items"]} == {
        "p000": ("UNBUCKLED", "teammate said BUCKLED"),
        "p002": ("UNBUCKLED", "teammate excluded this picture"),
    }
    assert json.loads(served(so.fix_handler(1), "/api/items?task=phone"))["items"] == []


@pytest.mark.parametrize("argv", [["compare", "--task", "belt"], ["fix", "--task", "belt"], ["start", "--task", "phone"]])
def test_nothing_to_do_gives_a_reason(so, argv):
    with pytest.raises(SystemExit, match="(?i)no (belt|phone)"):
        so.main(argv)
