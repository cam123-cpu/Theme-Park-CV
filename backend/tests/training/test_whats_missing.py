"""What is still missing after a filming day (training/data/whats_missing.py). Made-up pictures in a temporary folder."""

from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "training" / "data"
GREY = {"dark": 30, "normal": 120, "bright": 220}
BAR = {"up": "OPEN", "halfway": "PARTIAL", "down": "CLOSED_UNVERIFIED", "covered": "no_restraint_visible"}
BELT = {"off": "UNBUCKLED", "on": "BUCKLED", "covered": "no_belt_visible"}


@pytest.fixture
def wm(monkeypatch):
    monkeypatch.syspath_prepend(str(DATA))
    for m in ("whats_missing", "check_data"):
        monkeypatch.delitem(sys.modules, m, raising=False)
    yield importlib.import_module("whats_missing")
    for m in ("whats_missing", "check_data"):
        sys.modules.pop(m, None)


class Footage:
    """Made-up lists and grey pictures of the wanted brightness."""

    def __init__(self, root):
        self.root, self.n = root, 0
        self.sets = {"restraint": [], "belt": [], "phone": []}

    def _record(self, task, label, by, split, light, **extra):
        self.n += 1
        rid = extra.pop("id", f"own_{self.n}")
        path = f"data/train/{task}/own/{rid}.png"
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.root / path), np.full((8, 8, 3), GREY[light], np.uint8))
        return {"id": rid, "path": path, "task": task, "label": label, "label_source": by if label else None,
                "source": "own_footage", "split": split, "group_id": f"own:mock:{split}", **extra}  # fmt: skip

    def seat(self, bar, belt, light, split="train", by="human", belt_by=None, **extra):
        r = self._record("restraint", BAR.get(bar, bar), by, split, light, **extra)
        self.sets["restraint"].append(r)
        b = BELT.get(belt, belt)
        self.sets["belt"].append({**r, "task": "belt", "label": b, "label_source": (belt_by or by) if b else None})
        return r

    def phone(self, label, light, split="train", by="human", **extra):
        r = self._record("phone", label, by, split, light, **extra)
        self.sets["phone"].append(r)
        return r

    def everything(self, wm, split="train", skip=(), times=3):
        for bar, belt in wm.PLANNED:
            for light in GREY:
                if (bar, belt, light) not in skip:
                    for _ in range(times):
                        self.seat(bar, belt, light, split)
        for label in ("phone", "no_phone"):
            for light in GREY:
                if (label, light) not in skip:
                    for _ in range(times):
                        self.phone(label, light, split)

    def save(self):
        for task, recs in self.sets.items():
            (self.root / f"{task}_manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


@pytest.fixture
def f(tmp_path):
    return Footage(tmp_path)


def run(wm, root, capsys):
    code = wm.main(["--manifest-dir", str(root), "--root", str(root)])
    return code, capsys.readouterr().out


def film_more(out):
    return re.findall(r"^\d\. film more: (.+)$", out, re.M)


def row(out, split, name):
    """The cells of one table row, as text."""
    block = out.split(f"== {split} ", 1)[1].split("\n== ", 1)[0]
    return re.split(r"\s{2,}", next(x for x in block.splitlines() if x.startswith(name)).strip())[1:4]


def test_finds_the_gap_left_on_purpose(wm, f, tmp_path, capsys):
    f.everything(wm, skip={("halfway", "off", "dark")})
    f.save()
    code, out = run(wm, tmp_path, capsys)
    gaps = film_more(out)
    assert code == 0 and len(gaps) == 5
    assert gaps[0] == "bar halfway, belt off, dark (train: 0 confirmed, 0 suggested)"
    assert all("3 confirmed" in g for g in gaps[1:])


def test_finds_a_phone_gap(wm, f, tmp_path, capsys):
    f.everything(wm, skip={("phone", "dark")})
    f.save()
    assert film_more(run(wm, tmp_path, capsys)[1])[0] == "phone in hand, dark (train: 0 confirmed, 0 suggested)"


def test_the_five_emptiest_come_first_and_the_rest_is_counted(wm, f, tmp_path, capsys):
    dark = {(bar, belt, "dark") for bar, belt in wm.PLANNED}
    f.everything(wm, skip=dark)
    f.save()
    out = run(wm, tmp_path, capsys)[1]
    assert len(film_more(out)) == 5 and all(", dark (" in g for g in film_more(out))
    assert "3 more are just as empty" in out  # 8 dark combinations, 5 shown


def test_confirmed_and_suggested_are_shown_apart(wm, f, tmp_path, capsys):
    f.seat("up", "off", "normal")
    f.seat("up", "off", "normal", by="staged")
    f.seat("up", "off", "normal", by="human", belt_by="staged")  # half confirmed is not confirmed
    f.phone("phone", "bright", by="staged")
    f.save()
    out = run(wm, tmp_path, capsys)[1]
    assert row(out, "train", "bar up, belt off") == ["0 + 0", "1 + 2", "0 + 0"]
    assert row(out, "train", "phone in hand") == ["0 + 0", "0 + 0", "0 + 1"]


def test_a_suggestion_counts_as_filmed(wm, f, tmp_path, capsys):
    """Right after filming nothing is confirmed. What is filmed needs a label, not another film."""
    f.everything(wm, skip={("up", "on", "bright")})
    for recs in f.sets.values():
        for r in recs:
            r["label_source"] = "staged"
    f.save()
    gaps = film_more(run(wm, tmp_path, capsys)[1])
    assert gaps[0].startswith("bar up, belt on, bright") and "0 confirmed, 3 suggested" in gaps[1]


def test_every_split_is_counted_and_a_day_not_filmed_is_not_a_gap(wm, f, tmp_path, capsys):
    f.everything(wm, "train")
    f.everything(wm, "val", skip={("down", "covered", "normal")})
    f.save()
    out = run(wm, tmp_path, capsys)[1]
    assert row(out, "train", "bar down, belt covered")[1] == "3 + 0"
    assert row(out, "val", "bar down, belt covered")[1] == "0 + 0"
    assert film_more(out)[0] == "bar down, belt covered, normal light (val: 0 confirmed, 0 suggested)"
    assert "== test (filming day 3) ==\nNo footage of our own yet." in out
    assert not any("(test:" in g for g in film_more(out))


@pytest.mark.parametrize("where", ["restraint", "belt"])
def test_excluded_pictures_are_left_out(wm, f, tmp_path, capsys, where):
    f.seat("up", "off", "normal")
    gone = f.seat("up", "off", "normal")
    f.phone("phone", "normal")
    f.phone("phone", "normal", excluded="human_excluded")
    f.phone("phone", "normal", seat_crop_id=gone["id"])  # its seat picture is excluded
    next(r for r in f.sets[where] if r["id"] == gone["id"])["excluded"] = None  # the key alone excludes it
    f.save()
    out = run(wm, tmp_path, capsys)[1]
    assert row(out, "train", "bar up, belt off")[1] == "1 + 0"
    assert row(out, "train", "phone in hand")[1] == "1 + 0"


def test_only_our_own_footage_counts(wm, f, tmp_path, capsys):
    f.seat("up", "off", "normal")
    f.seat("up", "off", "normal", source="wikimedia_commons")
    f.phone("phone", "normal", source="open_images")
    f.save()
    out = run(wm, tmp_path, capsys)[1]
    assert row(out, "train", "bar up, belt off")[1] == "1 + 0"
    assert row(out, "train", "phone in hand")[1] == "0 + 0"


def test_pictures_without_a_label_are_not_called_missing_footage(wm, f, tmp_path, capsys):
    f.everything(wm)
    f.seat(None, None, "normal")
    f.seat("up", "unsure", "normal")
    f.phone(None, "dark")
    f.save()
    out = run(wm, tmp_path, capsys)[1]
    assert "2 seat pictures and 1 phone pictures are not counted: no label yet, or \"unsure\"" in out
    assert "Label them first" in out.split("THE EMPTIEST", 1)[1]


def test_missing_and_broken_pictures_are_reported_not_guessed(wm, f, tmp_path, capsys):
    f.everything(wm)
    a, b = f.seat("up", "off", "dark"), f.seat("up", "off", "dark")
    (tmp_path / a["path"]).unlink()
    (tmp_path / b["path"]).write_bytes(b"not a picture")
    f.sets["phone"].append({"id": "x", "source": "own_footage", "split": "train", "label": "phone", "label_source": "human"})
    f.save()
    code, out = run(wm, tmp_path, capsys)
    assert code == 0 and "3 pictures are not counted: missing on this computer, or not readable" in out
    assert row(out, "train", "bar up, belt off")[0] == "3 + 0"
    assert "this list can be wrong" in out.split("THE EMPTIEST", 1)[1]


def test_all_pictures_missing_gives_no_advice(wm, f, tmp_path, capsys):
    f.seat("up", "off", "dark")
    f.save()
    for p in (tmp_path / "data").rglob("*.png"):
        p.unlink()
    code, out = run(wm, tmp_path, capsys)
    assert code == 0 and not film_more(out) and "No picture could be counted" in out


@pytest.mark.parametrize("lists", ["none", "empty", "public only"])
def test_no_footage_yet_is_said_honestly(wm, f, tmp_path, capsys, lists):
    if lists == "public only":
        f.phone("phone", "normal", source="open_images")
    if lists != "none":
        f.save()
    code, out = run(wm, tmp_path, capsys)
    assert code == 0 and "No footage of our own yet, so nothing can be said about what is missing." in out
    assert not film_more(out)


def test_a_broken_list_is_named_and_gives_no_advice(wm, f, tmp_path, capsys):
    f.everything(wm)
    f.save()
    with (tmp_path / "belt_manifest.jsonl").open("a") as x:
        x.write("{broken\n")
    code, out = run(wm, tmp_path, capsys)
    assert code == 1 and "belt_manifest.jsonl line" in out and "is not valid JSON" in out and not film_more(out)


def test_a_picture_without_a_split_is_reported(wm, f, tmp_path, capsys):
    f.seat("up", "off", "normal")
    f.seat("up", "off", "normal", split=None)
    f.save()
    assert "1 pictures have no train, val or test split" in run(wm, tmp_path, capsys)[1]


@pytest.mark.parametrize("grey,light", [(0, "dark"), (79, "dark"), (80, "normal"), (159, "normal"), (160, "bright")])
def test_light_is_measured_from_the_picture(wm, tmp_path, grey, light):
    cv2.imwrite(str(tmp_path / "a.png"), np.full((5, 5, 3), grey, np.uint8))
    assert wm.light_of(tmp_path / "a.png") == light


def test_nothing_is_changed(wm, f, tmp_path, capsys):
    f.everything(wm, skip={("up", "off", "dark")}, times=1)
    f.save()

    def everything():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}

    before = everything()
    real = {p: p.read_bytes() for p in DATA.glob("*_manifest.jsonl")}
    run(wm, tmp_path, capsys)
    assert wm.main([]) == 0  # the real lists, as a person runs it
    assert everything() == before and {p: p.read_bytes() for p in DATA.glob("*_manifest.jsonl")} == real


def test_the_ranked_combinations_are_the_ones_the_guide_films(wm):
    """A combination that nobody films would be empty for ever, and hide the real gaps."""
    guide = (REPO / "docs" / "FILMING.md").read_text(encoding="utf-8")
    names = re.findall(r"^\| \d+ \| `bar-(\w+)_belt-(\w+)` \|", guide, re.M)
    assert set(wm.PLANNED) == {*names, ("covered", "covered")} and "`lap-covered`" in guide
    assert "training/data/whats_missing.py" in guide
