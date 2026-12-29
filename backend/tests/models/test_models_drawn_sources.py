"""Task 15, points 1 and 2: the list of pictures a model has seen also names the real pictures inside its drawn sets. Pictures
are made up; the generator, the trainer and the gate script are the real ones."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_models_belt_trainer import _torch_python
from test_models_training_data_safety import _png, _rec, _sha, common  # noqa: F401 (common is a fixture)
from test_synth_safety import _load, patch_folder

TRAINING = Path(__file__).resolve().parents[3] / "training"
sys.path.insert(0, str(TRAINING))
from train import run_record  # noqa: E402


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Two made-up train pictures without a bar, and the real generator reading them from here."""
    R = _load("restraint_synth")
    recs = []
    (tmp_path / "data" / "train").mkdir(parents=True)
    for i in range(2):
        recs.append(_rec(tmp_path, f"n{i}.png", "train", data=_png(120, i), label="no_restraint_visible",
                         group_id="Day1 ", parent_image_id=f"Photo{i}"))
    (tmp_path / "training" / "data").mkdir(parents=True)
    man = tmp_path / "training" / "data" / "restraint_manifest.jsonl"
    man.write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    monkeypatch.setattr(R, "REPO", tmp_path)
    monkeypatch.setattr(R, "_REALBG_CACHE", None)

    def draw(name, n=12, **cond):
        R.generate(n, 1, tmp_path / name, cond, workers=1)
        return tmp_path / name

    def sources(*folders):
        return run_record.drawn_sources(list(folders), man.parent)

    return draw, sources, recs, man


def edit(path, change):
    path.write_text(json.dumps(change(json.loads(path.read_text(encoding="utf-8")))), encoding="utf-8")


def test_train_crops_behind_drawn_bars_are_named(world):
    draw, sources, recs, man = world
    d = draw("a", real_crop_bg=1.0)
    want = {"known": True, "why": [], "sha256": sorted(r["sha256"] for r in recs), "groups": ["day1"], "parents": ["photo0", "photo1"]}
    assert sources(d) == want
    man.write_text("\n".join(json.dumps(r | {"excluded": "taken back"}) for r in recs), encoding="utf-8")
    assert sources(d) == want  # it is in the drawn set all the same
    man.write_text(json.dumps(recs[0]), encoding="utf-8")  # one record is gone: nobody can say which day it was
    s = sources(d)
    assert not s["known"] and s["groups"] == ["day1"] and "source is not recorded" in s["why"][0]


def test_a_picture_that_was_replaced_is_not_taken_for_the_old_one(world):
    draw, sources, recs, man = world
    d = draw("a", real_crop_bg=1.0)
    man.write_text("\n".join(json.dumps(r | {"sha256": "0" * 64, "group_id": "day9"}) for r in recs), encoding="utf-8")
    s = sources(d)
    assert not s["known"] and "day9" not in s["groups"]


@pytest.mark.parametrize("renderer", ["restraint_synth", "belt_synth"])
@pytest.mark.parametrize("key", ["real_bg", "real_texture"])
def test_clips_of_patches_are_named(world, tmp_path, renderer, key):
    _, sources, _, _ = world
    bg = str(patch_folder(tmp_path / "bg", ("Clip_A", "clip_b")))
    _load(renderer).generate(12, 1, tmp_path / "t", {key: 1.0, "bg_dir": bg}, workers=1)
    s = sources(tmp_path / "t")
    assert s["known"] and s["groups"] == s["parents"] == ["clip:clip_a", "clip:clip_b"]
    edit(tmp_path / "t" / "meta.json", lambda m: m | {"background_photos": {k: v for k, v in m["background_photos"].items() if k != "clips"}})
    assert not sources(tmp_path / "t")["known"]


def test_patches_without_a_list_have_no_known_clip(world, tmp_path):
    draw, sources, _, _ = world
    d = draw("t", real_bg=1000.0, bg_dir=str(patch_folder(tmp_path / "bg", listed=False)), allow_eval_bg=True)
    assert not sources(d)["known"]


def test_only_a_set_that_says_it_has_no_photos_is_known_to_have_none(world, tmp_path):
    draw, sources, _, _ = world
    plain = draw("plain")
    assert sources(plain) == {"known": True, "why": [], "sha256": [], "groups": [], "parents": []} == sources()
    rows = [json.loads(x) for x in (plain / "labels.jsonl").read_text(encoding="utf-8").splitlines()]

    def old(name, meta, **change):
        d = tmp_path / name
        d.mkdir()
        out = [{k: v for k, v in (r | change).items() if v is not None} for r in rows]
        (d / "labels.jsonl").write_text("\n".join(map(json.dumps, out)), encoding="utf-8")
        if meta is not None:
            (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return d

    # as in the set t2_b1: no photo_content, but the settings say that no part got a photo texture
    assert sources(old("o1", {"conditions": {"real_texture": 0.0}}, photo_content=None))["known"]
    bad = [old("o2", {"conditions": {"real_texture": 0.35}}, photo_content=None),
           old("o3", {"conditions": {}}, photo_content=None), old("o4", None, photo_content=None),
           old("o5", {"conditions": {"real_texture": 0.0}}, photo_content=None, bg="real"),  # as in r1, r2 and r3
           old("o6", {}, bg="real_train_negative"), old("o7", {}, bg="something new"), old("o8", {}, bg=None),
           old("o9", {}, photo_content=True), old("o10", {}, texture_sources=["x.jpg"], photo_content=True), old("o11", []), tmp_path / "no_such_set"]
    for d in bad:
        s = sources(plain, d)
        assert not s["known"] and d.name in s["why"][0], d.name


def listed(tmp_path, drawn):
    """A made-up run with the real write_seen. Returns its folder and a function that asks for a gate on one test picture."""
    def pic(i, group, parent=None):
        path = tmp_path / f"pic{i}.png"
        path.write_bytes(_png(100, i))
        return SimpleNamespace(rid=f"r{i}", path=str(path), sha256=_sha(_png(100, i)), group=group, parent=parent, y=0)

    out = tmp_path / "runs" / "m"
    out.mkdir(parents=True)
    (out / "best.pt").write_bytes(b"checkpoint")
    (out / "m.onnx").write_bytes(b"model")
    val = [pic(2, "day2")]
    run_record.write_seen(out, {"train": [pic(1, "day1")], "val": val}, out / "m.onnx", out.parent, drawn=drawn)

    def ask(group, parent=None):
        run_record.require_honest_test("restraint", out / "m.onnx", _sha(b"model"), {"test": [pic(3, group, parent)], "val": val}, out.parent)

    return out, ask


def test_a_clip_inside_a_drawn_set_is_also_known_by_the_photo_of_a_crop(world, tmp_path):
    """dedupe_split.py gives crops of two clips that look alike one group, so a crop of clip b can have the group of clip a."""
    draw, sources, _, _ = world
    _, ask = listed(tmp_path, sources(draw("t", real_bg=1000.0, bg_dir=str(patch_folder(tmp_path / "bg", ("clip_b",))))))
    for group, parent in (("clip:clip_b", "clip:clip_b"), ("clip:clip_a", "clip:clip_b"), ("clip:clip_b", None)):
        with pytest.raises(SystemExit, match="1 test pictures"):
            ask(group, parent)
    ask("clip:clip_a", "clip:clip_a")


def test_a_drawn_set_nobody_can_vouch_for_reaches_the_list(tmp_path):
    none = {k: [] for k in run_record.KEYS}
    out, ask = listed(tmp_path, {"known": False, "why": ["made up"], **none, "groups": ["day7"]})
    seen = json.loads((out / run_record.SEEN).read_text(encoding="utf-8"))
    assert (seen["known"], seen["why"]) == (False, ["made up"]) and "day7" in seen["groups"] and "day7" in seen["trained"]["groups"]
    with pytest.raises(SystemExit, match="nobody can tell .*made up"):
        ask("day4")


def test_the_list_of_decoded_pictures_is_only_there_when_it_is_complete(tmp_path):
    """The gate and the final test look for copies in it. A crop behind a drawn bar that is not a train picture any more is
    not in it: then there is no such list, and what the model has seen counts as not known."""
    none = {"known": True, "why": [], **{k: [] for k in run_record.KEYS}}
    for name, sha, there in (("train", _sha(_png(100, 1)), True), ("moved", _sha(_png(100, 9)), False)):
        (tmp_path / name).mkdir()
        out, _ = listed(tmp_path / name, {**none, "sha256": [sha]})
        seen = json.loads((out / run_record.SEEN).read_text(encoding="utf-8"))
        assert seen["known"] is there and sha in seen["sha256"] and (seen["pixels"] is not None) is there
        assert seen["why"] == ([] if there else [run_record.NO_PIXELS])
        assert not there or [len(seen["pixels"][k]) for k in ("train", "val")] == [1, 1]


@pytest.mark.parametrize("gone", [False, True])
def test_a_picture_behind_drawn_bars_that_was_excluded_since_is_still_on_the_list(world, tmp_path, gone):
    """It is in neither train nor val any more, so only the drawn set still knows it. When its file is gone too, nobody can
    say what a copy of it looks like."""
    draw, _, recs, man = world
    d = draw("a", real_crop_bg=1.0)
    man.write_text("\n".join(json.dumps(r | {"excluded": "duplicate"}) for r in recs), encoding="utf-8")
    if gone:
        for r in recs:
            (tmp_path / r["path"]).unlink()
    drawn = run_record.drawn_sources([d], man.parent, tmp_path / "data" / "train", tmp_path)
    out, _ = listed(tmp_path, drawn)
    seen = json.loads((out / run_record.SEEN).read_text(encoding="utf-8"))
    assert seen["known"] is not gone
    if not gone:
        import cv2
        import numpy as np
        from train import data_checks as D

        copies = {D.pixels_sha256(cv2.imdecode(np.frombuffer((tmp_path / r["path"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)) for r in recs}
        assert copies <= set(seen["pixels"]["train"])


@pytest.mark.parametrize("complete", [True, False])
def test_the_decoded_pictures_of_an_earlier_model_are_taken_over(tmp_path, complete):
    """The trainers look the earlier list up before the training and hand it to write_seen."""
    first, _ = listed(tmp_path, None)
    if not complete:
        edit(first / run_record.SEEN, lambda s: s | {"pixels": None})
    earlier = run_record.earlier_list(first / "best.pt", _sha(b"checkpoint"), first.parent)
    path = tmp_path / "new.png"
    path.write_bytes(_png(50))
    new = SimpleNamespace(rid="new", path=str(path), sha256=_sha(_png(50)), group="day8", parent=None, y=0)
    out = first.parent / "second"
    out.mkdir()
    (out / "best.pt").write_bytes(b"second checkpoint")
    (out / "m.onnx").write_bytes(b"second model")
    run_record.write_seen(out, {"train": [new], "val": []}, out / "m.onnx", first.parent, first / "best.pt", None, earlier)
    pixels = json.loads((out / run_record.SEEN).read_text(encoding="utf-8"))["pixels"]
    if not complete:
        assert pixels is None
        return
    old = json.loads((first / run_record.SEEN).read_text(encoding="utf-8"))["pixels"]
    assert len(pixels["train"]) == 2 and set(old["train"]) < set(pixels["train"]) and pixels["val"] == old["val"]


@pytest.mark.parametrize("why", [None, 5])
def test_a_list_from_before_drawn_sets_were_checked_is_not_trusted(tmp_path, why):
    """Older code wrote known=true without looking inside the drawn sets."""
    out, ask = listed(tmp_path, None)
    ask("day4")
    edit(out / run_record.SEEN, lambda s: {k: v for k, v in (s | {"why": why}).items() if v is not None})
    with pytest.raises(SystemExit, match="nobody can tell .*before drawn sets were checked"):
        ask("day4")
    seen = run_record.find_seen(out / "best.pt", _sha(b"checkpoint"), out.parent, "checkpoint_sha256")
    assert seen["known"] is False  # so a model that goes on from this one is not known either


def test_pictures_that_are_val_or_test_today_are_named_before_training(common, tmp_path, monkeypatch, capsys):  # noqa: F811
    recs = [_rec(tmp_path, f"{s}.png", s, data=_png(90, i), label="OPEN", group_id=f"Day {s}", parent_image_id=f"Photo {s}")
            for i, s in enumerate(("train", "val", "test"))]
    for r in recs:
        (tmp_path / r["path"]).unlink()  # only the text of the list is read
    man = tmp_path / "restraint_manifest.jsonl"
    man.write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    none = {"known": True, "why": [], **{k: [] for k in run_record.KEYS}}

    def warned(*parts):
        why = run_record.warn_reused(common, "restraint", *parts)
        assert ("WARNING: with today's list" in capsys.readouterr().out) == bool(why)
        return why

    assert warned() == warned(None, None) == warned(none, None) == warned(none | {"groups": ["day train"]}) == []
    for part in ({"sha256": [recs[2]["sha256"]]}, {"groups": ["day test"]}, {"parents": ["photo test"]}):
        assert "1 test pictures" in warned(None, none | part)[0]
    assert "1 val pictures" in warned(none | {"groups": ["day val"]})[0]
    assert warned(none | {"groups": ["day val"], "trained": none}) == []  # an earlier model may have the same val pictures
    man.write_text("\n".join(json.dumps(r | {"excluded": "taken back"}) for r in recs), encoding="utf-8")
    assert warned(none | {"groups": ["day test"]}) == []


BELT = """
import sys
from pathlib import Path
training, t = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(training / "train"), str(training)]
import common as C, train_belt
C.REPO, C.DATA_TRAIN, C.MANIFESTS, C.RUNS = t, t / "data" / "train", t, t / "data" / "runs"
sys.argv = ["x", "--name", "b", "--synth", "a", "old", "--no-pretrained", "--epochs", "1", "--samples-per-epoch", "16", "--bs", "8", "--workers", "0"]
train_belt.main()
"""


def test_the_belt_trainer_lists_what_is_inside_its_drawn_sets(tmp_path):
    """A real, short training: one set names its clip, the other does not say where its photos come from."""
    py = _torch_python()
    if py is None:
        pytest.skip("no Python with torch here")
    B = _load("belt_synth")
    for seed, (name, clip) in enumerate((("a", "clip_a"), ("old", "clip_b")), 1):
        B.generate(60, seed, tmp_path / name, {"real_bg": 1.0, "bg_dir": str(patch_folder(tmp_path / f"bg_{name}", (clip,)))}, workers=1)
    edit(tmp_path / "old" / "meta.json", lambda m: {k: v for k, v in m.items() if k != "background_photos"})
    r = subprocess.run([py, "-c", BELT, str(TRAINING), str(tmp_path)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "CTD_TORCH_THREADS": "2"})
    assert r.returncode == 0, r.stderr[-2000:]
    seen = json.loads((tmp_path / "data" / "runs" / "b" / run_record.SEEN).read_text(encoding="utf-8"))
    assert not seen["known"] and "drawn set old" in seen["why"][0] and len(seen["why"]) == 1
    assert seen["groups"] == seen["trained"]["groups"] == ["clip:clip_a"]


SCRIPT = """
import json, sys
from pathlib import Path
training, t = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(training / "train"), str(training / "synth"), str(training)]
import common as C, restraint_synth as R, train_restraint
from eval import eval_restraint as E
C.REPO = R.REPO = t
C.DATA_TRAIN, C.MANIFESTS, C.RUNS = t / "data" / "train", t / "training" / "data", t / "data" / "runs"
E.GATE, E.REPORTS = t / "gate.json", t / "reports"
make = C.make_model
C.make_model = lambda k: make(k, pretrained=False)  # offline
man = C.MANIFESTS / "restraint_manifest.jsonl"
days = json.loads((t / "days.json").read_text())
def use(**split):
    man.write_text("".join(json.dumps(r | {"split": split[d]}) + "\\n" for d in split for r in days[d]))
def gate(name):
    sys.argv = ["x", "--model", str(C.RUNS / "m" / "restraint_classifier.onnx"), "--name", name, "--split", "test", "--write-gate"]
    try:
        E.main()
        return "written"
    except SystemExit as e:
        return str(e)
use(day1="train", val="val")
R.generate(60, 1, t / "data" / "synth" / "s", {"real_crop_bg": 1.0}, workers=1)
use(day1="test", val="val", day3="train")  # the attack: day1 is moved to test, its pictures stay inside the drawn set
sys.argv = ["x", "--name", "m", "--synth", "data/synth/s", "--real", "--epochs", "1", "--samples-per-epoch", "16", "--bs", "8", "--workers", "0"]
train_restraint.main()
out = {"attack": gate("attack"), "gate_after_attack": E.GATE.exists()}
use(day1="train", val="val", day3="train", day4="test")  # the honest control: the same model, a day it never saw
out["control"] = gate("control")
(t / "out.json").write_text(json.dumps(out))
"""


def test_a_day_behind_drawn_bars_that_is_moved_to_test_is_refused(tmp_path):
    """End to end: draw on real train crops, move that day to test, train on the drawn set, ask for a gate."""
    py = _torch_python()
    if py is None:
        pytest.skip("no Python with torch here")
    (tmp_path / "data" / "train").mkdir(parents=True)
    (tmp_path / "training" / "data").mkdir(parents=True)
    days, i = {}, 0
    for day, labels in {"day1": ["no_restraint_visible"] * 5 + ["OPEN"], "val": ["OPEN", "CLOSED_UNVERIFIED"] * 5,
                        "day3": ["OPEN", "CLOSED_UNVERIFIED"] * 4, "day4": ["OPEN"] * 6}.items():
        days[day] = []
        for label in labels:
            i += 1
            days[day].append(_rec(tmp_path, f"i{i}.png", "", data=_png(20 + 9 * (i % 20), i), label=label, group_id=day))
    (tmp_path / "days.json").write_text(json.dumps(days), encoding="utf-8")
    r = subprocess.run([py, "-c", SCRIPT, str(TRAINING), str(tmp_path)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "CTD_TORCH_THREADS": "2"})
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads((tmp_path / "out.json").read_text())
    warned = r.stdout.index("WARNING: with today's list the safety gate and the final test will refuse")
    assert "restraint: 6 test pictures" in r.stdout[warned:] and warned < r.stdout.index('"epoch": 0')  # said before the training
    assert "refused: restraint: 6 test pictures" in out["attack"] and not out["gate_after_attack"]
    assert out["control"] == "written"
    model = (tmp_path / "data" / "runs" / "m" / "restraint_classifier.onnx").read_bytes()
    entry = json.loads((tmp_path / "gate.json").read_text())["models"]["restraint_classifier.onnx"]
    assert entry["model_sha256"] == _sha(model) and entry["n_human_test"] == 6 and len(entry["seen_sha256"]) == 64


GO_ON = """
import sys
from pathlib import Path
training, t = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(training / "train"), str(training)]
import common as C, train_restraint
C.REPO, C.DATA_TRAIN, C.MANIFESTS, C.RUNS = t, t / "data" / "train", t, t / "data" / "runs"
make, export = C.make_model, C.export_onnx
C.make_model = lambda k: make(k, pretrained=False)  # offline
def train(*args):
    sys.argv = ["x", "--real", "--epochs", "1", "--samples-per-epoch", "16", "--bs", "8", "--workers", "0", *args]
    train_restraint.main()
def moved(*a):  # somebody tidies up while the training runs
    (C.RUNS / "old" / "best.pt").unlink()
    export(*a)
train("--name", "old")
(C.RUNS / "old" / "seen.json").unlink()  # like every model from before the list
C.export_onnx = moved
train("--name", "new", "--init", str(C.RUNS / "old" / "best.pt"))
"""


def test_going_on_from_a_model_without_a_list_warns_before_training(tmp_path):
    py = _torch_python()
    if py is None:
        pytest.skip("no Python with torch here")
    (tmp_path / "data" / "train").mkdir(parents=True)
    recs = [_rec(tmp_path, f"i{i}.png", "train" if i % 2 else "val", data=_png(20 + 5 * i, i), group_id=f"day{i % 2}",
                 label=("OPEN", "CLOSED_UNVERIFIED")[i // 2 % 2]) for i in range(24)]
    (tmp_path / "restraint_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    r = subprocess.run([py, "-c", GO_ON, str(TRAINING), str(tmp_path)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "CTD_TORCH_THREADS": "2"})
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.count("WARNING: this model can never pass") == 1
    assert '"epoch": 0' in r.stdout.split("WARNING: this model can never pass")[1]  # said before the training, not after it
    why = {"known": False, "why": ["it went on from a model without such a list"]}
    runs = tmp_path / "data" / "runs"
    assert json.loads((runs / "new" / "summary.json").read_text())["seen"] == why
    assert json.loads((runs / "old" / "summary.json").read_text())["seen"] == {"known": True, "why": []}
    seen = json.loads((runs / "new" / "seen.json").read_text())
    assert {k: seen[k] for k in why} == why and len(seen["sha256"]) == 24
