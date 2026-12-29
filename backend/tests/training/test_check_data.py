"""The data check (training/data/check_data.py). Fake manifests and fake image files in a temporary folder only."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[3] / "training" / "data"
DAYS = {"train": "2027-01-05", "val": "2027-01-06", "test": "2027-01-07"}


@pytest.fixture
def cd(monkeypatch):
    monkeypatch.syspath_prepend(str(DATA))
    monkeypatch.delitem(sys.modules, "check_data", raising=False)
    yield importlib.import_module("check_data")
    sys.modules.pop("check_data", None)


def rec(task, n, label, split, *, source="own_footage", label_source="human", day=None, **extra):
    day = day or DAYS[split]
    group = f"own:mock:{day}" if source == "own_footage" else f"web:{n}"
    rid = f"{source}_{task}_{split}_{label}_{label_source}_{n}"
    return {"id": rid, "path": f"data/train/{task}/{rid}.png", "task": task, "label": label,
            "label_source": label_source, "source": source, "split": split, "group_id": group,
            "capture_day": day, "clip_id": f"clip{split}", "camera_id": "cam1", **extra}  # fmt: skip


def ready_set():
    """The smallest data set that is READY for all three tasks."""
    s = {t: [rec(t, 0, lab, "train"), rec(t, 0, lab, "val")]
         for t, lab in (("restraint", "OPEN"), ("belt", "UNBUCKLED"), ("phone", "phone"))}  # fmt: skip
    s["restraint"] += [rec("restraint", i, "OPEN" if i % 2 else "PARTIAL", "test") for i in range(200)]
    s["belt"] += [rec("belt", i, "UNBUCKLED", "test") for i in range(200)]
    s["belt"] += [rec("belt", i, "no_belt_visible", "test") for i in range(200)]
    s["phone"] += [rec("phone", i, "phone", "test") for i in range(50)]
    s["phone"] += [rec("phone", i, "no_phone", "test") for i in range(150)]
    return s


def write(tmp_path, sets, *, files=True):
    for task, recs in sets.items():
        (tmp_path / f"{task}_manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        if files:
            for r in recs:
                p = tmp_path / r["path"]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"fake")


def run(cd, tmp_path, capsys):
    code = cd.main(["--manifest-dir", str(tmp_path), "--root", str(tmp_path)])
    return code, capsys.readouterr().out


def reasons(cd, tmp_path):
    return {r["task"]: r["reasons"] for r in cd.check(tmp_path, tmp_path)}


def test_ready(cd, tmp_path, capsys):
    write(tmp_path, ready_set())
    code, out = run(cd, tmp_path, capsys)
    assert code == 0
    assert out.count("\nREADY") == 3 and "Overall: READY" in out
    assert "test : 1 day(s) [own:mock:2027-01-07]" in out
    assert "200 / 200" in out  # 200 UNBUCKLED in test, all confirmed


@pytest.mark.parametrize(
    "task,label,need",
    [("restraint", "PARTIAL", "OPEN or PARTIAL 199/200"), ("belt", "UNBUCKLED", "UNBUCKLED 199/200"),
     ("phone", "no_phone", "wrist crops (phone or no_phone) 199/200")],
)  # fmt: skip
def test_one_short_of_the_test_day_is_not_ready(cd, tmp_path, capsys, task, label, need):
    s = ready_set()
    s[task].remove(next(r for r in s[task] if r["label"] == label and r["split"] == "test"))
    write(tmp_path, s)
    code, out = run(cd, tmp_path, capsys)
    assert code == 1 and need in out
    r = reasons(cd, tmp_path)
    assert r[task] and all(not v for t, v in r.items() if t != task)


def with_hidden_belts(n):
    s = ready_set()
    s["belt"] = [r for r in s["belt"] if r["label"] != "no_belt_visible"]
    s["belt"] += [rec("belt", i, "no_belt_visible", "test") for i in range(n)]
    return s


def test_no_hidden_belt_on_the_test_day_is_not_ready(cd, tmp_path, capsys):
    s = with_hidden_belts(0)
    s["belt"] += [rec("belt", i, "no_belt_visible", "train") for i in range(5)]  # another day does not help
    s["belt"] += [rec("belt", i, "no_belt_visible", "test", label_source="staged") for i in range(5)]  # nor a suggestion
    write(tmp_path, s)
    assert reasons(cd, tmp_path)["belt"] == [
        "the test day has 0 confirmed no_belt_visible (hidden belt), needs at least 1"
    ]
    code, out = run(cd, tmp_path, capsys)
    assert code == 1 and "WARNING" not in out


@pytest.mark.parametrize("n,warns", [(1, True), (199, True), (200, False)])
def test_few_hidden_belts_warn_but_are_ready(cd, tmp_path, capsys, n, warns):
    write(tmp_path, with_hidden_belts(n))
    code, out = run(cd, tmp_path, capsys)
    assert code == 0 and "Overall: READY" in out
    assert (f"WARNING: the test day has {n} confirmed no_belt_visible" in out) is warns


def test_phone_needs_50_phones(cd, tmp_path):
    s = ready_set()
    s["phone"].remove(next(r for r in s["phone"] if r["label"] == "phone" and r["split"] == "test"))
    s["phone"].append(rec("phone", 999, "no_phone", "test"))  # still 200 wrist crops, only 49 phones
    write(tmp_path, s)
    assert reasons(cd, tmp_path)["phone"] == ["the test day has 49 confirmed phone, needs at least 50"]


@pytest.mark.parametrize("label_source", ["staged", "ai_assisted", None])
def test_only_human_labels_count_as_confirmed(cd, tmp_path, label_source):
    s = ready_set()
    s["belt"] = [r if r["split"] != "test" else {**r, "label_source": label_source} for r in s["belt"]]
    write(tmp_path, s)
    assert "the test day has 0 confirmed UNBUCKLED, needs at least 200" in reasons(cd, tmp_path)["belt"]


def test_unsure_does_not_count(cd, tmp_path):
    s = ready_set()
    s["phone"] = [r for r in s["phone"] if not (r["split"] == "test" and r["label"] == "no_phone")]
    s["phone"] += [rec("phone", i, "unsure", "test") for i in range(150)]
    write(tmp_path, s)
    assert any("has 50 confirmed wrist crops" in x for x in reasons(cd, tmp_path)["phone"])


def test_internet_pictures_never_count(cd, tmp_path, capsys):
    s = ready_set()
    s["restraint"] = [r for r in s["restraint"] if r["split"] != "test"]
    s["restraint"] += [rec("restraint", i, "OPEN", "test", source="wikimedia_commons") for i in range(500)]
    write(tmp_path, s)
    code, out = run(cd, tmp_path, capsys)
    assert code == 1 and "Internet images: 500" in out
    assert (
        "the test day has 0 confirmed OPEN or PARTIAL, needs at least 200"
        in reasons(cd, tmp_path)["restraint"]
    )
    assert "no test day with images a person confirmed" in reasons(cd, tmp_path)["restraint"]


@pytest.mark.parametrize("value", ["child_subject", "", None])
def test_excluded_pictures_never_count(cd, tmp_path, value):
    s = ready_set()
    r = next(r for r in s["belt"] if r["split"] == "test")
    r["excluded"] = value  # the key alone excludes it, whatever its value
    write(tmp_path, s)
    assert reasons(cd, tmp_path)["belt"] == ["the test day has 199 confirmed UNBUCKLED, needs at least 200"]


def test_missing_images_are_listed_and_not_ready(cd, tmp_path, capsys):
    s = ready_set()
    write(tmp_path, s)
    gone = s["belt"][5]["path"]
    (tmp_path / gone).unlink()
    code, out = run(cd, tmp_path, capsys)
    assert code == 1 and gone in out and "Missing on disk: 1 of our images" in out
    assert reasons(cd, tmp_path)["belt"] == ["1 of our images are listed but missing on disk"]


def test_missing_excluded_or_internet_images_do_not_block(cd, tmp_path, capsys):
    s = ready_set()
    s["phone"].append(rec("phone", 900, "no_phone", "test", excluded="child_subject"))
    s["phone"].append(
        rec("phone", 901, "phone", "test", source="open_images", label_source="open_images_bbox")
    )
    write(tmp_path, s)
    for r in s["phone"][-2:]:
        (tmp_path / r["path"]).unlink()
    code, out = run(cd, tmp_path, capsys)
    assert code == 0 and "(1 internet images are not on this computer; not counted)" in out


@pytest.mark.parametrize("task", ["restraint", "belt", "phone"])
def test_a_day_in_two_splits_is_not_ready_for_every_task(cd, tmp_path, task):
    s = ready_set()
    s[task].append(rec(task, 500, "unsure", "test", day=DAYS["train"]))  # the train day also in test
    write(tmp_path, s)
    msg = "day own:mock:2027-01-05 is in 2 splits (test, train); one day must be in one split"
    assert all(msg in v for v in reasons(cd, tmp_path).values())


def test_an_excluded_record_still_reveals_a_day_in_two_splits(cd, tmp_path):
    s = ready_set()
    s["belt"].append(rec("belt", 500, "BUCKLED", "val", day=DAYS["test"], excluded="blurry"))
    write(tmp_path, s)
    assert any("own:mock:2027-01-07 is in 2 splits" in x for x in reasons(cd, tmp_path)["restraint"])


def test_missing_belt_manifest_is_not_ready_not_a_crash(cd, tmp_path, capsys):
    s = ready_set()
    del s["belt"]
    write(tmp_path, s)
    code, out = run(cd, tmp_path, capsys)
    assert code == 1 and "belt_manifest.jsonl does not exist" in out
    r = reasons(cd, tmp_path)
    assert r["belt"] == ["belt_manifest.jsonl does not exist"] and not r["restraint"] and not r["phone"]


def test_broken_manifest_is_not_ready_not_a_crash(cd, tmp_path, capsys):
    write(tmp_path, ready_set())
    with (tmp_path / "phone_manifest.jsonl").open("a") as f:
        f.write("{not json\n")
    code, out = run(cd, tmp_path, capsys)
    assert code == 1 and "phone_manifest.jsonl line 203 is not valid JSON" in out


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_every_split_needs_a_confirmed_day(cd, tmp_path, split):
    s = ready_set()
    s["restraint"] = [r if r["split"] != split else {**r, "label_source": "staged"} for r in s["restraint"]]
    write(tmp_path, s)
    assert f"no {split} day with images a person confirmed" in reasons(cd, tmp_path)["restraint"]


def test_an_image_without_a_split_is_not_ready(cd, tmp_path):
    s = ready_set()
    s["belt"].append(rec("belt", 600, "BUCKLED", "test", day="2027-02-01") | {"split": None})
    write(tmp_path, s)
    assert "1 of our images have no train, val or test split" in reasons(cd, tmp_path)["belt"]


def test_the_check_never_changes_the_manifests(cd, tmp_path, capsys):
    write(tmp_path, ready_set())
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.glob("*_manifest.jsonl")}
    run(cd, tmp_path, capsys)
    after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.glob("*_manifest.jsonl")}
    assert before == after and sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == sorted(before)


def test_not_ready_when_a_picture_is_listed_twice(cd, tmp_path):
    s = ready_set()
    s["belt"][0]["sha256"], s["belt"][5]["sha256"] = "a" * 64, "A" * 64
    write(tmp_path, s)
    r = reasons(cd, tmp_path)
    assert r["restraint"] == r["phone"] == []
    assert len(r["belt"]) == 1 and "1 pictures are listed twice" in r["belt"][0] and s["belt"][5]["id"] in r["belt"][0]
    s["belt"][5]["excluded"] = "human_excluded"  # settled by a person
    s["belt"].append(rec("belt", 999, "UNBUCKLED", "test"))
    write(tmp_path, s)
    assert reasons(cd, tmp_path)["belt"] == []


@pytest.mark.parametrize("where", ["restraint", "belt"])
def test_a_phone_picture_of_an_excluded_seat_does_not_count(cd, tmp_path, capsys, where):
    """zip_images.py leaves it out, so Cam never gets it: counting it here would say READY too early."""
    s = ready_set()
    seat = rec(where, 900, "unsure", "test", excluded="human_excluded")
    s[where].append(seat)
    next(r for r in s["phone"] if r["split"] == "test" and r["label"] == "phone")["seat_crop_id"] = seat["id"]
    write(tmp_path, s)
    before = (tmp_path / "phone_manifest.jsonl").read_bytes()
    assert reasons(cd, tmp_path)["phone"] == [
        "the test day has 199 confirmed wrist crops (phone or no_phone), needs at least 200",
        "the test day has 49 confirmed phone, needs at least 50",
    ]
    code, out = run(cd, tmp_path, capsys)
    assert code == 1 and "(1 excluded, not counted)" in out.split("== phone ==")[1]
    assert "WARNING: 1 phone pictures are not counted, because their seat picture is excluded" in out
    assert (tmp_path / "phone_manifest.jsonl").read_bytes() == before


def test_a_phone_picture_of_a_seat_that_is_not_excluded_counts(cd, tmp_path, capsys):
    s = ready_set()
    for r in s["phone"]:
        r["seat_crop_id"] = s["restraint"][0]["id"]
    write(tmp_path, s)
    code, out = run(cd, tmp_path, capsys)
    assert code == 0 and "WARNING" not in out
