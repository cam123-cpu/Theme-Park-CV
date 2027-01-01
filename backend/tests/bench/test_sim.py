"""The simulator: its pictures must really show what their labels say, or a model would learn lies."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [p for p in (str(REPO), str(REPO / "scripts")) if p not in sys.path]

import film_day  # noqa: E402
from sim import film, label, story  # noqa: E402
from sim.render import Camera, Light, Look, box, draw, unit, v  # noqa: E402
from sim.scene import Filming, Rig, State  # noqa: E402


@pytest.fixture(scope="module")
def place():
    return Filming(Rig(3, 1, 480, 270), 1)


def view(place, a: State, b: State | None = None):
    _, ids, names = place.picture([a, b or State()], 1.0)
    left = place.rig.seats()["seat1"]
    return film.seen(ids, names, (left[0][0], left[1][0])), ids, names


def test_a_near_thing_hides_a_far_one():
    cam = Camera(v(0, 0, 3), v(0, 0, 0), 60, 64, 64)
    look, empty = Look(v(1, 1, 1)), (np.zeros((64, 64, 3), np.float32), np.full((64, 64), np.inf, np.float32), np.zeros((64, 64), np.int32))
    near, far = box(v(0, 0, 1), v(0.1, 0.1, 0.1), look), box(v(0, 0, 0), v(1, 1, 0.1), look)
    for shapes, front in (([near, far], 1), ([far, near], 2)):  # whatever comes first in the list
        assert draw(shapes, cam, Light(unit(v(0, 1, 1))), empty)[2][32, 32] == front


def test_the_bar_is_where_its_name_says(place):
    height = {}
    for bar in ("up", "halfway", "down"):
        _, ids, names = view(place, State(bar))
        mine = [i + 1 for i, n in enumerate(names) if n == "bar"][:1]
        height[bar] = float(np.nonzero(np.isin(ids, mine))[0].mean())
    assert height["up"] < height["halfway"] - 30 < height["down"] - 60  # a small number is high in the picture


def test_belt_and_phone_are_in_view_only_when_they_should_be(place):
    assert view(place, State(belt="on"))[0]["buckle"] > 15
    assert view(place, State(belt="covered"))[0].get("buckle", 0) < 15
    covered = view(place, State(belt="covered", lap_covered=True))[0]
    assert covered.get("buckle", 0) + covered.get("belt", 0) < 15
    assert view(place, State(hands="phone_up"))[0]["phone"] > 30
    assert "phone" not in view(place, State(hands="wallet"))[0]


def test_same_seed_same_picture_and_other_people_on_another_day():
    a, b, c = (Filming(Rig(3, d, 240, 136), s).picture([State(), State()], 2.0)[0] for d, s in ((1, 5), (1, 5), (2, 6)))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.parametrize("shot", film_day.SHOTS)
def test_every_shot_means_the_same_as_for_the_real_import(shot):
    """The importer suggests labels from the file name. The simulator's truth must agree wherever it suggests one."""
    said = film_day.suggestion(film_day.CLIP.fullmatch(f"day1_setup01_{shot}"))
    said = dict(zip(said[::2], said[1::2], strict=True))
    for seat in (0, 1):
        for t in (0.0, 5.0, 11.0):
            true = label.truth(shot, seat, t)
            assert said.get("--state", true["restraint"]) == true["restraint"]
            assert said.get("--belt-state", true["belt"]) == true["belt"]
    if shot in ("phone", "no-phone"):
        assert label.truth(shot, 0, 3.0)["phone"] == shot.replace("-", "_")


def test_labels_are_only_confirmed_in_a_practice_copy(tmp_path):
    (tmp_path / "training" / "data").mkdir(parents=True)
    row = {"source": "own_footage", "clip_id": "x", "label": None}
    f = tmp_path / "training" / "data" / "belt_manifest.jsonl"
    f.write_text(json.dumps(row))
    with pytest.raises(SystemExit, match="not a practice copy"):
        label.confirm(tmp_path)
    assert json.loads(f.read_text()) == row
    assert not (REPO / label.MARK).exists()  # the project itself is none


def test_the_story_moves_a_bar_slowly_and_ends_well():
    first = story.STORY[0][0]
    assert story.moment(first - 0.1)[1][0].bar == "up"
    _, now, changing = story.moment(first + 0.6)
    assert changing and 4 < now[0].bar < 72
    i, now, changing = story.moment(10_000)
    assert i == len(story.STORY) - 1 and not changing and now[0] == State("down", "on")


def test_the_checker_calls_a_missed_danger_dangerous():
    """One made-up screen that always says "all fine": right at the end of the story, dangerous at its start."""
    from sim import check

    fine = {"person": check.R.PERSON, "bar": check.R.BAR["CLOSED"], "belt": check.R.BELT["BUCKLED"], "phone": check.R.NO_PHONE}
    length = sum(p[0] for p in story.STORY)
    table = check.score((t / 10, {"seat1": fine, "seat2": fine}) for t in range(length * 10))
    last, dark = len(story.STORY) - 1, next(i for i, p in enumerate(story.STORY) if p[1] == "dark")
    assert set(table[last, 1, "bar"]) == {"right", f"said {fine['bar']}"}
    for part, seat, reading in ((0, 1, "bar"), (0, 2, "belt"), (4, 2, "bar"), (5, 1, "phone"), (dark, 1, "bar")):
        assert table[part, seat, reading]["DANGEROUS"] and not table[part, seat, reading]["right"]
