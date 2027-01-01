"""scripts/check_clips.py: filmed clips go through the real pipeline, and the report says honestly where the screen was
right. The stand-in models read coloured blocks that the test paints into the seats, so every answer is known."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
import check_clips as C  # noqa: E402
import rehearse as R  # noqa: E402

from app.domain.models import BeltState, RestraintState  # noqa: E402
from app.vision.belt import BELT_MODEL_FILE, create_belt_classifier  # noqa: E402
from app.vision.detectors import Detection  # noqa: E402
from app.vision.pose import BBoxHeuristicPose  # noqa: E402
from app.vision.restraint import RESTRAINT_MODEL_FILE, create_restraint_classifier  # noqa: E402

LEFT, RIGHT = "C1-R1-S1", "C1-R1-S2"
SEATS = {LEFT: (40, 40, 300, 340), RIGHT: (340, 40, 600, 340)}
# What is painted into the upper half (bar) and the lower half (belt) of a seat. Blue, green, red as OpenCV has them.
PAINT = {
    "up": (0, 0, 250), "halfway": (0, 250, 0), "down": (250, 0, 0), "locked": (250, 250, 0), "hidden": (0, 0, 0),
    "off": (0, 0, 250), "on": (250, 0, 0), "covered": (0, 0, 0),
}  # fmt: skip
BAR_STATES = {"up": "OPEN", "halfway": "PARTIAL", "down": "CLOSED", "locked": "LOCKED", "hidden": "UNKNOWN"}
BELT_STATES = {"off": "UNBUCKLED", "on": "BUCKLED", "covered": "NOT_VISIBLE"}
FPS = 10


def read_paint(crop: np.ndarray, names) -> str:
    """Which of these colours the middle of a picture has."""
    h, w = crop.shape[:2]
    colour = crop[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3].reshape(-1, 3).mean(axis=0)
    return min(names, key=lambda n: float(np.abs(colour - PAINT[n]).sum()))


class PaintReader:
    """A stand-in for a trained model: it reads the paint in its half of the seat."""

    trained = True

    def __init__(self, kind, states, enum, upper):
        self.kind, self.states, self.enum, self.upper = kind, states, enum, upper
        self.name, self.state = f"paint-{kind}", None

    def classify(self, crop):
        half = crop.shape[0] // 2
        self.state = self.states[read_paint(crop[:half] if self.upper else crop[half:], self.states)]
        return self.enum(self.state), 0.0

    def detail(self):
        return {f"{self.kind}_probs": {self.state: 0.9}, f"{self.kind}_gate": "not passed"}


class SeatDetector:
    """Sees a person in both seats, and a phone wherever there is a white square."""

    name, version, available, error = "stand-in", "test", True, None

    def detect(self, frame):
        found = []
        for x0, y0, x1, y1 in SEATS.values():
            found.append(Detection("person", 0, 0.9, (x0 + 10.0, y0 + 5.0, x1 - 10.0, y1 - 5.0)))
            x, y = (x0 + x1) // 2, y0 + 20
            if frame[y - 5 : y + 5, x - 5 : x + 5].mean() > 200:
                found.append(Detection("cell phone", 67, 0.8, (x - 10.0, y - 10.0, x + 10.0, y + 10.0)))
        return found


def stand_ins(**other):
    return {"detector": SeatDetector(), "pose": BBoxHeuristicPose("not needed here"),
            "restraint": PaintReader("restraint", BAR_STATES, RestraintState, upper=True),
            "belt": PaintReader("belt", BELT_STATES, BeltState, upper=False), **other}  # fmt: skip


def film(name, left, right, seconds=3.0, change=lambda i, seat: None, fps=FPS):
    """A clip in which each seat shows (bar, belt, phone?). ``change(picture, seat)`` may give other values."""
    C.record.FOLDER.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(
        str(C.record.FOLDER / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360)
    )
    background = np.random.default_rng(1).integers(60, 190, (360, 640, 3), np.uint8)
    for i in range(round(seconds * fps)):
        frame = background.copy()
        for seat, wanted in zip(SEATS, (left, right), strict=True):
            bar, belt, phone = change(i, seat) or wanted
            x0, y0, x1, y1 = SEATS[seat]
            # the paint leaves an edge of background: a seat of one flat colour would count as blocked from view
            frame[y0 + 50 : (y0 + y1) // 2, x0 + 60 : x1 - 60] = PAINT[bar]
            frame[(y0 + y1) // 2 : y1 - 30, x0 + 60 : x1 - 60] = PAINT[belt]
            if phone:
                x = (x0 + x1) // 2
                frame[y0 + 5 : y0 + 35, x - 15 : x + 15] = 255
        out.write(frame)
    out.release()


def seat_map(day, setup, width=640, height=360, **more):
    corners = {s: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] for s, (x0, y0, x1, y1) in SEATS.items()}
    note = {"width": width, "height": height, "seats": corners, "filmed_on": "2026-12-26", **more}
    path = C.film_day.seats_path(day, setup)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(note), encoding="utf-8")


class EveryClipIn(Path(".").__class__):
    """A picture list that puts every clip of the footage folder into one split, as film_day.py's import does."""

    split = "test"

    def is_file(self):
        return True

    def read_text(self, **_):
        return listed(*((clip, self.split) for clip in C.record.FOLDER.glob("*.mp4")))


def listed(*clips, **more):
    """Lines of a picture list as import_footage.py writes them: (clip, split), ..."""
    return "".join(
        json.dumps({"clip_id": hashlib.sha256(path.read_bytes()).hexdigest()[:10], "split": split, **more}) + "\n"
        for path, split in clips
    )


@pytest.fixture
def day(tmp_path, monkeypatch):
    """Empty folders for clips and results, a seat map for setup 1 of every day, picture lists that know every clip as a
    clip of the final test, and the stand-in models."""
    monkeypatch.setattr(C, "LISTS", (EveryClipIn("list"),))
    monkeypatch.setattr(C.record, "FOLDER", tmp_path / "footage")
    monkeypatch.setattr(C.bench, "BENCH_DIR", tmp_path / "bench")
    monkeypatch.setattr(C, "load_models", stand_ins)
    monkeypatch.setattr(C.bench, "model_report", lambda: ["  (stand-ins)"])
    monkeypatch.setattr(C.bench, "model_fingerprints", lambda: {"restraint_classifier.onnx": "aaaa"})
    monkeypatch.setattr(C, "GOALS", tmp_path / "goals.md")
    agree()
    for number in (1, 2, 3):
        seat_map(number, 1)
    return tmp_path


def agree(setups="10", **goals):
    """Write the goals page: every line is "not agreed yet", except the ones given here (Bar_up="16 of 20")."""
    goals = {name.replace("_", " "): goal for name, goal in goals.items()}
    assert set(goals) <= set(C.IN_ORDER)
    C.GOALS.write_text("".join(f"- {name}: {goals.get(name, 'not agreed yet')} (a note)\n" for name in C.IN_ORDER)
                       + f"- Setups: {setups} (a note)\n", encoding="utf-8")  # fmt: skip


def saved(folder):
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((folder / "bench").glob("clip_check_*.json"))
    ]


def line(result, truth):
    return next(t for t in result["summary"] if t["truth"] == truth)


# ---------------------------------------------------------------- what a clip's name says


def test_every_clip_of_a_filming_day_says_what_is_true():
    """The words are the screen's own, nothing is right and dangerous at once, and every clip has the person line."""
    words = {
        *R.BAR.values(),
        *R.BELT.values(),
        R.PERSON,
        R.NOBODY,
        R.IN_HAND,
        R.PHONE_SEEN,
        R.PHONE_JUST,
        R.MAYBE_PHONE,
        R.NO_PHONE,
        R.NOT_SURE,
    }
    for shot in C.film_day.SHOTS:
        clip = C.film_day.CLIP.fullmatch(f"day2_setup01_{shot}")
        for seat in C.truths(clip):
            assert seat[0] is C.SOMEBODY and len(seat) >= 2, shot
            assert len({t.reading for t in seat}) == len(seat), shot
            for t in seat:
                assert t.right and t.right | t.dangerous <= words and not t.right & t.dangerous, (
                    shot,
                    t.words,
                )
                assert t.words in C.IN_ORDER


@pytest.mark.parametrize(
    ("shot", "left", "right"),
    [
        ("bar-up_belt-off", ["Bar up", "Belt off"], ["Bar up", "Belt off"]),
        ("bar-halfway_belt-on", ["Bar halfway", "Belt on"], ["Bar halfway", "Belt on"]),
        ("bar-down_belt-covered", ["Bar down", "Belt hidden"], ["Bar down", "Belt hidden"]),
        ("lap-covered", ["Bar hidden", "Belt hidden"], ["Bar hidden", "Belt hidden"]),
        ("phone", ["Phone in hand"], ["Phone in hand"]),
        ("no-phone", ["No phone"], ["No phone"]),
        ("mixed", ["Bar up", "Belt on", "Phone in hand"], ["Bar down", "Belt off", "No phone"]),
    ],
)
def test_the_names_mean_what_film_day_asks_for(shot, left, right):
    clip = C.film_day.CLIP.fullmatch(f"day1_setup04_{shot}")
    assert [[t.words for t in seat[1:]] for seat in C.truths(clip)] == [left, right]


@pytest.mark.parametrize(("empty", "rider"), [(1, 1), (2, 0)])
def test_an_empty_chair_has_a_bar_and_a_belt_but_no_rider_and_no_phone(empty, rider):
    """Setups 06 and 07 of docs/FILMING.md: one rider, and the bar and belt of the empty chair are moved all the same."""
    for shot in C.film_day.SHOTS:
        clip = C.film_day.CLIP.fullmatch(f"day2_setup06_{shot}")
        both, one = C.truths(clip), C.truths(clip, empty)
        assert one[rider] == both[rider], shot
        chair = one[empty - 1]
        assert chair[0] is C.EMPTY_CHAIR and chair[0].right == {R.NOBODY} and not chair[0].dangerous, shot
        assert chair[1:] == [t for t in both[empty - 1] if t.reading in ("bar", "belt")], shot


def test_a_bar_or_belt_that_is_not_closed_must_never_read_as_closed():
    for truth in (C.BAR_IS["up"], C.BAR_IS["halfway"], C.BAR_IS["hidden"]):
        assert truth.dangerous == {"Bar looks down", "Bar looks down and locked"}
    assert C.BAR_IS["down"].dangerous == {"Bar looks down and locked"}  # these chairs have no lock
    assert C.BELT_IS["off"].dangerous == C.BELT_IS["covered"].dangerous == {"Belt looks buckled"}
    assert C.PHONE.dangerous == {"No phone detected"} and C.SOMEBODY.dangerous == {"No person detected"}


# ---------------------------------------------------------------- a whole day through the real pipeline


def test_a_day_of_clips_is_judged_with_the_screens_words(day, capsys):
    film("day2_setup01_bar-up_belt-off", ("up", "off", False), ("up", "off", False))
    film("day2_setup01_bar-down_belt-on", ("down", "on", False), ("down", "on", False))
    film("day2_setup01_lap-covered", ("hidden", "covered", False), ("hidden", "covered", False))
    film("day2_setup01_phone", ("down", "on", True), ("down", "on", True))
    film("day2_setup01_no-phone", ("down", "on", False), ("down", "on", False))
    film("day2_setup01_mixed", ("up", "on", True), ("down", "off", False))
    assert C.main(["--day", "2"]) == 0
    out = capsys.readouterr().out
    (result,) = saved(day)
    assert {t["truth"]: (t["right_checks"], t["checks"]) for t in result["summary"]} == {
        "Somebody sits there": (12, 12), "Bar up": (3, 3), "Bar down": (3, 3), "Bar hidden": (2, 2),
        "Belt off": (3, 3), "Belt on": (3, 3), "Belt hidden": (2, 2), "Phone in hand": (3, 3), "No phone": (3, 3),
    }  # fmt: skip
    assert "Right in 34 of 34 checks, dangerous in none, on 6 clips from 1 setup of day 2." in out
    assert "DANGEROUS" not in out and "other way round" not in out
    assert result["clips_checked"] == result["clips_found"] == 6 and result["swapped"] == []
    # 3 seconds at 10 a second, without the first second, in every check
    assert {c["looks"] for c in result["checks"]} == {20}


def test_the_table_says_why_the_screen_could_not_see(day, capsys):
    """A plain wall made every line "Can't see", and nothing said that the wall was the reason and not the models."""
    film("day2_setup01_bar-up_belt-off", ("up", "off", False), ("up", "off", False))
    film("day2_setup01_bar-down_belt-on", ("down", "on", False), ("down", "on", False))
    plain = cv2.VideoWriter(str(C.record.FOLDER / "day2_setup01_bar-down_belt-off.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                            (640, 360))  # fmt: skip
    for _ in range(30):
        plain.write(np.full((360, 640, 3), 120, np.uint8))
    plain.release()
    assert C.main(["--day", "2"]) == 0
    (why,) = [x for x in capsys.readouterr().out.splitlines() if "refused to judge" in x]
    assert "in 1 of 3 clips: camera looks covered, or the wall behind is too plain." in why
    assert why.endswith("not the models. First: day2_setup01_bar-down_belt-off")
    by_clip = {c["clip"]: c["cannot_see"] for c in saved(day)[0]["checks"]}
    assert list(by_clip["day2_setup01_bar-down_belt-off"].values()) == [20] and by_clip["day2_setup01_bar-up_belt-off"] == {}


def test_somebody_who_walks_past_gets_no_line_about_the_camera():
    row = {"clip": "day2_setup01_phone", "looks": 20, "cannot_see": {"seat blocked from view": 2}}
    assert C.cannot_see([row]) == []
    assert len(C.cannot_see([row, {**row, "cannot_see": {"seat blocked from view": 3}}])) == 1
    # two reasons that spoil the check only together: the bigger one is named
    (line,) = C.cannot_see([{**row, "cannot_see": {"camera looks covered": 1, "seat blocked from view": 2}}])
    assert "in 1 of 1 clips: seat blocked from view." in line


def test_a_dangerous_mistake_is_found_with_its_time_and_length(day, capsys):
    """The right seat reads "down" from 1.5 to 2.4 s while the bar is halfway: the clip is wrong, and it says when."""

    def slip(i, seat):
        return ("down", "off", False) if seat == RIGHT and 15 <= i < 24 else None

    film(
        "day2_setup01_bar-halfway_belt-off", ("halfway", "off", False), ("halfway", "off", False), change=slip
    )
    assert C.main(["--day", "2"]) == 0
    out = capsys.readouterr().out
    (result,) = saved(day)
    bar = line(result, "Bar halfway")
    assert (bar["right_checks"], bar["checks"], bar["dangerous_checks"]) == (1, 2, 1)
    assert bar["most_common_mistake"] == "Bar looks down"
    assert (
        '  day2_setup01_bar-halfway_belt-off  C1-R1-S2  Bar halfway: said "Bar looks down" in 9 of 20 pictures, '
        "first at 1.5 s, up to 0.9 s in a row" in out
    )
    assert (
        "Bar halfway          1 of 2          77%       1 of 2        Bar looks down" in out
    )  # 31 of 40, rounded down


def test_one_dangerous_picture_does_not_make_the_check_wrong_but_the_last_line_counts_it(day, capsys):
    """People are told the last line. Without the second number "right in 6 of 6" hides a belt that read as buckled.
    A picture that is only wrong, like a belt that cannot be seen, is not a dangerous one."""
    slip = {(LEFT, 20): ("up", "on", False), (RIGHT, 20): ("up", "covered", False)}
    film("day2_setup01_bar-up_belt-off", ("up", "off", False), ("up", "off", False),
         change=lambda i, seat: slip.get((seat, i)))  # fmt: skip
    assert C.main(["--day", "2"]) == 0
    out = capsys.readouterr().out
    belt = line(saved(day)[0], "Belt off")
    assert (belt["right_checks"], belt["checks"], belt["dangerous_checks"]) == (2, 2, 1)
    assert (belt["right_looks"], belt["looks"]) == (38, 40)
    assert 'said "Belt looks buckled" in 1 of 20 pictures, first at 2 s, up to 0.1 s in a row' in out
    assert "Right in 6 of 6 checks, dangerous in 1, on 1 clip from 1 setup of day 2." in out


def test_the_first_second_does_not_count(day):
    film("day2_setup01_bar-up_belt-off", ("up", "off", False), ("up", "off", False),
         change=lambda i, seat: ("down", "on", False) if i < 10 else None)  # fmt: skip
    assert C.main(["--day", "2"]) == 0
    assert all(
        t["dangerous_checks"] == 0 and t["right_checks"] == t["checks"] for t in saved(day)[0]["summary"]
    )


def test_a_faster_camera_does_not_count_more_pictures(day):
    """The live demo looks at 10 pictures a second, whatever the camera gives. Here 30 a second come in."""
    film("day2_setup01_no-phone", ("down", "on", False), ("down", "on", False), fps=30)
    assert C.main(["--day", "2"]) == 0
    assert {c["looks"] for c in saved(day)[0]["checks"]} == {20}


def test_the_same_clips_give_the_same_numbers_again(day):
    film("day2_setup01_mixed", ("up", "on", True), ("down", "off", False))
    results = []
    for _ in range(2):
        clip = C.film_day.CLIP.fullmatch("day2_setup01_mixed")
        note = C.film_day.read_note(C.film_day.seats_path(2, 1))
        results.append(C.check_clip(C.record.FOLDER / "day2_setup01_mixed.mp4", clip, note, stand_ins()))
    assert results[0] == results[1]


def test_no_time_limit_may_change_what_the_pipeline_looks_at(day, monkeypatch):
    """The live demo skips hand checks when the computer is slow. Here that would make the numbers depend on it."""
    from app.vision import pipeline

    used = []
    real = pipeline.VideoSource

    def remember(*args, **kw):
        used.append(kw["settings"])
        return real(*args, **kw)

    monkeypatch.setattr(pipeline, "VideoSource", remember)
    film("day2_setup01_no-phone", ("down", "on", False), ("down", "on", False), seconds=2)
    assert C.main(["--day", "2"]) == 0
    (settings,) = used
    assert not settings.load_shedding and min(settings.pose_budget_ms, settings.hand_crop_budget_ms) > 1e6


class NobodyLeft(SeatDetector):
    """Sees a person in the right seat only, as in a setup whose left chair stays empty."""

    def detect(self, frame):
        middle = (SEATS[LEFT][2] + SEATS[RIGHT][0]) / 2
        return [d for d in super().detect(frame) if d.bbox[0] > middle]


@pytest.mark.parametrize(("detector", "right"), [(NobodyLeft, 4), (SeatDetector, 3)])
def test_a_setup_with_an_empty_chair(day, monkeypatch, capsys, detector, right):
    """"No person detected" is right there, and seeing somebody is a mistake. Neither is a dangerous one."""
    seat_map(2, 6, **{C.film_day.EMPTY: 1})
    monkeypatch.setattr(C, "load_models", lambda: stand_ins(detector=detector()))
    film("day2_setup06_phone", ("down", "on", False), ("down", "on", True))
    film("day2_setup06_no-phone", ("down", "on", False), ("down", "on", False))
    assert C.main(["--day", "2", "--setup", "6"]) == 0
    out = capsys.readouterr().out
    (result,) = saved(day)
    chair, rider = line(result, "Chair is empty"), line(result, "Somebody sits there")
    assert (chair["right_checks"], chair["checks"], rider["right_checks"], rider["checks"]) == (right * 2 - 6, 2, 2, 2)
    assert chair["most_common_mistake"] == (None if right == 4 else "Person in seat")
    assert line(result, "Phone in hand")["checks"] == line(result, "No phone")["checks"] == 1  # the rider's only
    assert "DANGEROUS" not in out


@pytest.mark.parametrize("said", [None, 0, 3, "1", [1], {}])
def test_a_note_without_a_real_empty_seat_means_two_riders(said):
    assert C.empty_chair({C.film_day.EMPTY: said}) is None
    assert C.empty_chair([]) is None and C.empty_chair({}) is None and C.empty_chair({C.film_day.EMPTY: 2}) == 2


def test_people_in_the_wrong_chairs_are_pointed_out(day, capsys):
    film("day2_setup01_mixed", ("down", "off", False), ("up", "on", True))
    assert C.main(["--day", "2"]) == 0
    out = capsys.readouterr().out
    assert "day2_setup01_mixed: the two seats read exactly the other way round." in out
    assert "the bar must be UP in seat 1 (C1-R1-S1)" in out
    assert saved(day)[0]["swapped"] == ["day2_setup01_mixed"]


@pytest.mark.parametrize("left", [("down", "on", False), ("up", "off", True), ("hidden", "off", False)])
def test_a_model_that_is_just_wrong_is_not_blamed_on_the_chairs(day, capsys, left):
    film("day2_setup01_mixed", left, ("up", "on", True))
    assert C.main(["--day", "2"]) == 0
    assert "other way round" not in capsys.readouterr().out and saved(day)[0]["swapped"] == []


# ---------------------------------------------------------------- what cannot be checked is said, never counted


def test_without_cams_models_the_bar_and_belt_lines_are_not_counted(day, monkeypatch, capsys):
    empty = day / "models"
    empty.mkdir()
    none = {"restraint": create_restraint_classifier(empty), "belt": create_belt_classifier(empty)}
    monkeypatch.setattr(C, "load_models", lambda: stand_ins(**none))
    film("day2_setup01_mixed", ("up", "on", True), ("down", "off", False))
    assert C.main(["--day", "2"]) == 0
    out = capsys.readouterr().out
    assert "Bar up               No model yet\n" in out and "Belt off             No model yet\n" in out
    assert "Right in 4 of 4 checks" in out  # two people, a phone and no phone
    assert "  Bar up, Bar down, Belt off, Belt on: 4 checks (No model yet)\n" in out
    assert saved(day)[0]["not_checked"][0] == "Bar up, Bar down, Belt off, Belt on: 4 checks (No model yet)"


ALL_SHOTS = {
    **{f"bar-{bar}_belt-{belt}": (bar, belt, False) for belt in ("off", "on") for bar in ("up", "halfway", "down")},
    "phone": ("down", "on", True), "no-phone": ("down", "on", False), "mixed": None,
    "bar-down_belt-covered": ("down", "covered", False), "lap-covered": ("hidden", "covered", False),
}  # fmt: skip


def film_setup(name, leave_out=()):
    for shot, both in ALL_SHOTS.items():
        if shot not in leave_out:
            left, right = (both, both) if both else (("up", "on", True), ("down", "off", False))
            film(f"{name}_{shot}", left, right, seconds=2)


def test_the_number_of_day_3_is_only_called_honest_when_nothing_is_missing(day, monkeypatch, capsys):
    """Without the bar and belt models, or with 9 of the 11 clips, "right in all checks" says less than it seems to."""
    assert list(ALL_SHOTS) == list(C.film_day.SHOTS)
    film_setup("day3_setup01")
    assert C.main(["--day", "3"]) == 0
    whole = capsys.readouterr().out
    assert "this is the honest number" in whole and "NOT CHECKED" not in whole
    assert "on 11 clips from 1 setup of day 3." in whole and saved(day)[0]["not_checked"] == []

    seat_map(3, 2)
    seat_map(3, 3)
    film_setup("day3_setup02", leave_out=("phone", "lap-covered"))
    film("day3_setup03_mixed", ("up", "on", True), ("down", "off", False), seconds=2)
    film("day3_setup12_mixed", ("up", "on", True), ("down", "off", False), seconds=2)  # nobody copied its seats
    folder = day / "models"  # files that are there but do not load
    folder.mkdir()
    for name in (RESTRAINT_MODEL_FILE, BELT_MODEL_FILE):
        (folder / name).write_bytes(b"not a model")
    broken = {"restraint": create_restraint_classifier(folder), "belt": create_belt_classifier(folder)}
    monkeypatch.setattr(C, "load_models", lambda: stand_ins(**broken))
    assert C.main(["--day", "3"]) == 0
    gaps = capsys.readouterr().out
    assert "this is the honest number" not in gaps and "This number leaves out what is NOT CHECKED above" in gaps
    after = gaps[gaps.rindex("Right in ") :].splitlines()
    assert after[1:6] == [
        "NOT CHECKED, so not in this number:",
        "  Bar up, Bar halfway, Bar down, Bar hidden, Belt off, Belt on, Belt hidden: 72 checks (Model file did not load)",
        "  setup 2: 2 of 11 clips (phone, lap-covered)",
        "  setup 3: 10 of 11 clips",
        "  setup 12: 11 of 11 clips",
    ]
    capsys.readouterr()
    assert C.main(["--day", "3", "--setup", "2"]) == 0
    only = capsys.readouterr().out
    assert "  setup 2: 2 of 11 clips" in only and "setup 3" not in only and "setup 12" not in only


def test_day_3_is_not_called_honest_when_a_clip_was_imported_for_training(day, monkeypatch, capsys):
    """Its name says day 3, but somebody typed --split train while importing it by hand. The check still said "Day 3 was
    never used for training, so this is the honest number"."""
    film_setup("day3_setup01")
    clips = sorted(C.record.FOLDER.glob("*.mp4"))
    lists = [day / name for name in ("bar.jsonl", "belt.jsonl", "none.jsonl")]
    monkeypatch.setattr(C, "LISTS", tuple(lists))

    def check():
        assert C.main(["--day", "3"]) == 0
        out = capsys.readouterr().out
        (kept,) = saved(day)
        (day / "bench").joinpath(next((day / "bench").glob("clip_check_*.json")).name).unlink()
        assert kept["worth"] in out
        return kept["worth"]

    lists[0].write_text(listed(*((c, "test") for c in clips)))
    assert check() == C.ABOUT_THE_DAY[3] and "never used for training" in C.ABOUT_THE_DAY[3]

    lists[1].write_text(listed((clips[0], "train"), (clips[4], "val"), (clips[4], "test")))
    said = check()
    assert said.startswith("NOT THE HONEST NUMBER: the picture lists name 2 of these 11 clips under train or val "
                           f"({clips[0].stem}, {clips[4].stem}).")  # fmt: skip
    assert "Tell Ryan and Cam" in said and "honest number" not in said and C.DAY_3_WITH_GAPS not in said
    clips[1].rename(day / "taken away.mp4")
    said = check()  # "tell nobody else this number" must not be followed by how to tell it
    assert said.startswith("NOT THE HONEST NUMBER: the picture lists name 2 of these 10 clips") and C.DAY_3_WITH_GAPS not in said
    (day / "taken away.mp4").rename(clips[1])

    lists[1].write_text(listed((clips[0], "train"), excluded="wrong split"))  # taken out again: nobody learned from it
    assert check() == C.ABOUT_THE_DAY[3]

    lists[0].write_text('not a line\n[]\n{"split": "train", "path": "public.jpg"}\n' + listed(*((c, "test") for c in clips[1:])))
    lists[1].unlink()
    said = check()
    assert said.startswith("The picture lists on this computer do not name 1 of these 11 clips") and "git fetch origin" in said
    assert "honest number" not in said and "never used for training" not in said
    assert "Do not tell this number to other people yet" in said and C.DAY_3_WITH_GAPS not in said


def test_a_clip_of_day_3_is_found_in_the_list_that_the_real_import_writes():
    """The id of a clip and the names of the three lists are Ryan's. If they change, this check would find nothing."""
    importer = (REPO / "training" / "data" / "import_footage.py").read_text(encoding="utf-8")
    assert "clip = C.sha256_bytes(video.read_bytes())[:10]" in importer and "clip_id=clip" in importer
    assert C.LISTS[0].is_file() and [p.name.split("_")[0] for p in C.LISTS] == ["restraint", "belt", "phone"]


class StopsEarly:
    """A clip with a hole in the file: OpenCV reads up to the hole, but the clip still says how long it was."""

    pictures = 40
    real = cv2.VideoCapture  # asked, not extended: a class of our own on top of OpenCV's crashes Python

    def __init__(self, path):
        self.video, self.left = self.real(path), self.pictures

    def __getattr__(self, name):
        return getattr(self.video, name)

    def read(self):
        self.left -= 1
        return self.video.read() if self.left >= 0 else (False, None)


@pytest.mark.parametrize(("pictures", "counts"), [(40, False), (89, False), (91, True)])
def test_a_clip_that_stops_early_is_not_counted_as_checked(day, monkeypatch, capsys, pictures, counts):
    """The mistakes in the rest of the clip would be missing in the number that is told to other people."""
    film("day2_setup01_bar-up_belt-off", ("up", "off", False), ("up", "off", False), seconds=10)
    monkeypatch.setattr(StopsEarly, "pictures", pictures)
    monkeypatch.setattr("cv2.VideoCapture", StopsEarly)
    assert C.main(["--day", "2"]) == (0 if counts else 1)
    out = capsys.readouterr().out
    said = f"  Skipped: it stops after {round(pictures / FPS)} of 10 seconds, so the file is damaged. Copy it again from where it came from."
    assert (said in out) is not counts


def test_a_seat_map_drawn_by_hand_works_and_a_damaged_one_says_what_to_do(day, capsys):
    """Clips filmed with a phone get their seats from training/label_tool/seats.html, whose map has no filming date."""
    for setup in (1, 2):
        film(f"day2_setup0{setup}_no-phone", ("down", "on", False), ("down", "on", False), seconds=2)
    path = C.film_day.seats_path(2, 1)
    note = json.loads(path.read_text(encoding="utf-8"))
    del note["filmed_on"]
    path.write_text(json.dumps(note), encoding="utf-8")
    C.film_day.seats_path(2, 2).write_text('{"width": 640, ', encoding="utf-8")
    assert C.main(["--day", "2"]) == 0
    out = capsys.readouterr().out
    assert "Right in 4 of 4 checks, dangerous in none, on 1 clip from 1 setup" in out
    assert "  Skipped: day2_setup02_seats.json is damaged. Copy it again from where the clip came from." in out


def test_a_clip_of_a_moment_proves_nothing(day, capsys):
    """The first second does not count, and rehearse.py asks for 10 pictures too."""
    film("day2_setup01_phone", ("down", "on", True), ("down", "on", True), seconds=1.9)
    film("day2_setup01_no-phone", ("down", "on", False), ("down", "on", False), seconds=2)
    assert C.main(["--day", "2"]) == 0
    out = capsys.readouterr().out
    assert "  Skipped: it is too short. A clip needs at least 2 seconds." in out
    assert "Right in 4 of 4 checks, dangerous in none, on 1 clip" in out and saved(day)[0]["checks"][0]["looks"] == R.MIN_LOOKS == 10


def test_clips_that_cannot_be_used_are_named_and_the_rest_is_checked(day, capsys):
    film("day2_setup01_bar-up_belt-off", ("up", "off", False), ("up", "off", False), seconds=2)
    film("day2_setup01_bar-half", ("up", "off", False), ("up", "off", False), seconds=0.5)
    film("day2_setup01_phone.part", ("up", "off", False), ("up", "off", False), seconds=0.5)
    film("day2_setup07_phone", ("up", "off", False), ("up", "off", False), seconds=0.5)
    film("day2_setup02_phone", ("up", "off", False), ("up", "off", False), seconds=2)
    seat_map(2, 2, width=640, height=480)  # drawn on a picture of another shape
    seat_map(2, 3)
    (C.record.FOLDER / "day2_setup03_phone.mp4").write_bytes(b"not a video")
    film("day2_setup03_no-phone", ("up", "off", False), ("up", "off", False), seconds=0.5)
    assert C.main(["--day", "2"]) == 0
    out = capsys.readouterr().out
    assert "Skipped day2_setup01_bar-half.mp4: it was not filmed with film_day.py" in out
    assert "Skipped day2_setup01_phone.part.mp4: this recording was cut off. Delete it." in out
    assert "Skipped day2_setup07_phone.mp4: day2_setup07_seats.json is not next to it." in out
    assert "  Skipped: its seat map cannot be used: the seat map was drawn on a 4:3 picture" in out
    assert "Draw the seats again and film it again." in out and "--reset-seats" not in out
    assert "  Skipped: it cannot be played, so the file is damaged." in out
    assert "  Skipped: it is too short. A clip needs at least 2 seconds." in out
    assert "on 1 clip from 1 setup" in out and saved(day)[0]["clips_checked"] == 1


def test_settings_the_demo_refuses_skip_the_clip_and_do_not_stop_the_check(day, monkeypatch, capsys):
    from app.config import loader

    def refuse(path):
        raise loader.ConfigError("a seat lies outside the picture")

    monkeypatch.setattr(loader, "load_ride_config", refuse)
    film("day2_setup01_phone", ("down", "on", True), ("down", "on", True), seconds=0.5)
    assert C.main(["--day", "2"]) == 1
    printed = capsys.readouterr()
    assert "  Skipped: its seat map cannot be used: a seat lies outside the picture." in printed.out
    assert "Nothing was checked." in printed.err and saved(day) == []


def test_no_clips_says_where_to_put_them(day, capsys):
    film("day1_setup01_phone", ("up", "off", False), ("up", "off", False), seconds=0.5)
    assert C.main(["--day", "2"]) == 1
    err = capsys.readouterr().err
    assert "There are no clips of day 2 to check in" in err and "from the shared folder" in err
    assert C.main(["--day", "1", "--setup", "9"]) == 1
    assert "There are no clips of day 1, setup 9 to check" in capsys.readouterr().err
    assert saved(day) == []


class ClosingPose(BBoxHeuristicPose):
    closed = 0

    def close(self):
        self.closed += 1


def test_the_hand_finder_is_closed_once_at_the_very_end(day, monkeypatch):
    """Never between two clips (they share it), and not left open (Python would print a long error when it ends)."""
    pose = ClosingPose("not needed here")
    monkeypatch.setattr(C, "load_models", lambda: stand_ins(pose=pose))
    real, open_before = C.check_clip, []

    def remember(*args):
        open_before.append(pose.closed)
        return real(*args)

    monkeypatch.setattr(C, "check_clip", remember)
    for shot in ("phone", "no-phone"):
        film(f"day2_setup01_{shot}", ("down", "on", False), ("down", "on", False), seconds=2)
    assert C.main(["--day", "2"]) == 0
    assert open_before == [0, 0] and pose.closed == 1


@pytest.mark.parametrize("error", [OSError("the drive is gone"), RuntimeError("the model gave up"), MemoryError()])
@pytest.mark.parametrize("day_number", [2, 3])
def test_an_unexpected_error_in_one_clip_does_not_lose_the_others(day, monkeypatch, capsys, error, day_number):
    """A whole filming day takes long. One bad clip near the end must not throw the rest away, and is named as missing."""
    for shot in ("bar-down_belt-off", "bar-up_belt-off", "no-phone"):
        film(f"day{day_number}_setup01_{shot}", ("down", "off", False), ("down", "off", False), seconds=2)
    real = C.check_clip

    def one_breaks(path, *args):
        if path.stem.endswith("bar-up_belt-off"):
            raise error
        return real(path, *args)

    monkeypatch.setattr(C, "check_clip", one_breaks)
    assert C.main(["--day", str(day_number)]) == 0
    printed = capsys.readouterr()
    assert f"  Skipped: something went wrong ({type(error).__name__}: {error})." in printed.out
    assert f"1 of 3 clips broke off with an error, the first one day{day_number}_setup01_bar-up_belt-off." in printed.out
    assert printed.err.count("Traceback") == 1
    result = saved(day)[0]
    assert (result["clips_checked"], result["clips_found"]) == (2, 3)
    assert {c["clip"].split("_", 2)[2] for c in result["checks"]} == {"bar-down_belt-off", "no-phone"}
    assert any(gap.startswith("setup 1: 9 of 11 clips") for gap in result["not_checked"])  # the broken clip is one of them


def test_when_every_clip_breaks_it_says_so_and_saves_nothing(day, monkeypatch, capsys):
    for shot in ("bar-up_belt-off", "no-phone"):
        film(f"day2_setup01_{shot}", ("up", "off", False), ("up", "off", False), seconds=0.5)

    def breaks(*args):
        raise RuntimeError("the model gave up")

    monkeypatch.setattr(C, "check_clip", breaks)
    assert C.main(["--day", "2"]) == 1
    printed = capsys.readouterr()
    assert "2 of 2 clips broke off" in printed.out and "Nothing was checked." in printed.err
    assert printed.err.count("Traceback") == 1 and saved(day) == []


def test_ctrl_c_still_gives_the_result_so_far(day, monkeypatch, capsys):
    for shot in ("bar-down_belt-off", "bar-up_belt-off"):
        film(f"day2_setup01_{shot}", ("up", "off", False), ("up", "off", False), seconds=2)
    real, done = C.check_clip, []

    def second_time_stops(*args):
        if done:
            raise KeyboardInterrupt
        done.append(args)
        return real(*args)

    monkeypatch.setattr(C, "check_clip", second_time_stops)
    assert C.main(["--day", "2"]) == 0
    out = capsys.readouterr().out
    assert "Stopped after 1 of 2 clips." in out and "on 1 clip from 1 setup" in out
    assert saved(day)[0]["clips_checked"] == 1 and saved(day)[0]["clips_found"] == 2


WINDOW = """
import fcntl, sys, termios, time
from pathlib import Path
sys.path.insert(0, "backend/tests/bench")
import test_check_clips as T
fcntl.ioctl(0, termios.TIOCSCTTY, 0)  # this terminal is the program's own
C, home = T.C, Path(sys.argv[1])
sys.argv = ["check_clips.py", "--day", "1"]
C.record.FOLDER, C.bench.BENCH_DIR, C.load_models = home / "footage", home / "bench", T.stand_ins
C.bench.model_report, C.bench.model_fingerprints = lambda: [], lambda: {"restraint_classifier.onnx": "aaaa"}
real, done = C.check_clip, []
def slow_second_clip(*args):
    if done:
        print("SECOND CLIP", flush=True)
        time.sleep(60)
    done.append(1)
    return real(*args)
C.check_clip = slow_second_clip
raise SystemExit(C.start())
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such terminal")
def test_closing_the_terminal_window_keeps_the_results(day):
    """In a real terminal that really goes away: from then on every print fails, and it must still save."""
    import os
    import pty

    for shot in ("bar-down_belt-off", "bar-up_belt-off"):
        film(f"day1_setup01_{shot}", ("up", "off", False), ("up", "off", False), seconds=2)
    window, inside = pty.openpty()
    run = subprocess.Popen([sys.executable, "-c", WINDOW, str(day)], cwd=REPO, stdin=inside, stdout=inside, stderr=inside,
                           start_new_session=True)  # fmt: skip
    os.close(inside)
    try:
        shown = b""
        while b"SECOND CLIP" not in shown:
            shown += os.read(window, 4096)  # raises OSError when the program ended too early
        os.close(window)  # the window is closed: the system sends SIGHUP by itself
        assert run.wait(30) == 0
    finally:
        run.kill()
        run.wait()
    (result,) = saved(day)
    assert (result["clips_checked"], result["clips_found"]) == (1, 2) and result["checks"]


def test_one_unreadable_clip_does_not_stop_the_final_test(day, monkeypatch, capsys):
    for shot in ("bar-down_belt-off", "bar-up_belt-off"):
        film(f"day3_setup01_{shot}", ("up", "off", False), ("up", "off", False), seconds=2)
    monkeypatch.setattr(C, "LISTS", ())
    broken = C.record.FOLDER / "day3_setup01_bar-down_belt-off.mp4"
    real = Path.read_bytes

    def read(path):
        if path.name == broken.name:
            raise OSError(5, "Input/output error")
        return real(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    assert C.in_the_lists([broken, broken.with_name("day3_setup01_bar-up_belt-off.mp4")]) == {
        broken.stem: set(), "day3_setup01_bar-up_belt-off": set()}  # fmt: skip
    assert C.main(["--day", "3"]) == 0


@pytest.mark.parametrize("script", ["check_clips.py", "rehearse.py", "demo_day.py"])
def test_ctrl_c_right_at_the_start_is_calm(script):
    """The first seconds load the AI. Ctrl+C then printed a page of Python."""
    run = (
        "import runpy, sys; sys.path.insert(0, 'scripts'); import bench, film_day, record\n"
        "class Interrupted:\n"
        "    def __getattr__(self, name): raise KeyboardInterrupt\n"
        "    __truediv__ = __getattr__\n"
        "record.FOLDER = bench.BENCH_DIR = sys.modules['websockets.exceptions'] = Interrupted()\n"
        f"sys.argv = ['{script}'] + ['--day', '2'] * ('{script}' == 'check_clips.py')\n"
        f"runpy.run_path('scripts/{script}', run_name='__main__')"
    )
    done = subprocess.run([sys.executable, "-c", run], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert "Stopped." in done.stdout + done.stderr and "Traceback" not in done.stderr, done.stderr
    assert done.returncode in (0, 130)


def test_only_the_chatter_of_the_hand_finder_is_left_out():
    """49 of 69 lines were start-up chatter in a try on 2026-12-28. A real error must still be seen, also at the end."""
    run = (
        "import os, sys; sys.path.insert(0, 'scripts'); import bench\n"
        "with bench.without_chatter():\n"
        "    os.write(2, b'WARNING: [model_load.cc:462] Sparsity tensors may not yet be fully supported.\\n' * 5000)\n"
        "    os.write(2, b'ERROR: the model is damaged\\n')\n"
        "    print('a warning of ours', file=sys.stderr)\n"
        "    os.write(2, b'no line end')\n"
        "print('after', file=sys.stderr)\n"
        "with bench.without_chatter():\n"
        "    raise SystemExit(3)\n"
    )
    done = subprocess.run([sys.executable, "-c", run], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert done.stderr.splitlines() == ["ERROR: the model is damaged", "a warning of ours", "no line endafter"]
    assert done.returncode == 3


# ---------------------------------------------------------------- honest about what the day may be used for


@pytest.mark.parametrize(
    ("number", "says"),
    [
        (1, "these numbers look better than the demo will be"),
        (2, "comes from day 3"),
        (3, "This number leaves out what is NOT CHECKED above"),  # one clip of eleven
    ],
)
def test_each_day_says_what_its_number_is_worth(day, capsys, number, says):
    film(f"day{number}_setup01_no-phone", ("down", "on", False), ("down", "on", False), seconds=2)
    assert C.main(["--day", str(number)]) == 0
    out = capsys.readouterr().out
    assert says in out and "film more setups" in out


def test_choosing_models_by_the_final_test_is_pointed_out(day, monkeypatch, capsys):
    film("day3_setup01_no-phone", ("down", "on", False), ("down", "on", False), seconds=2)
    clock = iter(f"2026122{n}_120000" for n in range(9))
    monkeypatch.setattr(C.time, "strftime", lambda _f: next(clock))
    for sha, sets in (("aaaa", None), ("aaaa", None), ("bbbb", 2), ("cccc", 3)):
        monkeypatch.setattr(
            C.bench, "model_fingerprints", lambda sha=sha: {"restraint_classifier.onnx": sha}
        )
        assert C.main(["--day", "3"]) == 0
        out = capsys.readouterr().out
        assert ("different sets of models on day 3" in out) == bool(sets)
        assert sets is None or f"You have now checked {sets} different sets of models on day 3." in out


def test_the_result_holds_numbers_and_names_of_clips_only(day):
    film("day2_setup01_no-phone", ("down", "on", False), ("down", "on", False), seconds=2)
    assert C.main(["--day", "2"]) == 0
    assert sorted(p.name[:11] for p in (day / "bench").iterdir()) == ["clip_check_", "seen"]
    assert set(saved(day)[0]) == {
        "day", "setup", "better_phones", "clips_checked", "clips_found", "models", "app", "not_checked", "worth", "swapped",
        "summary", "checks",
    }  # fmt: skip


def test_a_result_that_cannot_be_saved_is_still_printed(day, monkeypatch, capsys):
    (day / "bench").write_text("a file where the folder should be", encoding="utf-8")
    film("day2_setup01_no-phone", ("down", "on", False), ("down", "on", False), seconds=2)
    assert C.main(["--day", "2"]) == 0
    printed = capsys.readouterr()
    assert "Right in 4 of 4 checks" in printed.out and "Could not save the result to" in printed.err
    assert "GOALS FOR THE DEMO" in printed.out


def test_a_long_list_of_mistakes_is_cut_with_the_longest_first(capsys):
    """14 clips with one mistake each: 12 lines, the worst on top, and a word about the other two."""
    rows = [
        {"clip": f"day2_setup{n:02d}_bar-up_belt-off", "setup": n, "seat": LEFT, "truth": "Bar up", "reading": "bar",
         "looks": 20, "right": 20 - n, "answers": {"Bar up": 20 - n, "Bar looks down": n}, "wrong": {"Bar looks down": n},
         "dangerous": {"Bar looks down": n}, "dangerous_looks": n, "first_dangerous_s": 1.0, "longest_dangerous_s": n / 10,
         "cannot_see": {}}
        for n in range(1, 15)
    ]  # fmt: skip
    lines = C.report(2, rows, C.summary(rows), [], [], C.ABOUT_THE_DAY[2]).splitlines()
    listed = [x for x in lines if x.startswith("  day2_setup")]
    assert len(listed) == C.MOST_LINES == 12
    assert (
        "day2_setup14" in listed[0] and "in 14 of 20 pictures" in listed[0] and "day2_setup03" in listed[-1]
    )
    assert "  ... and 2 more. All of them are in the saved file." in lines


@pytest.mark.parametrize(
    ("times", "seconds"),
    [
        ([], 0.0),
        ([2.0], 0.1),
        ([1.0, 1.1, 1.2], 0.3),
        ([1.0, 1.1, 1.5, 1.6, 1.7, 1.8], 0.4),
        ([1.0, 2.0, 3.0], 0.1),
    ],
)
def test_the_longest_stretch_ends_at_a_gap(times, seconds):
    assert C.longest(times) == seconds


def test_better_phones_needs_the_larger_detector_and_then_uses_it(day, monkeypatch, capsys):
    monkeypatch.setenv("CTD_MODELS_DIR", str(day))
    monkeypatch.setenv("CTD_DETECTOR", "")  # so that it is put back: the command itself sets it
    film("day2_setup01_no-phone", ("down", "on", False), ("down", "on", False), seconds=2)
    assert C.main(["--day", "2", "--better-phones"]) == 1
    assert "Start scripts/run_bench.sh --better-phones once" in capsys.readouterr().err
    (day / C.bench.LARGE_DETECTOR).write_bytes(b"x")
    assert C.main(["--day", "2", "--better-phones"]) == 0
    assert C.os.environ["CTD_DETECTOR"] == C.bench.LARGE_DETECTOR and saved(day)[0]["better_phones"] is True


# ---------------------------------------------------------------- the goals of the demo, and the round before


def checks(n, right=20, dangerous=0, truth="Bar up", setups=1, footage="f"):
    """``n`` checks of 20 pictures each, as check_clip gives them. ``right`` and ``dangerous`` are pictures."""
    return [
        {"clip": f"day2_setup{i % setups + 1:02d}_clip{i}", "setup": i % setups + 1, "seat": LEFT, "truth": truth, "reading": "bar",
         "looks": 20, "right": right, "answers": {"Bar up": right, "Not sure": 20 - right}, "wrong": {"Not sure": 20 - right},
         "dangerous": {}, "dangerous_looks": dangerous, "first_dangerous_s": None, "longest_dangerous_s": 0.0, "cannot_see": {},
         "footage": footage}
        for i in range(n)
    ]  # fmt: skip


def goal_block(printed):
    return printed.partition("GOALS FOR THE DEMO")[2]


def row(printed, name):
    return next(x for x in goal_block(printed).splitlines() if x.startswith(name))


def test_two_made_up_rounds_give_met_not_yet_better_and_worse(day, monkeypatch, capsys):
    """The whole tool, twice. The first model takes halfway for up, the second one takes up for halfway."""
    seat_map(2, 2)
    agree(setups="2", Bar_up="6 of 8", Bar_halfway="6 of 8")
    for setup in (1, 2):
        for bar in ("up", "halfway"):
            for belt in ("off", "on"):
                film(f"day2_setup0{setup}_bar-{bar}_belt-{belt}", (bar, belt, False), (bar, belt, False), seconds=2)

    def play(fingerprint, **wrong):
        reads = PaintReader("restraint", {**BAR_STATES, **wrong}, RestraintState, upper=True)
        monkeypatch.setattr(C, "load_models", lambda **_: stand_ins(restraint=reads))
        monkeypatch.setattr(C.bench, "model_fingerprints", lambda: {"restraint_classifier.onnx": fingerprint})
        assert C.main(["--day", "2"]) == 0
        return capsys.readouterr().out

    first = play("aaaa", halfway="OPEN")
    assert "1 MET, 1 NOT YET, 0 not decided." in first and "It never means safe" in first
    assert row(first, "Bar up").split() == ["Bar", "up", "8", "of", "8", "6", "-", "MET"]
    assert row(first, "Bar halfway").split() == ["Bar", "halfway", "0", "of", "8", "6", "-", "NOT", "YET"]
    assert "No better or worse yet" in first
    second = play("bbbb", up="PARTIAL")
    assert row(second, "Bar up").endswith("NOT YET  worse: 0 up, 8 down")
    assert row(second, "Bar halfway").endswith("MET      better: 8 up, 0 down")
    assert row(second, "Belt off").endswith("same")
    assert "Other model files: lap bar." in second and "The app has changed" not in second
    assert "No better or worse yet" not in play("bbbb", up="PARTIAL")  # the same models again: still against the first


@pytest.mark.parametrize(
    ("right", "of", "dangerous", "enough_setups", "word"),
    [
        (16, 20, 0, True, "MET"), (15, 20, 0, True, "NOT YET"),
        (32, 40, 0, True, "MET"), (31, 40, 0, True, "NOT YET"),
        (19, 19, 0, True, "TOO FEW"), (40, 40, 0, False, "TOO FEW"),
        (40, 40, 1, True, "NOT YET"), (4, 4, 1, False, "NOT YET"),
    ],
)  # fmt: skip
def test_a_verdict_needs_the_share_enough_checks_enough_setups_and_no_danger(right, of, dangerous, enough_setups, word):
    t = {"right_checks": right, "checks": of, "dangerous_checks": dangerous}
    assert C.verdict(t, (16, 20), enough_setups) == word
    assert C.verdict(t, None, enough_setups) == "no goal"


@pytest.mark.parametrize(
    ("up", "down", "word"),
    [(5, 0, "better"), (4, 0, "unclear"), (6, 1, "unclear"), (7, 1, "better"),
     (0, 5, "worse"), (0, 4, "unclear"), (1, 6, "unclear"), (1, 7, "worse"), (0, 0, "same")],
)  # fmt: skip
def test_a_small_change_is_not_called_better_or_worse(up, down, word):
    """Two equally good models differ in a few checks by luck, and Cam must not train again because of that."""
    then, now = checks(20), checks(20)
    for i in range(up):
        then[i]["right"] = 0
    for i in range(up, up + down):
        now[i]["right"] = 0
    assert C.since(then, now).split(":")[0] == word


def test_a_new_dangerous_mistake_is_never_better():
    wrong, right = {"right": 0}, {"right": 20}
    then = [{**r, **wrong} for r in checks(13)]
    now = [{**r, **right} for r in checks(12)] + [{**checks(13)[12], **wrong, "dangerous_looks": 1}]
    assert C.since(then, now) == "worse: 12 up, 1 down, +1 dangerous"
    # It stops being dangerous only because it says "Not sure" everywhere
    assert C.since(checks(10, 19, 1), checks(10, 5)) == "mixed: 0 up, 10 down, -10 dangerous"
    assert C.since(checks(12, 19, 1), checks(12, 19)) == "better: 12 up, 0 down, -12 dangerous"
    one, other = checks(2, 19), checks(2, 19)
    one[0]["dangerous_looks"] = other[1]["dangerous_looks"] = 1
    assert C.since(one, other).startswith("unclear")


def test_a_big_step_below_the_line_counts_too():
    """10% to 75% of the pictures: no check is right yet, but the model has learned a lot."""
    assert C.since(checks(40, 2), checks(40, 15)) == "better: 40 up, 0 down"


def test_a_line_without_a_model_says_so_even_when_somebody_walks_past():
    empty = checks(4, 0)
    for r in empty:
        r["answers"] = {C.NO_MODEL: 17, R.CANNOT_SEE: 3}
    assert C.summary(empty)[0]["nothing_to_check"] == C.NO_MODEL
    assert C.since(empty, checks(4)) == "-"
    empty[0]["answers"] = {C.NO_MODEL: 1, "Bar up": 19}  # a model did read here
    assert C.summary(empty)[0]["nothing_to_check"] is None


def round_file(folder, stamp, rows, models="old", number=2, **other):
    folder = folder / "bench"
    folder.mkdir(exist_ok=True)
    note = {"models": models and {"belt_classifier.onnx": models}, "better_phones": False, "app": "app1", "checks": rows, **other}
    (folder / f"clip_check_day{number}_{stamp}.json").write_text(json.dumps(note), encoding="utf-8")


def before(rows, models="new", better_phones=False):
    return C.round_before(rows, {"belt_classifier.onnx": models}, better_phones)


def test_which_round_is_the_one_before(day):
    rows = checks(20)
    assert before(rows) is None
    round_file(day, "20270101_100000", rows, "older")
    round_file(day, "20270102_100000", rows[:10], "old")  # one round in two parts
    round_file(day, "20270102_110000", rows[10:], "old", app="app2")
    round_file(day, "20270103_100000", rows[:2], "quick look")
    round_file(day, "20270104_100000", rows, "large detector", better_phones=True)
    round_file(day, "20270105_100000", rows, None)
    round_file(day, "20270106_100000", rows, "final", number=3)
    round_file(day, "20270107_100000", rows, "new")  # the models of now
    found = before(rows)
    assert found["models"] == {"belt_classifier.onnx": "old"} and len(found["checks"]) == 20
    assert found["time"] == "20270102_110000" and found["apps"] == {"app1", "app2"}
    assert before(rows, better_phones=True)["models"] == {"belt_classifier.onnx": "large detector"}


def test_damaged_results_and_other_footage_are_left_out(day):
    rows = checks(20)
    round_file(day, "20270101_100000", rows)
    round_file(day, "20270102_100000", checks(20, footage="filmed again"), "other footage")
    for i, text in enumerate(("", '{"models": ', "[]", "{}", '{"models": {"a": "b"}, "better_phones": false, "checks": [1]}')):
        (day / "bench" / f"clip_check_day2_2027020{i + 1}_100000.json").write_text(text, encoding="utf-8")
    assert before(rows)["time"] == "20270101_100000"


def test_a_clip_filmed_again_or_seats_drawn_again_are_another_check(day):
    def footage():
        assert C.main(["--day", "2"]) == 0
        return {r["footage"] for r in saved(day)[-1]["checks"]}

    name = "day2_setup01_no-phone"
    film(name, ("down", "on", False), ("down", "on", False), seconds=2)
    first = footage()
    assert first == footage() and len(first) == 1
    seat_map(2, 1, note="drawn again")
    seats = json.loads(C.film_day.seats_path(2, 1).read_text(encoding="utf-8"))
    seats["seats"][LEFT][0] = [42, 40]
    C.film_day.seats_path(2, 1).write_text(json.dumps(seats), encoding="utf-8")
    other_seats = footage()
    film(name, ("up", "on", False), ("down", "on", False), seconds=2)
    assert len({*first, *other_seats, *footage()}) == 3


@pytest.mark.parametrize("app", ["app1", "app2"])
def test_a_change_of_the_app_is_said(day, app):
    rows = checks(20)
    round_file(day, "20270101_100000", rows)
    said = C.against_goals(rows, C.summary(rows), *C.read_goals(), before(rows), app, {"belt_classifier.onnx": "new"})
    assert ("The app has changed since then too" in said) == (app == "app2")


def test_all_met_still_says_it_is_not_about_safety_and_fits_in_a_chat(day):
    agree(**{name.replace(" ", "_"): "16 of 20" for name in C.IN_ORDER})
    rows = [r for name in C.IN_ORDER for r in checks(200, truth=name, setups=10)]
    round_file(day, "20270101_100000", [{**r, "right": 0, "dangerous_looks": 1} for r in rows])
    said = C.against_goals(rows, C.summary(rows), *C.read_goals(), before(rows), "app2", {"belt_classifier.onnx": "new"})
    assert "11 MET, 0 NOT YET, 0 not decided." in said and "It never means safe." in said
    assert max(map(len, said.splitlines())) <= 100


def test_a_part_of_the_day_is_too_few_and_no_goal_gives_no_verdict(day):
    rows = checks(63, setups=9)
    agree(Bar_up="16 of 20")
    said = C.against_goals(rows, C.summary(rows), *C.read_goals(), None, "app1", {})
    assert row(said, "Bar up").endswith("TOO FEW") and "10 setups (here: 9)" in said
    agree()
    said = C.against_goals(rows, C.summary(rows), *C.read_goals(), None, "app1", {})
    assert "Nobody has agreed on a goal yet" in said and "Bar up" not in said


@pytest.mark.parametrize(
    ("old", "new", "says"),
    [
        ("- Belt off:", "- Belt of:", ['is not one of our lines', '"Belt off" is missing']),
        ("- Belt off: not agreed yet", "- Belt on: 8 of 10\n- Belt off: not agreed yet", ['"Belt on" is there twice']),
        ("- Bar up: not agreed yet", "- Bar up: 28 of 20", ['Bar up: "28 of 20" is not a goal']),
        ("- Bar up: not agreed yet", "- Bar up: 0 of 20", ['Bar up: "0 of 20" is not a goal']),
        ("- Bar up: not agreed yet", "- Bar up: 80%", ['Bar up: "80%" is not a goal']),
        ("- Bar up: not agreed yet", "- Bar up:", ['Bar up: "" is not a goal']),
        ("- Setups: 10", "- Setups: 0", ['Setups: "0" is not a whole number']),
        (None, None, ["DEMO_GOALS.md"]),
    ],
)
def test_a_mistake_in_the_goals_stops_before_the_long_check_but_never_the_final_test(day, monkeypatch, capsys, old, new, says):
    film("day2_setup01_no-phone", ("down", "on", False), ("down", "on", False), seconds=2)
    film("day3_setup01_no-phone", ("down", "on", False), ("down", "on", False), seconds=2)
    if old:
        text = C.GOALS.read_text(encoding="utf-8")
        assert old in text
        C.GOALS.write_text(text.replace(old, new), encoding="utf-8")
    else:
        C.GOALS.unlink()
    assert C.main(["--day", "3"]) == 0
    printed = capsys.readouterr().out
    assert "Right in 4 of 4 checks" in printed and "GOALS FOR THE DEMO" not in printed and "Compared with" not in printed
    monkeypatch.setattr(C, "load_models", lambda **_: pytest.fail("the long part began"))
    assert C.main(["--day", "2"]) == 1
    printed = capsys.readouterr().err
    assert "Nothing was checked yet" in printed and all(x in printed for x in says), printed


def test_goals_typed_on_any_computer_are_read(day):
    agree(Bar_up="16 of 20")
    text = C.GOALS.read_text(encoding="utf-8")
    typed = text.replace("- Bar up: 16 of 20 (a note)", "-  Bar up :16 of 20  ").replace("\n", "\r\n")
    C.GOALS.write_bytes(b"\xef\xbb\xbf" + typed.encode())
    goals, setups = C.read_goals()
    assert goals["Bar up"] == (16, 20) and goals["Belt on"] is None and setups == 10


def test_the_goals_page_of_the_project_can_be_read_and_reached():
    """docs/DEMO_GOALS.md itself: no typo, no goal that a whole filming day can never reach, and its counts are true."""
    page = REPO / "docs" / "DEMO_GOALS.md"
    assert page == C.GOALS
    goals, setups = C.read_goals()
    assert 5 <= setups <= 10
    whole_day = dict.fromkeys(C.IN_ORDER, 0)
    for setup in range(1, 11):  # docs/FILMING.md: seat 1 is empty in setup 06, seat 2 in setup 07
        for shot in C.film_day.SHOTS:
            clip = C.film_day.CLIP.fullmatch(f"day2_setup{setup:02d}_{shot}")
            for seat in C.truths(clip, {6: 1, 7: 2}.get(setup)):
                for t in seat:
                    whole_day[t.words] += 1
    text = page.read_text(encoding="utf-8")
    for name, n in whole_day.items():
        assert f"(a whole day has {n} checks)" in next(x for x in text.splitlines() if x.startswith(f"- {name}:"))
        assert goals[name] is None or goals[name][1] < n, f"{name}: a whole day has only {n} checks"


def test_the_goals_come_after_the_result_is_on_disk(day, monkeypatch, capsys):
    film("day2_setup01_no-phone", ("down", "on", False), ("down", "on", False), seconds=2)

    def broken(*_):
        raise RuntimeError("a bug in the new part")

    with monkeypatch.context() as m:
        m.setattr(C, "against_goals", broken)
        with pytest.raises(RuntimeError):
            C.main(["--day", "2"])
    assert len(saved(day)) == 1


@pytest.mark.parametrize(("number", "again"), [(2, False), (3, True)])
def test_a_new_round_through_the_whole_tool(day, monkeypatch, number, again):
    """Same table with and without the notes, and the final test never uses them."""
    asked = []

    class Watched(SeatDetector):
        def detect(self, frame):
            asked.append(1)
            return super().detect(frame)

    monkeypatch.setattr(C, "load_models", lambda: stand_ins(detector=Watched()))
    film(f"day{number}_setup01_mixed", ("up", "on", True), ("down", "off", False), seconds=2)
    assert C.main(["--day", str(number)]) == 0
    first = len(asked)
    assert first >= 5
    assert C.main(["--day", str(number)]) == 0
    assert len(asked) == (2 * first if again else first)
    one, two = saved(day)[0], saved(day)[-1]
    assert one["checks"] == two["checks"]


@pytest.mark.parametrize("number", ["2", "3"])
def test_body_points_go_with_the_last_clip_too(day, number):
    """Somebody takes back their consent, and nothing of that day is left: the check has nothing to do, but cleans up."""
    name = "day2_setup01_mixed"
    film(name, ("up", "on", True), ("down", "off", False), seconds=2)
    assert C.main(["--day", "2"]) == 0 and len(list((day / "bench" / "seen").iterdir())) == 1
    (C.record.FOLDER / f"{name}.mp4").unlink()
    assert C.main(["--day", number]) == 1
    assert not list((day / "bench" / "seen").iterdir())
