"""scripts/film_day.py: the right clips with the right labels, no mixed-up days, and Ryan's real import tool accepts them."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
import film_day  # noqa: E402

SEATS = {"width": 640, "height": 360, "seats": {"BENCH-S1": [[40, 40], [300, 40], [300, 340], [40, 340]],
                                               "BENCH-S2": [[340, 40], [600, 40], [600, 340], [340, 340]]}}  # fmt: skip


@pytest.fixture
def camera(monkeypatch):
    """A pretend camera for the look film_day.py takes before the first clip: its picture size, who was asked for
    a picture, and the commands the recorder got."""
    state = SimpleNamespace(size=(640, 360), asked=[], commands=[])

    def probe(number):
        state.asked.append(number)
        return state.size

    monkeypatch.setattr(film_day.bench, "probe", probe)
    return state


@pytest.fixture
def folder(tmp_path, monkeypatch, camera):
    """Clips and seat map in a temporary folder, and a pretend recorder that writes a short clip."""
    monkeypatch.setattr(film_day.record, "FOLDER", tmp_path / "footage")
    monkeypatch.setattr(film_day.bench, "BENCH_DIR", tmp_path / "bench")
    (tmp_path / "bench").mkdir()
    (tmp_path / "bench" / "seats.json").write_text(json.dumps(SEATS))
    filmed = []

    def fake_main(argv):
        filmed.append(argv[0])
        camera.commands.append(list(argv))
        clip(film_day.record.FOLDER / f"{argv[0]}.mp4")
        return 0

    monkeypatch.setattr(film_day.record, "main", fake_main)
    monkeypatch.setattr(film_day, "hands_line", lambda path, empty: f"(hands of {path.stem}, empty {empty})")
    return tmp_path / "footage", filmed


def clip(path, frames=20):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    rng = np.random.default_rng(list(path.name.encode()))
    for _ in range(frames):
        w.write(rng.integers(0, 255, (360, 640, 3), np.uint8))
    w.release()


def answers(monkeypatch, *given):
    left = iter(given)
    monkeypatch.setattr("builtins.input", lambda _="": next(left, ""))


def film(day, setup=1):
    return film_day.main(["film", "--day", str(day), "--setup", str(setup)])


def test_films_every_mix_of_bar_and_belt_and_carries_on_after_a_stop(folder, monkeypatch):
    clips, filmed = folder
    answers(monkeypatch, "", "", "", "", "r", "", "", "q")  # two riders, clip 1 kept, clip 2 filmed twice, then stop
    assert film(1) == 0
    assert filmed == ["day1_setup01_bar-up_belt-off", "day1_setup01_bar-halfway_belt-off", "day1_setup01_bar-halfway_belt-off"]
    answers(monkeypatch)
    assert film(1) == 0
    assert len(filmed) == 3 + 9 and len(list(clips.glob("*.mp4"))) == 11  # only the missing ones
    states = {tuple(p.stem.split("_")[2:4]) for p in clips.glob("*_belt-*.mp4")}
    mixes = {(f"bar-{b}", f"belt-{s}") for b in ("up", "halfway", "down") for s in ("off", "on")}
    assert states == mixes | {("bar-down", "belt-covered")}
    assert (clips / "day1_setup01_lap-covered.mp4").is_file()


def test_the_hands_are_looked_at_right_after_each_phone_clip(folder, monkeypatch, capsys):
    """The import only noticed clips without hands when everybody had gone home."""
    answers(monkeypatch, "2")  # seat 2 stays empty
    assert film(1) == 0
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("(hands")]
    assert said == ["(hands of day1_setup01_phone, empty 2)", "(hands of day1_setup01_no-phone, empty 2)"]


HANDS_LINE = film_day.hands_line  # the real one: the fixture above puts a stand-in there


def hands(monkeypatch, empty=None, stdout=b"", raises=None, order="ab"):
    """``order``: the seats a (left chair) and b (right chair) as the seat map lists them."""
    ran = []
    chairs = dict(zip("ab", SEATS["seats"].values(), strict=True))
    note = film_day.seats_path(2, 7)
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps({**SEATS, "seats": {n: chairs[n] for n in order}, "filmed_on": "2026-12-26"}), encoding="utf-8")

    def run(command, **kw):
        ran.append((command, kw))
        if raises:
            raise raises
        return SimpleNamespace(returncode=0, stdout=stdout, stderr=b"")

    monkeypatch.setattr(film_day.subprocess, "run", run)
    line = HANDS_LINE(film_day.record.FOLDER / "day2_setup07_phone.mp4", empty)
    ((command, kw),) = ran
    assert [Path(c).name for c in command[1:]] == ["hands_in_clip.py", "day2_setup07_phone.mp4", "day2_setup07_seats.json"]
    assert kw["timeout"] == film_day.HANDS_WAIT_S
    return line


@pytest.mark.parametrize(
    ("counts", "empty", "few"),
    [((10, 5), None, None), ((10, 4), None, "seat 2"), ((0, 10), None, "seat 1"), ((0, 0), None, "seat 1 and 2"),
     ((10, 0), 2, None), ((0, 10), 1, None), ((4, 0), 2, "seat 1")],
)  # fmt: skip
def test_too_few_hands_are_named_per_seat_but_never_for_the_empty_chair(folder, monkeypatch, counts, empty, few):
    said = json.dumps({"looks": 10, "seats": dict(zip(("a", "b"), counts, strict=True))}).encode()
    line = hands(monkeypatch, empty, b"start-up chatter\n" + said + b"\n")
    for n, k in enumerate(counts, 1):
        assert (f"seat {n} in {k} of 10 pictures" in line) is (n != empty)
    assert line.startswith("WARNING: ") is bool(few)
    assert few is None or f"too few for {few}: the phone model learns nothing without hands. Film it again (r)" in line


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_seat_1_is_the_left_chair_whatever_the_seat_map_lists_first(folder, monkeypatch, order):
    """The person on the right shows no hands. With the seats mixed up, the empty chair was blamed, every time."""
    said = json.dumps({"looks": 10, "seats": {n: {"a": 3, "b": 9}[n] for n in order}}).encode()
    line = hands(monkeypatch, None, said, order=order)
    assert "seat 1 in 3 of 10 pictures, seat 2 in 9 of 10" in line and "too few for seat 1:" in line
    assert "WARNING" not in hands(monkeypatch, 1, said, order=order)


def test_the_rides_own_seat_names_count_more_than_the_place(folder):
    left, right = SEATS["seats"].values()
    assert film_day.seat_order({"C1-R1-S2": left, "C1-R1-S1": right}) == ["C1-R1-S1", "C1-R1-S2"]  # as the demo does
    assert film_day.seat_order({"x": right, "y": left}) == ["y", "x"]


@pytest.mark.parametrize(
    ("stdout", "raises", "why"),
    [
        (b'{"error": "pose is not available (no model)"}', None, "pose is not available (no model)"),
        (b"", None, "the hand finder stopped"),
        (b"Segmentation fault", None, "the hand finder stopped"),
        (b"[1, 2]", None, "the hand finder stopped"),
        (b'{"looks": 10}', None, "the hand finder stopped"),
        (b"", OSError("no such file"), "the hand finder stopped"),
        (b"", subprocess.TimeoutExpired("x", 60), "it took too long"),
    ],
)
def test_a_hand_check_that_fails_says_so_and_never_stops_the_filming(folder, monkeypatch, stdout, raises, why):
    """It must not sound as if the hands were fine, and not as if they were missing."""
    assert hands(monkeypatch, None, stdout, raises) == f"The hands were not checked: {why}. Look at the clip yourself."


@pytest.mark.parametrize("later_version", [False, True])
def test_the_hands_are_counted_with_the_imports_own_code(folder, later_version):
    """In its own process, as film_day.py runs it: training/data has a "common" module that other tests have too."""
    clip(film_day.record.FOLDER / "day1_setup01_phone.mp4", frames=100)  # 10 seconds: a look at 0, 2, 4, 6 and 8 s
    seats = film_day.record.FOLDER / "day1_setup01_seats.json"
    seats.write_text(json.dumps(SEATS), encoding="utf-8")
    code = f"""
import sys; sys.path.insert(0, "scripts")
import hands_in_clip, import_footage as importer
looks = []
def wrist_crops(frame, calib, detector, pose):
    assert (detector, pose) == ("detector", "pose") and list(calib.seat_polygons) == ["BENCH-S1", "BENCH-S2"]
    looks.append(1)
    found = {{"BENCH-S1": (0, 0, 9, 9)}} | ({{"BENCH-S2": (0, 0, 9, 9)}} if len(looks) == 3 else {{}})
    return (found, 2) if {later_version} else found
importer.wrist_crops, importer.phone_tools = wrist_crops, lambda: ("detector", "pose", None)
hands_in_clip.main(sys.argv[1:])
importer.phone_tools = lambda: (None, None, "pose is not available")
hands_in_clip.main(sys.argv[1:])
"""
    args = [sys.executable, "-c", code, str(film_day.record.FOLDER / "day1_setup01_phone.mp4"), str(seats)]
    done = subprocess.run(args, cwd=REPO, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-800:]
    counted, missing = map(json.loads, done.stdout.splitlines())
    assert counted == {"looks": 5, "seats": {"BENCH-S1": 5, "BENCH-S2": 1}}
    assert missing == {"error": "pose is not available"}


def test_two_filming_days_on_one_date_are_refused(folder, monkeypatch, capsys):
    answers(monkeypatch)
    assert film(1) == 0
    assert film(3) == 1
    assert "today is already filming day 1" in capsys.readouterr().err
    assert not list(folder[0].glob("day3*"))


def test_a_setup_keeps_its_own_seat_map(folder, monkeypatch, capsys):
    answers(monkeypatch)
    assert film(1) == 0
    moved = json.loads(json.dumps(SEATS))
    moved["seats"]["BENCH-S1"][0] = [60, 60]
    (film_day.bench.BENCH_DIR / "seats.json").write_text(json.dumps(moved))
    assert film(1) == 1 and "new --setup number" in capsys.readouterr().err
    assert film(1, setup=2) == 0
    kept = [json.loads(film_day.seats_path(1, n).read_text())["seats"]["BENCH-S1"][0] for n in (1, 2)]
    assert kept == [[40, 40], [60, 60]]


def test_it_asks_once_who_sits_there_and_a_wrong_answer_can_be_corrected(folder, monkeypatch, capsys):
    """check_clips.py must know which chair is empty: there "No person detected" is right."""
    def noted():
        return json.loads(film_day.seats_path(2, 6).read_text())[film_day.EMPTY]

    asked = []
    given = iter(["both", "3", "1", "q", "q", "q", "q"])
    monkeypatch.setattr("builtins.input", lambda text="": asked.append(text) or next(given))
    assert film(2, 6) == 0 and noted() == 1
    assert [t.startswith("Who sits there?") for t in asked] == [True, True, True, False]
    assert "Seat 1 stays empty in this setup. Move its bar and belt for every clip all the same." in capsys.readouterr().out
    assert film(2, 6) == 0 and len(asked) == 5 and noted() == 1  # not asked again
    assert "Seat 1 stays empty" in capsys.readouterr().out
    for option, seat in (("0", None), ("2", 2)):
        assert film_day.main(["film", "--day", "2", "--setup", "6", "--empty", option]) == 0 and noted() == seat
    assert "Seat 2 stays empty" in capsys.readouterr().out
    assert not next(given, None)


def test_stopping_at_the_first_question_starts_no_setup(folder, monkeypatch, capsys):
    answers(monkeypatch, "q")
    assert film(2, 6) == 1 and "Stopped." in capsys.readouterr().out
    assert not film_day.seats_path(2, 6).exists() and folder[1] == []


def test_no_seat_map_means_no_filming(folder, monkeypatch, capsys):
    (film_day.bench.BENCH_DIR / "seats.json").unlink()
    assert film(1) == 1 and "Draw the seats" in capsys.readouterr().err


def test_seats_that_do_not_fit_the_camera_stop_a_setup_before_anything_is_filmed_or_kept(folder, camera, monkeypatch, capsys):
    answers(monkeypatch)
    camera.size = (640, 480)  # the seats were drawn on a 640x360 picture: another camera, or the wrong number
    assert film(1) == 1
    err = capsys.readouterr().err
    assert "Cannot film: the seat map was drawn on a 16:9 picture, but this camera gives a 4:3 picture (640x480)" in err
    assert "start the demo with --reset-seats" in err and "run with --reset-seats first" not in err
    assert folder[1] == [] and not film_day.seats_path(1, 1).exists()  # so setup 1 can still be started properly
    camera.size = (1280, 720)  # the same shape at another size fits
    assert film(1) == 0 and len(folder[1]) == 11


def test_a_setup_that_was_started_is_not_carried_on_with_a_camera_its_seats_do_not_fit(folder, camera, monkeypatch, capsys):
    answers(monkeypatch, "", "", "", "q")
    assert film(1) == 0 and len(folder[1]) == 1
    camera.size = (640, 480)
    answers(monkeypatch)
    assert film(1) == 1 and "Cannot film: the seat map was drawn on" in capsys.readouterr().err
    assert len(folder[1]) == 1


def test_when_the_seats_do_not_fit_it_also_says_that_this_is_not_the_demos_camera(folder, camera, capsys):
    film_day.bench.remember_camera(1)
    camera.size = (640, 480)
    assert film_day.main(["film", "--day", "1", "--setup", "1", "--camera", "0"]) == 1
    err = capsys.readouterr().err
    assert err.index("WARNING: you are filming camera 0, but the demo last used camera 1") < err.index("Cannot film:")


def test_a_camera_that_gives_no_picture_stops_a_setup_with_the_camera_help(folder, camera, capsys):
    camera.size = None
    assert film(1) == 1
    err = capsys.readouterr().err
    assert "Could not get a picture from camera 0" in err and "Is the demo still running?" in err
    assert folder[1] == [] and not film_day.seats_path(1, 1).exists()


def test_the_other_refusals_come_before_the_camera_is_opened(folder, camera, capsys):
    (film_day.bench.BENCH_DIR / "seats.json").unlink()
    assert film(1) == 1 and camera.asked == []


def test_it_films_the_camera_the_demo_last_used_and_says_which_camera_and_seats(folder, camera, monkeypatch, capsys):
    film_day.bench.remember_camera(2)
    answers(monkeypatch, "", "", "", "q")
    assert film(1) == 0
    said = capsys.readouterr()
    assert camera.asked == [2] and camera.commands[0][1:] == ["--seconds", "20", "--camera", "2", "--setup-clip", "640x360"]
    assert "Filming camera 2, picture 640x360." in said.out
    assert f"Seats: {film_day.bench.BENCH_DIR / 'seats.json'}, drawn " in said.out and "WARNING" not in said.err
    answers(monkeypatch, "q")
    assert film_day.main(["film", "--day", "1", "--setup", "1", "--camera", "1"]) == 0 and camera.asked == [2, 1]
    assert "WARNING: you are filming camera 1, but the demo last used camera 2" in capsys.readouterr().err


def test_seats_that_were_not_drawn_today_are_pointed_out_before_the_first_clip(folder, monkeypatch, capsys):
    drawn = time.time() - 3 * 86400
    os.utime(film_day.bench.BENCH_DIR / "seats.json", (drawn, drawn))
    answers(monkeypatch, "", "q")
    assert film(1) == 0
    err = capsys.readouterr().err
    assert "WARNING: these seats were not drawn today" in err and "use a new --setup number" in err


def test_one_clip_filmed_with_record_py_does_not_block_the_days_import(folder, monkeypatch, capsys):
    answers(monkeypatch)
    film(1)
    clip(folder[0] / "day1_setup07_bar-down_belt-off.mp4")  # record.py's own example name: no seat map for setup 7
    capsys.readouterr()
    commands = film_day.import_commands(1, "c1", "mock-seat")
    assert sorted(Path(c[2]).name for c in commands) == sorted(f"day1_setup01_{shot}.mp4" for shot in film_day.SHOTS)
    out = capsys.readouterr().out
    assert "Skipped day1_setup07_bar-down_belt-off.mp4: day1_setup07_seats.json is not next to it." in out
    assert "If film_day.py filmed this setup, copy that file from where the clip came from." in out
    assert "If record.py filmed the clip, import it by hand." in out and "damaged" not in out


def test_a_recording_that_was_cut_off_is_not_imported_and_does_not_block_the_rest(folder, monkeypatch, capsys):
    """Pressing Ctrl+C twice while filming can leave "....part.mp4" behind. No label tool can open such a clip."""
    answers(monkeypatch)
    film(1)
    clip(folder[0] / "day1_setup01_bar-up_belt-off.part.mp4")
    capsys.readouterr()
    commands = film_day.import_commands(1, "c1", "mock-seat")
    assert sorted(Path(c[2]).name for c in commands) == sorted(f"day1_setup01_{shot}.mp4" for shot in film_day.SHOTS)
    out = capsys.readouterr().out
    assert "Skipped day1_setup01_bar-up_belt-off.part.mp4: this recording was cut off. Delete it." in out
    assert "by hand" not in out


def test_a_day_of_only_cut_off_recordings_must_be_filmed_again(folder, monkeypatch, capsys):
    """Before, it said "Delete it" and then "Import them by hand" about the same files."""
    clip(folder[0] / "day1_setup01_bar-up_belt-off.part.mp4")
    clip(folder[0] / "day1_setup01_phone.part.mp4")
    monkeypatch.setattr(film_day.subprocess, "run", lambda *a, **k: pytest.fail("must not import"))
    assert film_day.main(["import", "--day", "1", "--consent-ref", "c1"]) == 1
    said = capsys.readouterr()
    assert said.err == (
        "Cannot import: every recording of day 1 was cut off (day1_setup01_bar-up_belt-off.part.mp4, "
        "day1_setup01_phone.part.mp4). Delete them and film again.\n"
    )
    assert said.out == ""


def test_a_day_of_only_record_py_clips_says_so_instead_of_importing_nothing(folder, monkeypatch, capsys):
    clip(folder[0] / "day1_setup07_bar-down_belt-off.mp4")
    clip(folder[0] / "day1_setup01_bar-up.mp4")
    monkeypatch.setattr(film_day.subprocess, "run", lambda *a, **k: pytest.fail("must not import"))
    assert film_day.main(["import", "--day", "1", "--consent-ref", "c1"]) == 1
    said = capsys.readouterr()
    assert "no clip of day 1 has a seat map of film_day.py" in said.err and "docs/OWN_FOOTAGE.md" in said.err
    assert "If film_day.py filmed that day, also copy the ..._seats.json files." in said.err
    assert said.out.count("Skipped ") == 2 and "Imported" not in said.out
    assert (film_day.bench.REPO / "docs" / "OWN_FOOTAGE.md").is_file()


def test_the_import_of_a_day_stops_at_the_first_clip_that_fails(folder, monkeypatch, capfd):
    """Going on would end with "Imported 11 clips" although one is missing in the lists."""
    answers(monkeypatch)
    film(1)
    ran = []

    def third_one_fails(command, **_):
        ran.append(Path(command[2]).name)
        return SimpleNamespace(returncode=int(len(ran) == 3), stderr=b"the video is damaged\n" if len(ran) == 3 else b"")

    monkeypatch.setattr(film_day.subprocess, "run", third_one_fails)
    capfd.readouterr()
    assert film_day.main(["import", "--day", "1", "--consent-ref", "c1"]) == 1
    said = capfd.readouterr()
    assert len(ran) == 3 and ran[-1] in said.out
    assert "the video is damaged" in said.err and "run the same command again" in said.err
    assert "Imported" not in said.out and "Hand pictures" not in said.out


def by_hand(setup: int) -> None:
    """The seat map of this setup as training/label_tool/seats.html saves it: without a filming date."""
    path = film_day.seats_path(1, setup)
    note = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({k: note[k] for k in ("width", "height", "seats")}), encoding="utf-8")


def test_clips_with_a_seat_map_drawn_by_hand_are_left_to_import_by_hand(folder, monkeypatch, capsys):
    """Filmed with a phone in an emergency. It said "damaged. Film that setup again", and imported nothing of the day."""
    answers(monkeypatch)
    film(1)
    film(1, setup=2)
    by_hand(1)
    capsys.readouterr()
    commands = film_day.import_commands(1, "c1", "mock-seat")
    assert sorted(Path(c[2]).name for c in commands) == sorted(f"day1_setup02_{shot}.mp4" for shot in film_day.SHOTS)
    out = capsys.readouterr().out
    assert out.count("day1_setup01_seats.json has no filming date, so film_day.py did not make it.") == len(film_day.SHOTS)
    assert "Import the clip by hand (docs/OWN_FOOTAGE.md)." in out and "damaged" not in out

    by_hand(2)
    monkeypatch.setattr(film_day.subprocess, "run", lambda *a, **k: pytest.fail("must not import"))
    assert film_day.main(["import", "--day", "1", "--consent-ref", "c1"]) == 1
    assert "no clip of day 1 has a seat map of film_day.py" in capsys.readouterr().err


def test_filming_stops_at_a_seat_map_without_a_date_and_says_what_to_do(folder, monkeypatch, capsys):
    """Nobody can tell whether those clips are from today too, and one real day in two splits spoils the test."""
    answers(monkeypatch)
    film(1)
    by_hand(1)
    capsys.readouterr()
    for day, setup in ((2, 1), (1, 1)):
        assert film_day.main(["film", "--day", str(day), "--setup", str(setup)]) == 1
        said = capsys.readouterr().err
        assert "day1_setup01_seats.json has no filming date, so film_day.py did not make it. Move it to another folder" in said
        assert "damaged" not in said
    assert not film_day.seats_path(2, 1).exists()


@pytest.mark.parametrize("left", [
    "{}", '{"seats": ', '{"seats": {}, "filmed_on": "2026-12-26"}', '{"seats": {"S1": [[0, 0]]}, "filmed_on": "yesterday"}'
])  # fmt: skip
def test_import_refuses_before_it_starts_when_a_seat_map_is_damaged(folder, monkeypatch, capsys, left):
    answers(monkeypatch)
    film(1)
    film_day.seats_path(1, 1).write_text(left, encoding="utf-8")
    monkeypatch.setattr(film_day.subprocess, "run", lambda *a, **k: pytest.fail("must not import"))
    assert film_day.main(["import", "--day", "1", "--consent-ref", "c1"]) == 1
    assert "damaged" in capsys.readouterr().err


def test_clips_match_the_printed_filming_guide():
    """The guide's clips come first, in the guide's order. The two covered clips may be missing from the guide, but once
    it lists them they must have the same names."""
    guide = REPO / "docs" / "FILMING.md"
    if not guide.is_file():
        pytest.skip("docs/FILMING.md is not merged yet")
    listed = re.findall(r"^\| \d+ \| `([a-z_-]+)` \|", guide.read_text(encoding="utf-8"), re.M)
    assert len(listed) >= 9
    assert listed == list(film_day.SHOTS)[: len(listed)]


def test_the_belt_is_hidden_in_two_clips_and_those_never_suggest_buckled_or_closed_under_a_cover():
    """Without pictures of a belt nobody can see, nobody knows what the AI says then. Their labels say "cannot see",
    never a guess about what is under the jacket."""
    assert list(film_day.SHOTS)[9:] == ["bar-down_belt-covered", "lap-covered"]
    labels = {}
    for shot in film_day.SHOTS:
        m = film_day.CLIP.fullmatch(f"day3_setup07_{shot}")
        assert m, shot  # a clip the tool films but cannot import would be lost work
        labels[shot] = film_day.suggestion(m)
    assert labels["bar-down_belt-covered"] == ["--state", "CLOSED_UNVERIFIED", "--belt-state", "no_belt_visible"]
    assert labels["lap-covered"] == ["--state", "no_restraint_visible", "--belt-state", "no_belt_visible"]
    assert labels["phone"] == labels["no-phone"] == labels["mixed"] == []  # a person labels these by hand
    hidden = [shot for shot, given in labels.items() if "no_belt_visible" in given]
    assert len(hidden) == 2 and all("BUCKLED" not in labels[shot] for shot in hidden)


def test_more_pictures_later_keep_the_labels_a_person_confirmed(folder, monkeypatch, tmp_path):
    """--every 4 first, then --every 1, with Ryan's real import tool on a 9-second clip."""
    answers(monkeypatch, "", "", "", "q")
    film(1)
    clip(folder[0] / "day1_setup01_bar-up_belt-off.mp4", frames=90)
    copy = tmp_path / "repo"
    shutil.copytree(REPO / "training" / "data", copy / "training" / "data", ignore=shutil.ignore_patterns("*.jsonl", "__pycache__"))
    shutil.copytree(REPO / "backend" / "app", copy / "backend" / "app", ignore=shutil.ignore_patterns("__pycache__"))
    manifest = copy / "training" / "data" / "belt_manifest.jsonl"
    no_phone = "--no-phone" in (REPO / "training" / "data" / "import_footage.py").read_text(encoding="utf-8")

    def run(every):
        (c,) = film_day.import_commands(1, "c1", "mock-seat", no_phone=no_phone, every=every)
        c[1] = str(copy / "training" / "data" / "import_footage.py")
        done = subprocess.run(c, cwd=copy, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-800:]
        return {r["id"]: r for r in map(json.loads, manifest.read_text().splitlines())}

    few = run(4)
    assert len(few) == 3 * 2  # seconds 0, 4 and 8, two seats
    for r in few.values():
        r.update(label="BUCKLED", label_source="human")  # a person corrected the suggestion
    manifest.write_text("".join(json.dumps(r) + "\n" for r in few.values()))
    many = run(1)
    assert len(many) == 9 * 2 and set(few) <= set(many)
    assert all(many[i]["label"] == "BUCKLED" and many[i]["label_source"] == "human" for i in few)


@pytest.mark.parametrize("day, asked, seconds", [(1, [], 4), (2, [], 4), (3, [], 2), (3, ["--every", "1"], 1), (3, ["--every", "4"], 4)])
def test_the_final_test_takes_more_pictures_without_being_told(folder, monkeypatch, capfd, day, asked, seconds):
    """A forgotten --every 2 halves the pictures of the test day, and nobody can film that day again."""
    answers(monkeypatch)
    film(day)
    ran = []

    def run(command, **_):
        ran.append(command)
        return film_day.subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(film_day.subprocess, "run", run)
    assert film_day.main(["import", "--day", str(day), "--no-phone", *asked]) == 0
    assert len(ran) == len(film_day.SHOTS)
    assert {float(command[command.index("--fps") + 1]) for command in ran} == {1 / seconds}
    assert ("every second." if seconds == 1 else f"every {seconds} seconds.") in capfd.readouterr().out


def test_every_clip_gets_the_consent_number_of_its_own_date(folder, monkeypatch, capsys):
    """Task 11 says to film more on a new day when the test day is not ready yet. Importing day 3 again with the new
    number also put it on the pictures of the first date, without a word."""
    answers(monkeypatch)
    film(3)
    film(3, setup=2)
    path = film_day.seats_path(3, 1)
    first, today = "2026-11-30", json.loads(path.read_text(encoding="utf-8"))["filmed_on"]
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "filmed_on": first}), encoding="utf-8")

    def told(commands):
        return {(c[c.index("--day") + 1], c[c.index("--consent-ref") + 1]) for c in commands}

    commands = film_day.import_commands(3, None, "mock-seat")
    assert len(commands) == 22 and told(commands) == {(first, f"consent-{first}"), (today, f"consent-{today}")}
    ran = []
    monkeypatch.setattr(film_day.subprocess, "run", lambda c, **k: ran.append(c) or SimpleNamespace(returncode=0, stderr=b""))
    assert film_day.main(["import", "--day", "3"]) == 0 and told(ran) == told(commands)

    ran.clear()
    capsys.readouterr()
    assert film_day.main(["import", "--day", "3", "--consent-ref", f"consent-{today}"]) == 1 and not ran
    err = capsys.readouterr().err
    assert f"the clips of day 3 are from 2 dates ({first}, {today})" in err and "Leave --consent-ref out" in err

    path.unlink()  # one date left: a number of your own is fine
    assert told(film_day.import_commands(3, "consent-7", "mock-seat")) == {(today, "consent-7")}


def day_with_hands(monkeypatch, tmp_path, rows, empty=None):
    """Imports a filmed day with a pretend import tool that leaves these hand pictures: (clip, seat, how many)."""
    answers(monkeypatch, "" if empty is None else str(empty))
    film(1)
    monkeypatch.setattr(film_day.bench, "REPO", tmp_path / "repo")
    listed = tmp_path / "repo" / "training" / "data" / "phone_manifest.jsonl"
    listed.parent.mkdir(parents=True)
    lines = ['{"id": "a public picture"}', ""]
    for shot, seat, n in rows:
        mp4 = film_day.record.FOLDER / f"day1_setup01_{shot}.mp4"
        lines += [json.dumps({"clip_id": hashlib.sha256(mp4.read_bytes()).hexdigest()[:10], "seat_id": seat})] * n
    listed.write_text("\n".join(lines), encoding="utf-8")
    noise = b"WARNING: [model_load.cc:462] Sparsity tensors may not yet be fully supported.\nWARNING: seats are small\n"
    monkeypatch.setattr(film_day.subprocess, "run", lambda c, **k: SimpleNamespace(returncode=0, stderr=noise))


ALL_HANDS = [(shot, seat, 3) for shot in ("phone", "no-phone") for seat in ("BENCH-S1", "BENCH-S2")]


def test_the_import_counts_the_hand_pictures_and_hides_only_the_chatter(folder, monkeypatch, tmp_path, capsys):
    day_with_hands(monkeypatch, tmp_path, [*ALL_HANDS, ("mixed", "BENCH-S1", 2)])
    assert film_day.main(["import", "--day", "1"]) == 0
    said = capsys.readouterr()
    assert "Hand pictures for the phone model: 14." in said.out and "WARNING" not in said.out
    assert "Sparsity" not in said.err and said.err.count("seats are small") == 11  # what a person must read stays


def test_a_phone_clip_without_hands_is_named_with_its_seat(folder, monkeypatch, tmp_path, capsys):
    """The import said "Imported 24 clips" when the phone clips had given nothing: a lost filming day."""
    day_with_hands(monkeypatch, tmp_path, [r for r in ALL_HANDS if r[:2] != ("phone", "BENCH-S2")])
    assert film_day.main(["import", "--day", "1"]) == 0
    out = capsys.readouterr().out
    assert "Hand pictures for the phone model: 9." in out and "new --setup number" in out
    assert re.findall(r"^  (.*)$", out.split("WARNING")[1], re.M) == ["day1_setup01_phone.mp4, seat 2"]


def test_the_import_names_the_chair_as_the_demo_does_too(folder, monkeypatch, tmp_path, capsys):
    day_with_hands(monkeypatch, tmp_path, [r for r in ALL_HANDS if r[:2] != ("phone", "BENCH-S2")])
    note = film_day.seats_path(1, 1)
    old = json.loads(note.read_text(encoding="utf-8"))
    note.write_text(json.dumps({**old, "seats": dict(reversed(old["seats"].items()))}), encoding="utf-8")
    assert film_day.main(["import", "--day", "1"]) == 0
    assert "day1_setup01_phone.mp4, seat 2" in capsys.readouterr().out


def test_no_hands_at_all_points_to_a_missing_pose_model_first(folder, monkeypatch, tmp_path, capsys):
    day_with_hands(monkeypatch, tmp_path, [])
    assert film_day.main(["import", "--day", "1"]) == 0
    out = capsys.readouterr().out
    assert "model: 0." in out and "install pose first" in out and "new --setup number" not in out
    assert out.count("phone.mp4, seat") == 4
    assert film_day.main(["import", "--day", "1", "--no-phone"]) == 0  # skipped on purpose: nothing to say
    assert "Hand pictures" not in capsys.readouterr().out


def test_an_empty_seat_needs_no_hands(folder, monkeypatch, tmp_path, capsys):
    day_with_hands(monkeypatch, tmp_path, [r for r in ALL_HANDS if r[1] == "BENCH-S1"], empty=2)
    assert film_day.main(["import", "--day", "1"]) == 0
    out = capsys.readouterr().out
    assert "model: 6." in out and "WARNING" not in out


def test_phone_pictures_are_on_unless_switched_off(folder, monkeypatch):
    answers(monkeypatch)
    film(1)
    assert all("--no-phone" not in c for c in film_day.import_commands(1, "c1", "mock-seat"))
    assert all(c[-1] == "--no-phone" for c in film_day.import_commands(1, "c1", "mock-seat", no_phone=True))


def test_labels_and_split_come_from_the_file_name_and_the_real_import_tool_takes_them(folder, monkeypatch, tmp_path):
    """Runs Ryan's import_footage.py for real, on a throwaway copy of its manifests."""
    answers(monkeypatch)
    film(3)
    # Phone pictures need the detector and pose model files, which a test computer may not have.
    importer = (REPO / "training" / "data" / "import_footage.py").read_text(encoding="utf-8")
    commands = film_day.import_commands(3, None, "mock-seat", no_phone="--no-phone" in importer, every=1)
    assert len(commands) == 11
    copy = tmp_path / "repo"
    (copy / "training").mkdir(parents=True)
    shutil.copytree(REPO / "training" / "data", copy / "training" / "data", ignore=shutil.ignore_patterns("*.jsonl", "__pycache__"))
    shutil.copytree(REPO / "backend" / "app", copy / "backend" / "app", ignore=shutil.ignore_patterns("__pycache__"))
    for c in commands:
        c[1] = str(copy / "training" / "data" / "import_footage.py")
        done = subprocess.run(c, cwd=copy, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-800:]
    want = {
        "bar-up_belt-off": ("OPEN", "UNBUCKLED"),
        "bar-halfway_belt-on": ("PARTIAL", "BUCKLED"),
        "bar-down_belt-on": ("CLOSED_UNVERIFIED", "BUCKLED"),
        "bar-down_belt-covered": ("CLOSED_UNVERIFIED", "no_belt_visible"),
        "lap-covered": ("no_restraint_visible", "no_belt_visible"),
    }
    rows = {t: [json.loads(x) for x in (copy / "training" / "data" / f"{t}_manifest.jsonl").read_text().splitlines()]
            for t in ("restraint", "belt")}  # fmt: skip
    assert len(rows["restraint"]) == len(rows["belt"]) == 11 * 2 * 2  # clips x seats x seconds
    assert {r["split"] for t in rows.values() for r in t} == {"test"}
    assert all(r["consent_ref"] == f"consent-{r['capture_day']}" for t in rows.values() for r in t)
    assert {r["label_source"] for t in rows.values() for r in t} == {"staged", None}  # suggestions, not answers
    assert sum(r["label"] is None for r in rows["belt"]) == 3 * 2 * 2  # phone, no-phone and mixed: labelled by hand
    for shot, (state, belt_state) in want.items():
        mp4 = film_day.record.FOLDER / f"day3_setup01_{shot}.mp4"
        clip_id = hashlib.sha256(mp4.read_bytes()).hexdigest()[:10]
        assert {r["label"] for r in rows["restraint"] if r["clip_id"] == clip_id} == {state}
        assert {r["label"] for r in rows["belt"] if r["clip_id"] == clip_id} == {belt_state}
