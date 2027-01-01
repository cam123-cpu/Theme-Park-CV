"""The pass counter and shake check, on drawn scenes whose true answer is known."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.ride_watch import NORMAL_PASSES, RideWatch, box_problem, verdict

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ride_watch as tool

W, H, FPS = 320, 180, 30
PASSING, SHAKING, STILL = (0.4, 0.3, 0.2, 0.3), (0.05, 0.68, 0.3, 0.28), (0.65, 0.0, 0.3, 0.26)  # the train drives between them


def _bricks(seed):
    t = cv2.GaussianBlur(np.random.default_rng(seed).random((H + 40, W + 40)).astype(np.float32), (0, 0), 2)
    return 60 + 120 * (t - t.min()) / (t.max() - t.min())


BACK, SUPPORT = _bricks(1), _bricks(2)


def _moved(img, dx, dy):
    return cv2.warpAffine(img, np.float32([[1, 0, dx - 20], [0, 1, dy - 20]]), (W, H), flags=cv2.INTER_CUBIC)


def scene(seconds, trains, shake=0.0, camera=0.0, light=None, cover=None, seed=5):
    """(picture, time) pairs. ``trains``: (start, seconds). The support shakes up and down only while a train is there."""
    rng = np.random.default_rng(seed)
    for i in range(int(seconds * FPS)):
        t = i / FPS
        here = next(((t - a) / d for a, d in trains if a <= t < a + d), None)
        cx, cy = camera * np.sin(2 * np.pi * 3.1 * t), camera * np.cos(2 * np.pi * 2.3 * t)
        f = _moved(BACK, cx, cy)
        part = np.zeros((H, W), np.float32)
        cv2.rectangle(part, (10, 115), (118, 178), 1, -1)
        wave = shake * np.sin(2 * np.pi * 4 * t) if here is not None else 0.0
        f = np.where(part > 0, _moved(SUPPORT, cx, cy + wave), f)
        if here is not None:
            x = int(-60 + here * (W + 60))
            cv2.rectangle(f, (x, 50), (x + 60, 112), 235.0, -1)
        if cover and cover[0] <= t < cover[1]:
            cv2.rectangle(f, (0, 60), (122, H), 20.0 + 40 * (i % 2), -1)
        f = f + (light(t) if light else 0) + rng.normal(0, 2, f.shape)
        yield np.clip(f, 0, 255).astype(np.uint8), t


def run(frames, *boxes):
    w = RideWatch(*(boxes or (PASSING, SHAKING, STILL)))
    passes = [p for g, t in frames if (p := w.add(g, t))]
    return [*passes, *([p] if (p := w.end()) else [])], w


def test_every_train_is_counted_once():
    trains = [(2, 1.5), (5, 1.5), (9, 2.5)]
    passes, _ = run(scene(14, trains))
    assert [p.number for p in passes] == [1, 2, 3]
    # the train comes into the box after about a third of its way, and is out of it after about three quarters
    assert [p.start for p in passes] == pytest.approx([a + 0.37 * d for a, d in trains], abs=0.15)


def test_a_train_that_fills_the_whole_box_is_one_pass():
    boxes = ((0.45, 0.33, 0.1, 0.2),)
    passes, _ = run(scene(8, [(2, 3)]), *boxes)
    assert len(passes) == 1 and passes[0].seconds > 0.5


def test_a_fast_train_counts_and_one_flash_does_not():
    frames = list(scene(8, [(2, 0.5), (5, 0.35)], shake=1))
    assert len(run(frames)[0]) == 2
    flash = list(scene(4, []))
    flash[70][0][40:130, 120:200] = 250
    assert run(flash)[0] == []


@pytest.mark.parametrize("keep", [1, 2, 3, 5])  # 30, 15, 10 and 6 pictures a second
def test_a_slow_camera_still_counts(keep):
    frames = [f for i, f in enumerate(scene(14, [(2, 1.5), (5, 1.5), (9, 2.5)], shake=1)) if i % keep == 0]
    passes, _ = run(frames)
    assert len(passes) == 3
    if keep < 5:
        assert all(p.shake == pytest.approx(0.71, rel=0.3) for p in passes)
    else:  # too few pictures to measure a shake: it says so
        assert all(p.shake is None for p in passes)


@pytest.mark.parametrize("grey", [0, 60, 90, 120, 150, 180])
def test_a_train_about_as_bright_as_the_track_still_counts(grey, monkeypatch):
    draw = cv2.rectangle
    monkeypatch.setattr(cv2, "rectangle", lambda img, p, q, c, th: draw(img, p, q, float(grey) if c == 235.0 else c, th))
    assert len(run(scene(7, [(2, 2)]))[0]) == 1


def test_what_moves_without_a_train_is_taken_off():
    """Wind, or the camera's noise: a support that always moves the same is not a ride that shakes."""
    frames = []
    for i, (g, t) in enumerate(scene(16, [(12, 2)])):
        frames.append((np.where(np.indices((H, W))[0] > 114, np.roll(g, int(round(np.sin(i * 0.9))), 0), g), t))
    (p,), _ = run(frames, PASSING, SHAKING)
    assert p.shake < 0.35  # the movement itself is about 0.6


def test_trains_close_together_do_not_lower_the_number():
    """The ride trembles before the train reaches the box. Taken for noise, it was taken off the next passes."""
    passes, _ = run((g, t) for g, t in scene(33, [(1.2 + 4 * i, 1.5) for i in range(8)], shake=0.8))
    shakes = [p.shake for p in passes]
    assert len(shakes) == 8 and shakes[-1] == pytest.approx(shakes[0], rel=0.12)


def test_a_train_that_ends_with_the_clip_still_counts():
    assert len(run(scene(3.1, [(2, 2)]))[0]) == 1


def test_no_train_means_no_pass_whatever_the_light_and_the_camera_do():
    cloud = run(scene(8, [], light=lambda t: -40 if 3 < t < 5 else 0))[0]
    sunset = run(scene(8, [], light=lambda t: -6 * t))[0]
    wobble = run(scene(8, [], camera=3))[0]
    assert cloud == sunset == wobble == []


@pytest.mark.parametrize("amplitude", [0.5, 1.0, 2.0])
def test_a_known_shake_is_measured(amplitude):
    (p,), _ = run(scene(6, [(2, 2.5)], shake=amplitude))
    assert p.shake == pytest.approx(amplitude / np.sqrt(2), rel=0.25)


def test_a_steady_ride_measures_below_the_noise_limit():
    (p,), _ = run(scene(6, [(2, 2.5)]))
    assert p.shake < 0.2


def test_a_shaking_camera_is_not_a_shaking_ride():
    (with_still,), _ = run(scene(6, [(2, 2.5)], camera=1.5))
    (without,), _ = run(scene(6, [(2, 2.5)], camera=1.5), PASSING, SHAKING)
    assert with_still.shake < 0.3 < 1.0 < without.shake


def test_somebody_in_front_gives_no_number_instead_of_a_wrong_one():
    (p,), _ = run(scene(6, [(2, 2.5)], cover=(2.3, 4.0)))
    assert p.shake is None


def test_a_train_in_front_of_the_measured_place_gives_no_number():
    (p,), _ = run(scene(6, [(2, 2.5)], shake=1), PASSING, (0.05, 0.35, 0.3, 0.45), STILL)
    assert p.shake is None


def test_a_parked_train_is_not_a_pass(monkeypatch):
    monkeypatch.setattr("app.ride_watch.STUCK_S", 3.0)
    frames = [(g, t) for g, t in scene(2, [])]
    parked = frames[-1][0].copy()
    cv2.rectangle(parked, (100, 40), (220, 120), 235, -1)
    frames += [(parked, 2 + i / FPS) for i in range(5 * FPS)]
    passes, w = run(frames)
    assert passes == [] and w.stuck == 1


def test_a_box_that_cannot_work_is_refused():
    flat, good = np.full((H, W), 120, np.uint8), next(scene(0.1, []))[0]
    assert "too plain" in box_problem("shaking", flat, SHAKING)
    assert "too small" in box_problem("still", good, (0.1, 0.1, 0.05, 0.05))
    assert "does not fit" in box_problem("passing", good, (0.9, 0.1, 0.2, 0.2))
    assert RideWatch(PASSING, SHAKING, STILL).problem(good) is None


def test_the_verdict_needs_a_normal_first_and_three_bad_passes_in_a_row():
    normal = [0.5, 0.55, 0.45, 0.5] * (NORMAL_PASSES // 4)
    assert verdict(normal)[0] == "LEARNING"
    assert verdict([*normal, 0.5, 0.5, 0.5])[0] == "AS USUAL"
    assert verdict([*normal, 2.0, 2.0, 0.5])[0] == "AS USUAL"
    assert verdict([*normal, 0.5, 2.0, 2.0])[0] == verdict([*normal, 2.0, 0.5, 2.0])[0] == "CHECKING"
    word, why = verdict([*normal, 0.5, 2.0, 2.0, 2.0])
    assert word == "MORE THAN USUAL" and "inspected" in why
    # slowly more and more: still compared with the first passes, so it cannot creep into normal
    assert verdict([*normal, *np.linspace(0.5, 1.5, 60)])[0] == "MORE THAN USUAL"
    assert verdict([0.02] * 20 + [0.1] * 3)[0] == "AS USUAL"  # five times more, but all of it is camera noise
    assert "safe" not in " ".join(verdict([*normal, 0.5, 0.5, 0.5])).lower()


@pytest.fixture
def clip(tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "FOLDER", tmp_path / "out")
    path = tmp_path / "ride.mp4"
    v = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for g, _ in scene(9, [(2, 2), (6, 2)], shake=1.5):
        v.write(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    v.release()
    return path


def _percent(b):
    return ",".join(f"{100 * v:g}" for v in b)


def test_the_tool_from_the_first_picture_to_the_table(clip, capsys):
    out = tool.FOLDER
    assert tool.main(["coaster", "--clip", str(clip)]) == 0
    assert (out / "coaster.png").is_file() and not (out / "coaster.csv").exists()
    boxes = ["--passing", _percent(PASSING), "--shaking", _percent(SHAKING), "--still", _percent(STILL)]
    assert tool.main(["coaster", "--clip", str(clip), *boxes]) == 0
    assert "Passes counted: 2" in capsys.readouterr().out and not (out / "coaster.png").exists()
    assert tool.main(["coaster", "--clip", str(clip)]) == 0  # remembers the boxes, and goes on in the same table
    rows = list(csv.DictReader((out / "coaster.csv").open()))
    assert len(rows) == 4 and all(0.5 < float(r["shake_px"]) < 1.6 for r in rows)
    assert len(tool.earlier(out / "coaster.csv", "clip", rows[0]["picture"])) == 4
    assert tool.earlier(out / "coaster.csv", "camera", rows[0]["picture"]) == []  # a clip says nothing about what is normal for a webcam
    assert tool.earlier(out / "coaster.csv", "clip", "1920x1080") == []
    with pytest.raises(SystemExit):  # other boxes do not compare with these numbers
        tool.main(["coaster", "--clip", str(clip), "--passing", "10,10,20,20"])
    assert "Use a new name" in capsys.readouterr().err


def test_counting_only_and_bad_input(clip, capsys):
    assert tool.main(["count", "--clip", str(clip), "--passing", _percent(PASSING)]) == 0
    said = capsys.readouterr().out
    assert "Passes counted: 2" in said and "Shake" not in said
    for bad in (["../x", "--clip", str(clip)], ["x", "--clip", "nothing.mp4"], ["x", "--clip", str(clip), "--passing", "90,0,20,20"],
                ["x", "--clip", str(clip), "--shaking", "1,1,20,20"]):  # fmt: skip
        with pytest.raises(SystemExit):
            tool.main(bad)


def test_passes_an_hour():
    assert tool.per_hour([0.0, 120.0], 130) is None
    assert tool.per_hour([0.0, 120.0, 240.0], 300) == pytest.approx(30)
    assert tool.per_hour([0.0, 120.0, 240.0], 3600) is None  # the ride has stopped since
    assert tool.per_hour([0.0, *(10_000 + 60.0 * i for i in range(20))], 11_200) == pytest.approx(60)  # the newest ones count


def test_the_live_screen_gets_news_that_it_can_read(tmp_path):
    from app.api.routes_ride_watch import read_watches

    frames = ((cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), t) for g, t in scene(6, [(2, 2)], shake=1))
    tool.watch(frames, {"passing": PASSING, "shaking": SHAKING, "still": STILL}, tmp_path / "coaster.csv", "camera")
    (w,) = read_watches(tmp_path, tool.time.time())
    assert (w.name, w.passes, w.word, w.running) == ("coaster", 1, "LEARNING", False)
    assert w.shake == pytest.approx(0.71, rel=0.3)


def test_ctrl_c_keeps_the_count(tmp_path, capsys):
    def stopped():
        for g, t in scene(5, [(2, 1)]):
            yield cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), t
        raise KeyboardInterrupt

    assert tool.watch(stopped(), {"passing": PASSING}, tmp_path / "t.csv", "camera") == 1
    assert "Passes counted: 1" in capsys.readouterr().out


def test_a_camera_that_dies_ends_the_watch(monkeypatch, capsys):
    monkeypatch.setattr(tool, "LOST_S", 0.2)

    class Dead:
        def read(self):
            return False, None

    assert list(tool.camera_pictures(Dead())) == []
    assert "stopped sending" in capsys.readouterr().out


def _wandering(frames, path):
    """The same scene, filmed by a camera whose view moves by ``path(t)`` pixels."""
    for g, t in frames:
        dx, dy = path(t)
        yield cv2.warpAffine(g, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REFLECT), t


def test_the_count_follows_a_view_that_wanders_slowly():
    """16 pixels is half of a small box: without following, the box would show another piece of the world."""
    trains = [(3, 1.5), (9, 1.5), (15, 1.5)]
    passes, w = run(_wandering(scene(18, trains), lambda t: (min(16.0, t), -0.5 * min(16.0, t))), PASSING)
    assert [round(p.start) for p in passes] == [4, 10, 16]
    assert w.unsure == 0 and w.wandered > 0.03


def test_a_jerk_of_the_camera_is_no_train():
    """Nothing passes. The camera is pushed 30 pixels aside and comes back."""
    passes, _ = run(_wandering(scene(8, []), lambda t: (30.0, 12.0) if 3 <= t < 4.5 else (0.0, 0.0)), PASSING)
    assert passes == []


def test_a_pass_during_a_jerk_is_not_sure():
    passes, w = run(_wandering(scene(8, [(3, 1.5)]), lambda t: (25 * np.sin(2 * np.pi * 1.5 * (t - 3)), 0) if 3 <= t < 4.5 else (0, 0)), PASSING)
    assert passes == [] and w.unsure >= 1


@pytest.mark.parametrize("size", [(200, 150), (320, 180)])
def test_a_huge_train_in_front_of_a_still_camera_counts(size):
    """It hides most of the view or all of it. That must not look like a camera that moves."""
    rng = np.random.default_rng(8)
    skin = 255 * (cv2.resize(rng.random((12, 20)).astype(np.float32), size) > 0.5)

    def frames():
        for g, t in scene(9, []):
            f = g.astype(np.float32)
            for start in (2, 6):
                x = int(-size[0] + (t - start) / 1.5 * (W + size[0]))
                if start <= t < start + 1.5:
                    a, b = max(0, x), min(W, x + size[0])
                    f[: size[1], a:b] = skin[:, a - x : b - x]
            yield f.astype(np.uint8), t

    passes, w = run(frames(), PASSING)
    assert len(passes) == 2 and w.unsure == 0


def test_the_tool_says_when_it_was_not_sure(tmp_path, capsys):
    shaky = _wandering(scene(8, [(3, 1.5)]), lambda t: (25 * np.sin(2 * np.pi * 1.5 * (t - 3)), 0) if 3 <= t < 4.5 else (0, 0))
    pictures = ((cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), t) for g, t in shaky)
    assert tool.watch(pictures, {"passing": PASSING}, tmp_path / "x.csv", "clip") == 0
    out = capsys.readouterr().out
    assert "the camera itself jerked. Not counted." in out and "Not sure" in out
    assert json.loads((tmp_path / "x.live.json").read_text())["unsure"] >= 1


def _turned(frames, start, end, dx=62):
    """The camera points elsewhere for a while. What comes into view is new to it."""
    other = _bricks(11)
    for g, t in frames:
        if start <= t < end:
            new = other[:H, :W].astype(np.uint8)
            new[:, : W - dx] = g[:, dx:]
            g = new
        yield g, t


def test_a_camera_that_turned_away_says_so_and_counts_again_later(tmp_path, capsys):
    """The box at the left edge leaves the picture, and a train passes there meanwhile. It must not stay silent."""
    left = (0.02, 0.3, 0.14, 0.3)
    frames = list(_turned(scene(20, [(3, 1.5), (9, 1.5), (15, 1.5)]), 7, 13))
    passes, w = run(frames, left)
    assert [round(p.start) for p in passes] == [3, 15] and not w.lost
    pictures = [(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), t) for g, t in frames if t < 12]
    tool.watch(iter(pictures), {"passing": left}, tmp_path / "x.csv", "clip")
    assert "NOTHING IS COUNTED" in capsys.readouterr().out
    assert json.loads((tmp_path / "x.live.json").read_text())["lost"] is True


def test_a_box_that_is_half_in_the_picture_is_still_watched():
    passes, w = run(_turned(scene(12, [(3, 1.5), (9, 1.5)]), 7, 99, dx=20), (0.02, 0.3, 0.14, 0.3))
    assert not w.lost and len(passes) == 2


def test_a_camera_that_points_somewhere_else_never_counts_there():
    """Nothing of the old view is left, for more than the minute after which a parked train is forgotten."""
    rng = np.random.default_rng(3)
    elsewhere = _bricks(12)[:H, :W]

    def frames():
        for i in range(100 * 10):
            t = i / 10
            g = (elsewhere if 5 <= t < 90 else BACK[20 : H + 20, 20 : W + 20]).copy()
            if 80 <= t < 81.5 or 94 <= t < 95.5:  # something passes there, and later a train at the right place
                g[50:112, 120:200] = 235
            yield np.clip(g + rng.normal(0, 2, g.shape), 0, 255).astype(np.uint8), t

    passes, w = run(frames(), PASSING)
    assert [round(p.start) for p in passes] == [94]
    assert not w.lost and w.stuck == 0 and w.unsure == 1


def test_the_dark_or_a_bright_sun_is_not_another_place():
    trains = [(3, 1.5), (18, 1.5), (26, 1.5)]
    passes, w = run(scene(30, trains, light=lambda t: -45 * min(1, max(0, (t - 6) / 8))), PASSING)
    assert len(passes) == 3 and not w.lost


def _parked(frames, slip=0):
    """A train stands in the box from 4 to 9 seconds. The camera slips a little just before."""
    for g, t in frames:
        if 4 <= t < 9:
            g = g.copy()
            cv2.rectangle(g, (100, 50), (220, 112), 235, -1)
        yield cv2.warpAffine(g, np.float32([[1, 0, slip if t > 3.6 else 0], [0, 1, 0]]), (W, H), borderMode=cv2.BORDER_REFLECT), t


@pytest.mark.parametrize(("slip", "boxes"), [(0, (PASSING,)), (0, (PASSING, SHAKING, STILL)), (3, (PASSING, SHAKING, STILL)), (8, (PASSING, SHAKING, STILL)), (12, (PASSING,))])
def test_trains_after_a_parked_one_are_all_counted(slip, boxes, monkeypatch):
    """Found in a review: the parked train became the 'empty track', and the next ones were lost or counted wrong."""
    monkeypatch.setattr("app.ride_watch.STUCK_S", 3.0)
    passes, w = run(_parked(scene(18, [(1.6, 1), (10, 1), (12, 1), (16, 1)]), slip), *boxes)
    assert [round(p.start) for p in passes] == [2, 10, 12, 16] and max(p.seconds for p in passes) < 1
    assert w.stuck == 1 and w.unsure == 1  # the parked one itself is a doubt, not a silence


def test_a_lasting_change_of_the_light_in_the_box_does_not_stop_the_count(monkeypatch):
    monkeypatch.setattr("app.ride_watch.STUCK_S", 3.0)

    def lamp():
        for g, t in scene(16, [(1.6, 1), (10, 1), (13, 1)]):
            f = g.astype(np.float32)
            if t > 4:
                f[54:108, 128:192] *= 0.55
            yield f.astype(np.uint8), t

    passes, w = run(lamp(), PASSING)
    assert [round(p.start) for p in passes] == [2, 10, 13] and w.stuck == 1


def test_few_pictures_or_none_are_never_silent():
    def every(n, trains, seconds=8):
        return (f for i, f in enumerate(scene(seconds, trains)) if i % n == 0)

    passes, w = run(every(5, [(2, 0.35), (4, 0.35), (6, 0.35)]), PASSING)  # six pictures a second
    assert passes == [] and w.unsure == 3 and w.slow
    _, w = run(every(1, [(3, 1.5)]), PASSING)
    assert w.unsure == 0 and not w.slow and w.blind_s == 0
    passes, w = run(((g, t) for g, t in scene(8, [(3, 1.5)]) if not 2.8 < t < 4.8), PASSING)  # the camera hangs while a train passes
    assert passes == [] and w.blind_s == pytest.approx(2, abs=0.1)


def test_the_shake_is_measured_all_day_while_the_shadows_change():
    other = _bricks(21)[:H, :W]

    def day():
        for i, (g, t) in enumerate(scene(150, [(5 + 15 * k, 1.5) for k in range(10)], shake=1.5)):
            if i % 2 == 0:
                yield np.clip(g + (other - 120) * min(1, t / 120), 0, 255).astype(np.uint8), t

    passes, w = run(day())
    assert len(passes) == 10 and all(p.shake is not None for p in passes) and not w.lost


def _colour(frames):
    return ((cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), t) for g, t in frames)


def test_a_table_that_is_open_in_excel_does_not_stop_the_watch(tmp_path, monkeypatch, capsys):
    table, write, locked = tmp_path / "x.csv", tool._add_rows, [True]

    def maybe(path, rows):
        if locked[0]:
            raise PermissionError(13, "in use")
        write(path, rows)

    def frames():
        for f in scene(12, [(2, 1.5), (6, 1.5), (9, 1.5)]):
            locked[0] = f[1] < 8
            yield f

    monkeypatch.setattr(tool, "_add_rows", maybe)
    assert tool.watch(_colour(frames()), {"passing": PASSING}, table, "camera") == 3
    assert [r["pass"] for r in csv.DictReader(table.open())] == ["1", "2", "3"]
    assert capsys.readouterr().out.count("open in Excel") == 1
    assert json.loads((tmp_path / "x.live.json").read_text())["not_saved"] == 0
    locked = [True]
    monkeypatch.setattr(tool, "_add_rows", lambda *_: (_ for _ in ()).throw(OSError(28, "disk full")))
    tool.watch(_colour(scene(5, [(2, 1.5)])), {"passing": PASSING}, tmp_path / "y.csv", "camera")
    assert "1 lines could NOT be saved" in capsys.readouterr().out


def test_a_line_that_was_cut_off_does_not_swallow_the_next_one(tmp_path):
    table = tmp_path / "x.csv"
    table.write_text("when,source,pass,seconds,shake_px\n2027-01-01 10:00:00,camera,1,1.0")
    assert tool.add_rows(table, [["2027-01-01 10:02:00", "camera", 2, "1.00", "", "320x180", "", ""]])
    assert [r["pass"] for r in csv.DictReader(table.open())] == ["1", "2"]


def test_the_word_about_the_shake_never_outlives_the_measurement(tmp_path):
    """23 normal passes are in the table. Then somebody stands in front of the support."""
    table = tmp_path / "x.csv"
    tool.add_rows(table, [["2027-01-01 10:00:00", "camera", i + 1, "1.00", "1.06", f"{W}x{H}", "", ""] for i in range(23)])
    boxes = {"passing": PASSING, "shaking": SHAKING, "still": STILL}
    said = []
    for cover in (None, (3, 9)):
        tool.watch(_colour(scene(9, [(5, 1.5)], shake=1.5, cover=cover)), boxes, table, "camera")
        said.append(json.loads((tmp_path / "x.live.json").read_text())["word"])
    assert said == ["AS USUAL", "NOT MEASURED"]


def test_doubt_goes_into_the_table(tmp_path):
    shaky = _wandering(scene(8, [(3, 1.5)]), lambda t: (25 * np.sin(2 * np.pi * 1.5 * (t - 3)), 0) if 3 <= t < 4.5 else (0, 0))
    gap = ((g, t + 8) for g, t in scene(8, []) if not 3 < t < 6)
    tool.watch(_colour([*shaky, *gap]), {"passing": PASSING}, tmp_path / "x.csv", "camera")
    rows = list(csv.DictReader((tmp_path / "x.csv").open()))
    assert sum(int(r["unsure"] or 0) for r in rows) >= 1 and sum(float(r["not_watched_s"] or 0) for r in rows) == 3
    assert not any(r["pass"] for r in rows)
