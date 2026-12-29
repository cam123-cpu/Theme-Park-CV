"""scripts/seen.py: later rounds reuse what the detector and the hand finder saw, and never anything that is out of date."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import seen  # noqa: E402

from app.domain.models import Keypoint  # noqa: E402
from app.vision.detectors import Detection  # noqa: E402

PICTURE = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
NAME = "day2_setup01_bar-up_belt-on"


class Counting:
    name, available = "counting", True

    def __init__(self):
        self.asked = 0

    def detect(self, frame):
        self.asked += 1
        return [Detection("person", 0, 0.1 + 0.2, (1 / 3, 2.0, 3.5, 4.0))]

    def estimate(self, frame, bbox):
        self.asked += 1
        return [Keypoint(name="nose", x=1 / 3, y=2.0, confidence=0.7)]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(seen.bench, "BENCH_DIR", tmp_path)
    return tmp_path / "seen"


def look(real, frame=PICTURE, box=(0.0, 0.0, 2.0, 2.0), better_phones=False):
    """One round over one clip, as check_clips.py does it."""
    memory = seen.Memory(better_phones)
    both = memory.wrap({"detector": real, "pose": real, "belt": "untouched"})
    assert both["belt"] == "untouched" and both["detector"].name == "counting"
    memory.open(NAME)
    answers = both["detector"].detect(frame), both["pose"].estimate(frame, box)
    memory.keep(NAME)
    return answers


def test_the_second_round_asks_nothing_and_gets_exactly_the_same(folder):
    real = Counting()
    first = look(real)
    assert first == (real.detect(PICTURE), real.estimate(PICTURE, None))
    real.asked = 0
    assert look(real) == first and real.asked == 0


def test_one_other_pixel_another_shape_or_another_box_is_looked_at_again(folder):
    real = Counting()
    look(real)
    pixel = PICTURE.copy()
    pixel[0, 0, 0] += 1
    for frame, box, asks in ((pixel, (0.0, 0.0, 2.0, 2.0), 2), (PICTURE.reshape(2, 8, 3), (0.0, 0.0, 2.0, 2.0), 2),
                             (PICTURE, (0.0, 0.0, 2.0, 2.5), 1)):  # fmt: skip
        look(Counting())
        real.asked = 0
        look(real, frame, box)
        assert real.asked == asks


@pytest.mark.parametrize("change", ["app", "unreadable app", "detector", "package", "larger detector"])
def test_after_any_change_everything_is_looked_at_again(folder, monkeypatch, change):
    real = Counting()
    if change == "unreadable app":
        monkeypatch.setattr(seen.bench, "app_fingerprint", lambda: None)
    look(real)
    real.asked = 0
    if change == "app":
        monkeypatch.setattr(seen.bench, "app_fingerprint", lambda: "another app")
    elif change == "detector":
        monkeypatch.setattr(seen.bench, "fingerprint", lambda data: "another file")
    elif change == "package":
        monkeypatch.setattr(seen.metadata, "version", lambda name: "99")
    look(real, better_phones=change == "larger detector")
    assert real.asked == 2


@pytest.mark.parametrize("damage", [b"", b"no gzip", gzip.compress(b"[]"), gzip.compress(b'{"made_by": '), "cut off"])
def test_a_damaged_file_only_costs_time(folder, damage):
    real = Counting()
    first = look(real)
    file = folder / f"{NAME}.json.gz"
    file.write_bytes(file.read_bytes()[:-20] if damage == "cut off" else damage)
    real.asked = 0
    assert look(real) == first and real.asked == 2
    real.asked = 0
    assert look(real) == first and real.asked == 0  # and it is repaired


def test_a_full_disk_does_not_stop_the_check(folder, monkeypatch):
    folder.write_text("a file where the folder should be", encoding="utf-8")
    assert len(look(Counting())) == 2


def test_body_points_go_when_the_clip_is_deleted(folder, tmp_path):
    clips = tmp_path / "footage"
    clips.mkdir()
    look(Counting())
    look(Counting(), better_phones=True)
    (clips / f"{NAME}.mp4").touch()
    memory = seen.Memory(False)
    memory.forget_gone(clips)
    assert len(list(folder.iterdir())) == 2
    (clips / f"{NAME}.mp4").unlink()
    memory.forget_gone(clips)
    assert list(folder.iterdir()) == []


def test_the_files_hold_numbers_and_no_pictures(folder):
    look(Counting())
    with gzip.open(folder / f"{NAME}.json.gz", "rt") as f:
        note = json.load(f)
    assert set(note) == {"made_by", "seen"}
    assert sorted(note["seen"].values(), key=str) == [[["nose", 1 / 3, 2.0, 0.7]], [["person", 0, 0.1 + 0.2, [1 / 3, 2.0, 3.5, 4.0]]]]
