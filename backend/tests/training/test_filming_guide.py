"""docs/FILMING.md keeps the parts a stranger needs to film from it (Task 5)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[3] / "docs" / "FILMING.md"
NAME = re.compile(r"day[1-3]_setup(0[1-9]|10)_[a-z0-9-]+(_[a-z0-9-]+)*\.mp4")
SAFE = re.compile(r"[A-Za-z0-9-]{1,40}")  # what import_footage.py accepts for --ride, --camera, --consent-ref


@pytest.fixture(scope="module")
def text():
    return GUIDE.read_text(encoding="utf-8")


def clip_rows(text):
    """The 'File ends with' column of the 11-clip table."""
    block = text.split("## The 11 clips of every setup", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"^\| \d+ \| `([a-z_-]+)` \|", block, re.M)


def test_shot_list_numbers(text):
    for needed in ("3 separate days", "10 setups per day", "20 seconds"):
        assert needed in text
    assert len(clip_rows(text)) == 11
    assert all(f"| {n:02d} |" in text for n in range(1, 11))  # 10 setups listed


def test_every_bar_and_belt_combination_is_filmed(text):
    rows = clip_rows(text)
    for bar in ("up", "halfway", "down"):
        for belt in ("off", "on"):
            assert f"bar-{bar}_belt-{belt}" in rows
    assert {"phone", "no-phone", "mixed"} <= set(rows)
    assert "Why the mixed clips matter" in text


def test_the_hidden_belt_is_filmed_and_never_suggested_as_buckled(text):
    """Without test pictures of a hidden belt the belt gate gives a model no threshold."""
    assert clip_rows(text)[9:] == ["bar-down_belt-covered", "lap-covered"]  # the names scripts/film_day.py uses
    assert "Why the covered clips matter" in text
    assert "| `*_belt-covered` | | `no_belt_visible` |" in text
    assert "| `lap-covered` | `no_restraint_visible` | `no_belt_visible` |" in text
    assert "jacket or hoodie and a bag" in text.split("## Camera position", 1)[0]  # on the checklist


@pytest.mark.parametrize("change", ["clothes", "light", "Hands on the bar", "bag", "empty"])
def test_what_changes_between_setups(text, change):
    assert change in text


def test_every_file_name_follows_the_pattern(text):
    names = re.findall(r"\bday\d\S*?\.mp4", text)
    assert names
    assert all(NAME.fullmatch(n) for n in names), names
    for row in clip_rows(text):
        assert NAME.fullmatch(f"day1_setup01_{row}.mp4")


def test_example_import_uses_ids_the_importer_accepts(text):
    cmd = text.split("training/data/import_footage.py", 1)[1].split("```", 1)[0]
    for flag in ("--ride", "--camera", "--consent-ref"):
        value = re.search(rf"{flag} (\S+)", cmd).group(1)
        assert SAFE.fullmatch(value), (flag, value)
    assert "--start 2 --end 22" in cmd  # wait 2 s, hold 20 s


def test_adults_only_and_safety(text):
    assert "Adults only" in text and "18 or older" in text
    assert "never locked in" in text


def test_camera_drawing_is_there(text):
    assert "SEEN FROM ABOVE" in text and "SEEN FROM THE SIDE" in text


def test_warns_against_a_plain_wall(text):
    checklist = text.split("## Before anyone sits down", 1)[1].split("\n## ", 1)[0]
    assert "No plain wall behind the chairs" in checklist and "covered camera" in checklist
    assert "patterned" in checklist and "before** drawing the seats" in checklist


def test_consent_form_is_a_blank_template(text):
    form = text.split("## Consent form", 1)[1]
    assert "18 or older" in form and "Signature: ____" in form and "Printed name: ____" in form
    assert "consent-____-__-__-__" in form
    assert "Never put a signed form" in form


def test_we_film_with_the_webcam_of_the_demo_and_import_the_whole_day(text):
    """The models must learn from the demo's camera, and the clip check needs film_day.py's names and seat maps."""
    assert "Film with the demo's webcam on Joseph's laptop, not with a phone" in text.split("## Camera position", 1)[0]
    after = text.split("## The same day, after filming", 1)[1].split("\n### ", 1)[0]
    assert "scripts/film_day.py import --day 1 --consent-ref consent-" in after and "_seats.json" in after
    assert "import_footage.py" not in after and "import_footage.py" in text.split("### Emergency only", 1)[1]


def test_the_consent_form_asks_about_the_live_demo(text):
    form = " ".join(text.split("## Consent form", 1)[1].replace("\n>", " ").split())
    for needed in ("Live demo:", "your face can be seen", "backup clip", "not blurred", "deleted after the demo",
                   "[ ] **Yes**", "[ ] **No**"):  # fmt: skip
        assert needed in form
