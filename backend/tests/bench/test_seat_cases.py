"""The seat editor in the app and the launcher must agree on which seat maps are fine: otherwise the editor offers a
download that scripts/bench.py refuses a minute later. The same cases are checked against the editor's rules by
frontend/src/components/livecv/seats.cases.test.ts."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("ctd_bench_seat_cases", REPO / "scripts" / "bench.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

EDITOR = REPO / "frontend" / "src" / "components" / "livecv"
CASES = json.loads((EDITOR / "seats.cases.json").read_text(encoding="utf-8"))["cases"]
TEMPLATE = yaml.safe_load(bench.TEMPLATE.read_text(encoding="utf-8"))
SAYS = {
    "outside": "a seat is outside the picture",
    "cross": "the sides of a seat cross each other",
    "small": "a seat is too small",
    "overlap": "two seats cover the same place",
}


def test_there_are_cases_of_every_kind():
    assert {case["problem"] for case in CASES} == {None, *SAYS} and len(CASES) >= 15


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_the_launcher_judges_a_seat_map_as_the_editor_does(case):
    size = case["width"], case["height"]
    seat_map = {"width": size[0], "height": size[1], "seats": case["seats"]}
    if case["problem"] is None:
        assert bench.build_config(TEMPLATE, *size, seat_map)
    else:
        with pytest.raises(ValueError, match=re.escape(SAYS[case["problem"]])):
            bench.build_config(TEMPLATE, *size, seat_map)


def test_both_use_the_same_limits():
    rules = (EDITOR / "calibration.ts").read_text(encoding="utf-8")
    assert f"export const MIN_SEAT_SHARE = {bench.MIN_SEAT_SHARE};" in rules
    assert f"export const MAX_SEAT_OVERLAP = {bench.MAX_SEAT_OVERLAP};" in rules
