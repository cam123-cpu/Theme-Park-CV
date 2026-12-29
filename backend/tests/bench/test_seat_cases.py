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
    "corners": "that is not a seat map",
    "count": "the bench needs exactly 2",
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
    assert f"export const MAX_SEAT_CORNERS = {bench.MAX_SEAT_CORNERS};" in rules
    bench_camera = next(c for c in TEMPLATE["cameras"] if c["camera_id"] == bench.CAMERA_ID)
    assert f"export const BENCH_SEATS = {len(bench_camera['seat_regions'])};" in rules
    assert f'export const BENCH_CAMERA = "{bench.CAMERA_ID}";' in rules


def test_a_seat_exactly_on_the_size_limit_is_judged_the_same_on_every_python():
    """Python 3.12 made sum() more exact than adding one number after the other, which is how the editor adds. On
    such a seat the two would land on different sides of the limit, so the launcher adds as the editor does."""
    on_the_limit = [(566.4, 56.6), (566.4, 380.6), (558.4, 380.6), (558.4, 56.6)]
    terms = [
        on_the_limit[i - 1][0] * on_the_limit[i][1] - on_the_limit[i][0] * on_the_limit[i - 1][1]
        for i in range(4)
    ]
    one_by_one = 0.0
    for term in terms:
        one_by_one += term
    assert (
        abs(one_by_one) / 2 == bench.MIN_SEAT_SHARE * 960 * 540
    )  # exactly on the limit: this is what the editor gets
    bench.check_shape(on_the_limit, 960.0, 540.0)  # taken
    just_under = [(566.4, 56.6), (566.4, 380.5), (558.4, 380.5), (558.4, 56.6)]
    with pytest.raises(ValueError, match="a seat is too small"):
        bench.check_shape(just_under, 960.0, 540.0)
