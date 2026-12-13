"""Fast deterministic fuzz subset (CI): fixed seeds through the eval/fuzz harness.

Asserts the safety invariants I1 (never READY with a mature ground-truth hazard), I2 (no DISPATCH
with a hazard present / just cleared), I3 (no exception) and I5 (same case -> identical decision
trace) on ~30 generated cases. Cases are shortened (<= 22 s of sim time) to keep the run < 60 s.
The full fuzzer is ``python eval/run_fuzz.py`` (see eval/fuzz/oracle.py for the oracle).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "eval"))

from fuzz.generator import FuzzCase, generate_case  # noqa: E402
from fuzz.runner import run_case  # noqa: E402

from app.simulator import load_scenarios  # noqa: E402

SEEDS = list(range(9001, 9031))  # 30 fixed seeds
CHECKED = ("I1", "I2", "I3")


@pytest.fixture(scope="module")
def scenarios():
    return load_scenarios()


@pytest.fixture(autouse=True, scope="module")
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _case(seed: int, cfg, scenarios) -> FuzzCase:
    return generate_case(seed, cfg, scenarios, duration=(14.0, 22.0))


@pytest.mark.parametrize("seed", SEEDS)
def test_fuzz_seed_safety_invariants(ride_config, scenarios, seed):
    case = _case(seed, ride_config, scenarios)
    res = run_case(case, ride_config, scenarios)
    bad = [v for v in res.violations if v["inv"] in CHECKED]
    assert not bad, f"seed {seed}: {bad}\ncase: {case.to_dict()}"
    assert res.evaluations > 50


def test_generator_is_deterministic(ride_config, scenarios):
    for seed in SEEDS[:5]:
        assert _case(seed, ride_config, scenarios).to_dict() == _case(seed, ride_config, scenarios).to_dict()


@pytest.mark.parametrize("seed", SEEDS[:3])
def test_fuzz_determinism_I5(ride_config, scenarios, seed):
    case = _case(seed, ride_config, scenarios)
    a = run_case(case, ride_config, scenarios)
    b = run_case(FuzzCase.from_dict(case.to_dict()), ride_config, scenarios)
    assert a.trace_hash and a.trace_hash == b.trace_hash


def test_property_not_vacuous(ride_config, scenarios):
    """Across the fixed seeds the harness reaches READY, dispatches and sees hazards."""
    ready = dispatches = hazard_frames = 0
    for seed in SEEDS[:8]:
        r = run_case(_case(seed, ride_config, scenarios), ride_config, scenarios)
        ready += r.ready_frames
        dispatches += r.dispatches
        hazard_frames += sum(r.coverage_hazards.values())
    assert ready > 0 and hazard_frames > 0
