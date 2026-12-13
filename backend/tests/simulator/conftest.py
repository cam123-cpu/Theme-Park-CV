from __future__ import annotations

from collections.abc import Callable

import pytest

from app.domain.interfaces import SourceFrame
from app.domain.models import ScenarioDefinition
from app.simulator import SimulatorSource, load_scenarios


@pytest.fixture(scope="session")
def scenarios() -> dict[str, ScenarioDefinition]:
    return load_scenarios()


@pytest.fixture
def make_source(ride_config, scenarios) -> Callable[..., SimulatorSource]:
    def _make(scenario_id: str = "all_clear", seed: int | None = None) -> SimulatorSource:
        return SimulatorSource(ride_config, scenario_id, seed=seed, scenarios=scenarios)

    return _make


def run_until(src: SimulatorSource, t: float) -> SourceFrame:
    frame = src.last_frame or src.step()
    while src.world.t < t - 1e-6:
        frame = src.step()
    return frame
