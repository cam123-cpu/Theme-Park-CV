from __future__ import annotations

import os

import pytest

os.environ.setdefault("CTD_DB_PATH", ":memory:")
os.environ.setdefault("CTD_AUTOSTART", "0")

from app.runtime.clock import ManualClock  # noqa: E402
from app.runtime.run_manager import RunManager  # noqa: E402
from app.storage.db import Database  # noqa: E402
from tests.api.fakes import FakeFactory  # noqa: E402


@pytest.fixture
def db():
    d = Database(":memory:")
    yield d
    d.close()


@pytest.fixture
def factory():
    return FakeFactory()


@pytest.fixture
def manager(loaded_config, db, factory):
    return RunManager(
        loaded_config,
        db,
        factory=factory,
        clock_factory=lambda speed: ManualClock(start=1000.0, speed=speed),
        loop_enabled=False,
    )
