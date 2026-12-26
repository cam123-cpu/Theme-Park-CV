import os

import pytest

from app.config import load_ride_config


@pytest.fixture(autouse=True)
def _settings_are_put_back():
    """GitHub runs all tests in one process, so a CTD_ setting that one test leaves behind breaks others, far from the
    cause. Set them with monkeypatch.setenv. (monkeypatch.delenv puts nothing back when the setting was not there.)"""
    before = {k: v for k, v in os.environ.items() if k.startswith("CTD_")}
    yield
    after = {k: v for k, v in os.environ.items() if k.startswith("CTD_")}
    for k in after.keys() - before.keys():
        del os.environ[k]
    os.environ.update(before)
    assert after == before, "this test left a CTD_ setting changed"


@pytest.fixture(scope="session")
def loaded_config():
    return load_ride_config()


@pytest.fixture(scope="session")
def ride_config(loaded_config):
    return loaded_config.config
