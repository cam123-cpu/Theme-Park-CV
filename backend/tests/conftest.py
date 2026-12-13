import pytest

from app.config import load_ride_config


@pytest.fixture(scope="session")
def loaded_config():
    return load_ride_config()


@pytest.fixture(scope="session")
def ride_config(loaded_config):
    return loaded_config.config
