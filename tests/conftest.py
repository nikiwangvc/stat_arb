from pathlib import Path

import pytest
import yaml


@pytest.fixture
def config_path():
    return Path(__file__).resolve().parents[1] / "config" / "pairs.yaml"


@pytest.fixture
def config(config_path):
    return yaml.safe_load(config_path.read_text())
