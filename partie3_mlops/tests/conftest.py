import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from partie3_mlops.app import app


@pytest.fixture
def payload():
    return json.loads((Path(__file__).parents[1] / "example.json").read_text())


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client
