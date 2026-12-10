import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from fakes import FakeEmbedder, FakeTurbopuffer, unit
from research.api import create_app
from research.config import Settings
from research.store import Store

TOKEN = "test-token-not-a-secret"


@pytest.fixture
def client():
    settings = Settings(api_token=SecretStr(TOKEN))
    app = create_app(settings, Store(FakeTurbopuffer(), FakeEmbedder(default=4)))
    with TestClient(app) as c:
        yield c


def auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


def test_health_is_open(client):
    assert client.get("/healthz").json()["corpora"]["quantum"] == "quantum-compute"


def test_requires_token(client):
    assert client.post("/search", json={"corpus": "quantum", "query": "x"}).status_code == 401
    bad = {"Authorization": "Bearer nope"}
    assert client.post("/search", json={"corpus": "quantum", "query": "x"}, headers=bad).status_code == 401


def test_add_get_search_roundtrip(client):
    body = {
        "corpus": "quantum",
        "source_key": "arxiv:2401.00001",
        "shelf": "quantum-computing",
        "rows": [{"id": "arxiv:2401.00001#0", "modality": "chunk", "vector": unit(4),
                  "title": "Surface codes", "text": "logical qubit error rates", "page": 1}],
    }
    r = client.post("/items", json=body, headers=auth())
    assert r.status_code == 200, r.text
    assert r.json() == {"corpus": "quantum", "namespace": "quantum-compute",
                        "ids": ["arxiv:2401.00001#0"], "batches": 1}

    r = client.get("/items/arxiv:2401.00001#0", params={"corpus": "quantum"}, headers=auth())
    assert r.status_code == 404  # '#' starts a URL fragment; clients must percent-encode it
    r = client.get("/items/arxiv:2401.00001%230", params={"corpus": "quantum"}, headers=auth())
    assert r.status_code == 200 and r.json()["attributes"]["shelf"] == "quantum-computing"

    r = client.post("/search", json={"corpus": "quantum", "query": "logical qubit"}, headers=auth())
    assert r.status_code == 200
    assert r.json()["hits"][0]["id"] == "arxiv:2401.00001#0"


def test_unknown_corpus_rejected(client):
    r = client.post("/search", json={"corpus": "time-travel", "query": "x"}, headers=auth())
    assert r.status_code == 422


def test_warm(client):
    r = client.post("/warm", json={}, headers=auth())
    assert set(r.json()["namespaces"]) == {"negative-energy", "quantum-compute", "energy-grid", "world-models",
                                           "agent-memory"}


def test_missing_token_config_is_503():
    app = create_app(Settings(), Store(FakeTurbopuffer()))
    with TestClient(app) as c:
        assert c.post("/search", json={"corpus": "quantum", "query": "x"}).status_code == 503
