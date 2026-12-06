import pytest
from fastapi.testclient import TestClient

from rntn_sentiment.api.app import create_app
from rntn_sentiment.model.numpy_rntn import NumpyRNTN, RNTNWeights
from rntn_sentiment.parsing.simple import SimpleParser
from rntn_sentiment.service import SentimentService


@pytest.fixture
def client(tiny_weights: RNTNWeights) -> TestClient:
    service = SentimentService(NumpyRNTN(tiny_weights), SimpleParser())
    return TestClient(create_app(service))


def test_health(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["parser"] == "simple"


def test_predict(client: TestClient) -> None:
    r = client.post("/api/predict", json={"text": "a good movie, not a bad movie"})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["label"] <= 4
    assert abs(sum(body["probabilities"]) - 1) < 1e-3
    assert body["tree"]["text"] == "a good movie , not a bad movie"
    assert body["unknown_tokens"] == [","]

    def count(node: dict) -> int:  # type: ignore[type-arg]
        return 1 + sum(count(c) for c in node.get("children", []))

    assert count(body["tree"]) == 2 * len(body["tokens"]) - 1


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "x" * 1001}, {}, {"text": "  "}])
def test_predict_rejects_bad_input(client: TestClient, payload: dict) -> None:  # type: ignore[type-arg]
    assert client.post("/api/predict", json=payload).status_code == 422


def test_static_page_and_docs(client: TestClient) -> None:
    assert "Sentiment, phrase by phrase" in client.get("/").text
    assert client.get("/app.js").status_code == 200
    assert client.get("/api/openapi.json").json()["info"]["title"] == "RNTN Sentiment"


def test_lambda_handler_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mangum")
    monkeypatch.setenv("RNTN_PARSER", "simple")
    import importlib

    module = importlib.import_module("rntn_sentiment.api.lambda_handler")
    assert callable(module.handler)
