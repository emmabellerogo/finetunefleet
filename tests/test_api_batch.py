"""POST /predict_batch: all-or-nothing logging."""
from __future__ import annotations

from api.models import ModelRegistry
from shared.schemas import PredictBatchResponse

TEXTS = ["free prize call now", "running late, see you soon", "FREE ringtone txt WIN"]


def test_batch_both_models(client):
    r = client.post("/predict_batch", json={"texts": TEXTS, "models": "both"})
    assert r.status_code == 200, r.text
    body = PredictBatchResponse.model_validate(r.json())
    assert len(body.predictions) == 6
    assert body.fine_tuned.n == 3 and body.zero_shot.n == 3
    assert body.fine_tuned.n_spam == 2
    assert body.fine_tuned.total_latency_ms >= body.fine_tuned.mean_latency_ms
    ids = [p.prediction_id for p in body.predictions]
    assert sorted(ids) == sorted(r_["id"] for r_ in client.store.predictions)
    assert {str(p["request_id"]) for p in client.store.predictions} == {str(body.request_id)}
    assert {p["source"] for p in client.store.predictions} == {"ui_cost_batch"}
    assert client.scorers["fine_tuned"].n_texts == 3 and client.scorers["zero_shot"].n_texts == 3


def test_batch_single_model(client):
    r = client.post("/predict_batch", json={"texts": TEXTS, "models": "zero_shot"})
    body = r.json()
    assert body["fine_tuned"] is None and body["zero_shot"]["n"] == 3
    assert {p["endpoint"] for p in client.store.predictions} == {"predict_zero_shot"}


def test_batch_logging_failure_returns_nothing(client):
    client.store.fail_writes = True
    r = client.post("/predict_batch", json={"texts": TEXTS})
    assert r.status_code == 503 and r.json()["error_code"] == "logging_unavailable"
    assert "predictions" not in r.json()
    assert client.store.predictions == []


def test_batch_model_missing_is_503_before_inference(make_client, store, settings, scorers):
    c = make_client(ModelRegistry.from_scorers(scorers["fine_tuned"], None), store, settings)
    r = c.post("/predict_batch", json={"texts": TEXTS, "models": "both"})
    assert r.status_code == 503 and r.json()["error_code"] == "model_unavailable"
    assert scorers["fine_tuned"].n_texts == 0 and store.predictions == []
    assert c.post("/predict_batch", json={"texts": TEXTS, "models": "fine_tuned"}).status_code == 200


def test_batch_limits(client):
    assert client.post("/predict_batch", json={"texts": []}).status_code == 422
    assert client.post("/predict_batch", json={"texts": ["a"] * 51}).status_code == 422
    assert client.post("/predict_batch", json={"texts": ["a"], "models": "all"}).status_code == 422
