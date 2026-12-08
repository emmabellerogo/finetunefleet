"""POST /predict and /predict_zero_shot: live inference + logging contract."""
from __future__ import annotations

import uuid

import pytest

from api.models import ModelRegistry
from api.settings import Settings
from shared.contracts import HASH_SCHEME, input_hash
from shared.schemas import ErrorResponse, PredictResponse
from tests.conftest import FT_RUN, TEST_HASH_KEY, ZS_RUN, RecordingScorer

TEXT = "WINNER!! Claim your FREE prize now"


@pytest.mark.parametrize(
    "path,run_name,experiment_id,scorer_kind",
    [("/predict", FT_RUN, 1, "fine_tuned"), ("/predict_zero_shot", ZS_RUN, 2, "zero_shot")],
)
def test_happy_path_logs_exactly_one_linked_row(client, path, run_name, experiment_id, scorer_kind):
    rid = str(uuid.uuid4())
    r = client.post(path, json={"text": TEXT, "request_id": rid, "source": "test"})
    assert r.status_code == 200, r.text
    body = PredictResponse.model_validate(r.json())
    assert body.endpoint == path.lstrip("/")
    assert body.run_name == run_name and body.experiment_id == experiment_id
    assert body.logged is True and str(body.request_id) == rid
    assert body.label == "spam" and body.label_id == 1
    assert client.scorers[scorer_kind].n_texts == 1  # live inference ran

    rows = client.store.predictions
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == body.prediction_id
    assert row["experiment_id"] == experiment_id
    assert row["endpoint"] == body.endpoint
    assert str(row["request_id"]) == rid
    assert row["input_hash"] == input_hash(TEXT, TEST_HASH_KEY) == body.input_hash
    assert row["hash_scheme"] == HASH_SCHEME
    assert row["input_char_len"] == len(TEXT)
    assert row["label"] == 1 and row["label_name"] == "spam"
    assert row["spam_probability"] == pytest.approx(body.spam_probability)
    assert row["source"] == "test"
    assert TEXT not in repr(row)


def test_live_inference_differs_per_input(client):
    a = client.post("/predict", json={"text": "free entry win"}).json()
    b = client.post("/predict", json={"text": "see you at lunch"}).json()
    assert a["label"] == "spam" and b["label"] == "ham"
    assert a["input_hash"] != b["input_hash"]
    assert client.scorers["fine_tuned"].n_texts == 2


def test_request_id_generated_when_missing(client):
    r = client.post("/predict", json={"text": "hello"})
    assert r.status_code == 200
    uuid.UUID(r.json()["request_id"])
    assert client.store.predictions[0]["source"] == "api"


def test_threshold_from_manifest_applied(make_client, store, settings):
    # prob 0.7 for a 'free' text; threshold 0.8 -> ham, threshold 0.7 -> spam (>=)
    ft = RecordingScorer("fine_tuned", FT_RUN, prob=0.7)
    zs = RecordingScorer("zero_shot", ZS_RUN, prob=0.7)
    c = make_client(ModelRegistry.from_scorers(ft, zs, thresholds=(0.8, 0.7)), store, settings)
    assert c.post("/predict", json={"text": "free"}).json()["label"] == "ham"
    assert c.post("/predict_zero_shot", json={"text": "free"}).json()["label"] == "spam"


def test_logging_failure_returns_503_without_prediction(client):
    client.store.fail_writes = True
    r = client.post("/predict", json={"text": TEXT})
    assert r.status_code == 503
    err = ErrorResponse.model_validate(r.json())
    assert err.error_code == "logging_unavailable" and err.retryable is True
    body = r.json()
    for k in ("label", "spam_probability", "prediction_id", "input_hash"):
        assert k not in body
    assert TEXT not in r.text
    assert client.store.predictions == []


def test_model_missing_only_affects_its_endpoint(make_client, store, settings, scorers):
    c = make_client(ModelRegistry.from_scorers(None, scorers["zero_shot"]), store, settings)
    r = c.post("/predict", json={"text": TEXT})
    assert r.status_code == 503 and r.json()["error_code"] == "model_unavailable"
    assert r.json()["retryable"] is True
    assert c.post("/predict_zero_shot", json={"text": TEXT}).status_code == 200
    assert [p["endpoint"] for p in store.predictions] == ["predict_zero_shot"]


def test_missing_experiment_row_is_model_unavailable(make_client, store, settings, scorers):
    unknown = RecordingScorer("fine_tuned", "not-registered-run")
    c = make_client(ModelRegistry.from_scorers(unknown, scorers["zero_shot"]), store, settings)
    r = c.post("/predict", json={"text": TEXT})
    assert r.status_code == 503 and r.json()["error_code"] == "model_unavailable"
    assert unknown.n_texts == 0  # no inference without a linkable experiment
    assert c.post("/predict_zero_shot", json={"text": TEXT}).status_code == 200


def test_experiment_resolved_lazily_after_startup_outage(make_client, store, settings, scorers):
    store.fail_reads = True
    c = make_client(ModelRegistry.from_scorers(scorers["fine_tuned"], scorers["zero_shot"]), store, settings)
    assert c.post("/predict", json={"text": TEXT}).json()["error_code"] == "model_unavailable"
    store.fail_reads = False
    r = c.post("/predict", json={"text": TEXT})
    assert r.status_code == 200 and r.json()["experiment_id"] == 1


def test_kind_mismatch_rejected(make_client, store, settings, scorers):
    wrong = RecordingScorer("zero_shot", ZS_RUN)  # zero-shot scorer offered as fine-tuned
    c = make_client(ModelRegistry.from_scorers(wrong, scorers["zero_shot"]), store, settings)
    assert c.post("/predict", json={"text": TEXT}).status_code == 503


def test_hash_key_missing_returns_503_and_no_inference(make_client, store, scorers):
    s = Settings(prediction_hash_key=None)
    c = make_client(ModelRegistry.from_scorers(scorers["fine_tuned"], scorers["zero_shot"]), store, s)
    for path in ("/predict", "/predict_zero_shot"):
        r = c.post(path, json={"text": TEXT})
        assert r.status_code == 503
        assert r.json()["error_code"] == "logging_unavailable"
        assert r.json()["retryable"] is False
    assert store.predictions == []
    assert scorers["fine_tuned"].n_texts == 0


def test_inference_exception_is_503_and_message_not_leaked(make_client, store, settings, scorers):
    boom = RecordingScorer("fine_tuned", FT_RUN, raises=RuntimeError(f"tokenizer choked on {TEXT}"))
    c = make_client(ModelRegistry.from_scorers(boom, scorers["zero_shot"]), store, settings)
    r = c.post("/predict", json={"text": TEXT})
    assert r.status_code == 503 and r.json()["error_code"] == "model_unavailable"
    assert TEXT not in r.text and "tokenizer" not in r.text
    assert store.predictions == []


def test_cors_allows_configured_origin(client):
    r = client.options("/predict", headers={"Origin": "http://localhost:8501",
                                             "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:8501"
