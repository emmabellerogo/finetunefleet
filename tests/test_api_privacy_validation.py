"""Input validation and the 'user text never leaves memory' rule."""
from __future__ import annotations

import logging
import uuid

import pytest

from shared.contracts import MAX_INPUT_CHARS


@pytest.mark.parametrize(
    "payload,needle",
    [
        ({"text": "   "}, "blank"),
        ({"text": ""}, "blank"),
        ({"text": "x" * (MAX_INPUT_CHARS + 1)}, str(MAX_INPUT_CHARS)),
        ({"text": "hello", "source": "evil"}, "source"),
        ({}, "text"),
        ({"text": 123}, "text"),
        ({"text": "hello", "request_id": "not-a-uuid"}, "request_id"),
    ],
)
def test_invalid_input_is_422_error_response(client, payload, needle):
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    body = r.json()
    assert set(body) == {"error_code", "detail", "retryable"}
    assert body["error_code"] == "invalid_input" and body["retryable"] is False
    assert needle in body["detail"]
    assert client.store.predictions == []


def test_max_length_exactly_is_accepted(client):
    assert client.post("/predict", json={"text": "a" * MAX_INPUT_CHARS}).status_code == 200


def test_422_body_does_not_echo_text(client):
    sentinel = f"SENTINEL-{uuid.uuid4().hex}"
    too_long = sentinel + " " + "y" * MAX_INPUT_CHARS
    for payload in ({"text": too_long}, {"text": sentinel, "source": "nope"},
                    {"text": sentinel, "request_id": sentinel}):
        r = client.post("/predict", json=payload)
        assert r.status_code == 422
        assert sentinel not in r.text
        assert "input" not in r.json()


def test_422_batch_does_not_echo_text(client):
    sentinel = f"SENTINEL-{uuid.uuid4().hex}"
    r = client.post("/predict_batch", json={"texts": [sentinel, "  "]})
    assert r.status_code == 422 and sentinel not in r.text


def test_malformed_json_is_422_without_echo(client):
    sentinel = f"SENTINEL-{uuid.uuid4().hex}"
    r = client.post("/predict", content=f'{{"text": "{sentinel}"', headers={"content-type": "application/json"})
    assert r.status_code == 422 and sentinel not in r.text


def test_sentinel_never_reaches_logs_or_db(client, caplog, make_client, store, settings, scorers):
    from api.models import ModelRegistry
    from tests.conftest import RecordingScorer

    sentinel = f"SENTINEL-{uuid.uuid4().hex}"
    caplog.set_level(logging.DEBUG)

    # success on both endpoints and the batch
    assert client.post("/predict", json={"text": sentinel}).status_code == 200
    assert client.post("/predict_zero_shot", json={"text": sentinel}).status_code == 200
    assert client.post("/predict_batch", json={"texts": [sentinel, sentinel + " free"]}).status_code == 200
    # validation failure
    client.post("/predict", json={"text": sentinel + "z" * MAX_INPUT_CHARS})
    # logging failure
    client.store.fail_writes = True
    assert client.post("/predict", json={"text": sentinel}).status_code == 503
    client.store.fail_writes = False
    # inference failure whose exception message contains the text
    boom = RecordingScorer("fine_tuned", "ft-distilbert-lr3e-5-s1", raises=ValueError(sentinel))
    c2 = make_client(ModelRegistry.from_scorers(boom, scorers["zero_shot"]), store, settings)
    assert sentinel not in c2.post("/predict", json={"text": sentinel}).text

    assert any("prediction endpoint=" in r.getMessage() for r in caplog.records)  # we did log
    for rec in caplog.records:
        assert sentinel not in rec.getMessage()
        assert sentinel not in str(rec.args)
        if rec.exc_info:
            assert sentinel not in repr(rec.exc_info[1])
    assert sentinel not in caplog.text
    for row in client.store.predictions + store.predictions:
        assert sentinel not in repr(row)
        assert "text" not in row
