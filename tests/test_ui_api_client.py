"""Unit tests for ui/api_client.py: error classification and response handling."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import requests

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
if str(UI_DIR) not in sys.path:
    sys.path.insert(0, str(UI_DIR))

import api_client as ac  # noqa: E402

RID = "11111111-2222-4333-8444-555555555555"


def good_prediction(endpoint="predict", request_id=RID, **overrides):
    data = {
        "request_id": request_id, "endpoint": endpoint, "experiment_id": 7,
        "run_name": "ft-run", "model_id": "org/model", "label": "spam", "label_id": 1,
        "spam_probability": 0.93, "latency_ms": 12.5, "input_hash": "ab" * 32,
        "logged": True, "prediction_id": 42, "served_at": "2026-12-07T00:00:00Z",
    }
    data.update(overrides)
    return data


class FakeResponse:
    def __init__(self, status_code, body=None, json_raises=False):
        self.status_code = status_code
        self._body = body
        self._json_raises = json_raises

    def json(self):
        if self._json_raises:
            raise ValueError("not json")
        return self._body


class FakeHttp:
    """Fake transport: each call pops the next scripted response or exception."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []

    def request(self, method, url, json=None, timeout=None):
        self.calls.append({"method": method, "url": url, "json": json, "timeout": timeout})
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def client(*script):
    http = FakeHttp(*script)
    return ac.ApiClient("https://api.example.test/", http=http), http


# ---------------------------------------------------------------------------
# HTTP status classification
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("status", [502, 503, 504])
def test_platform_status_without_error_body_is_cold_start(status):
    err = ac.classify_http_error(status, None, consecutive_failures=0)
    assert err.kind == ac.COLD_START
    assert "waking" in err.title.lower()
    assert "try again" in err.next_step.lower()


def test_repeated_cold_start_symptoms_escalate_to_outage():
    first = ac.classify_http_error(503, None, consecutive_failures=0)
    second = ac.classify_http_error(503, None, consecutive_failures=1)
    third = ac.classify_http_error(503, None, consecutive_failures=2)
    assert first.kind == second.kind == ac.COLD_START
    assert third.kind == ac.OUTAGE
    assert "3 times" in third.what_happened


def test_logging_unavailable_is_explained_as_withheld():
    body = {"error_code": "logging_unavailable", "detail": "log write failed", "retryable": True}
    err = ac.classify_http_error(503, body)
    assert err.kind == ac.API_ERROR
    assert err.error_code == "logging_unavailable"
    assert "withheld" in err.title.lower()
    assert "could not be logged" in err.title.lower()
    assert err.retryable is True
    assert err.detail == "log write failed"


@pytest.mark.parametrize("code", ["model_unavailable", "database_unavailable", "not_found"])
def test_other_declared_api_errors_are_api_errors(code):
    err = ac.classify_http_error(503, {"error_code": code, "detail": "x", "retryable": True})
    assert err.kind == ac.API_ERROR and err.error_code == code


def test_declared_api_error_is_not_mistaken_for_cold_start_even_when_repeated():
    body = {"error_code": "model_unavailable", "detail": "x", "retryable": True}
    assert ac.classify_http_error(503, body, consecutive_failures=10).kind == ac.API_ERROR


def test_422_is_invalid_input_with_or_without_error_body():
    plain = ac.classify_http_error(422, {"detail": [{"msg": "bad"}]})
    declared = ac.classify_http_error(422, {"error_code": "invalid_input", "detail": "d",
                                            "retryable": False})
    for err in (plain, declared):
        assert err.kind == ac.INVALID_INPUT
        assert err.retryable is False
        assert "1000" in err.what_happened


def test_404_and_500_are_api_errors():
    assert ac.classify_http_error(404, None).kind == ac.API_ERROR
    assert ac.classify_http_error(500, None).kind == ac.API_ERROR


# ---------------------------------------------------------------------------
# Transport exceptions
# ---------------------------------------------------------------------------
def test_read_timeout_is_cold_start_then_outage():
    assert ac.classify_exception(requests.ReadTimeout("t"), 0).kind == ac.COLD_START
    assert ac.classify_exception(requests.ReadTimeout("t"), 2).kind == ac.OUTAGE


def test_connect_timeout_counts_as_timeout_not_refused():
    assert ac.classify_exception(requests.ConnectTimeout("t"), 0).kind == ac.COLD_START


def test_connection_refused_is_outage_immediately():
    err = ac.classify_exception(requests.ConnectionError("[Errno 61] Connection refused"), 0)
    assert err.kind == ac.OUTAGE
    assert "refused" in err.what_happened


def test_dns_failure_is_outage_and_named():
    exc = requests.ConnectionError("NameResolutionError: nodename nor servname provided")
    err = ac.classify_exception(exc, 0)
    assert err.kind == ac.OUTAGE
    assert "DNS" in err.what_happened


def test_failure_streak_counts_only_transport_failures():
    cold = ac.CallResult("predict", ok=False, error=ac.classify_http_error(503, None))
    api = ac.CallResult("predict", ok=False,
                        error=ac.classify_http_error(503, {"error_code": "model_unavailable"}))
    ok = ac.CallResult("predict", ok=True, data={})
    assert ac.update_failure_streak(1, cold) == 2
    assert ac.update_failure_streak(4, api) == 0  # the service answered
    assert ac.update_failure_streak(4, ok) == 0


# ---------------------------------------------------------------------------
# Client behaviour with a fake transport
# ---------------------------------------------------------------------------
def test_predict_sends_contract_payload_and_returns_data():
    c, http = client(FakeResponse(200, good_prediction()))
    res = c.predict("hello", RID, source="ui_try_it")
    assert res.ok and res.data["prediction_id"] == 42
    assert res.round_trip_ms is not None and res.round_trip_ms >= 0
    call = http.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == "https://api.example.test/predict"
    assert call["json"] == {"text": "hello", "request_id": RID, "source": "ui_try_it"}


def test_failed_call_returns_no_data():
    c, _ = client(FakeResponse(503, {"error_code": "logging_unavailable", "detail": "d",
                                     "retryable": True}))
    res = c.predict("hello", RID)
    assert not res.ok and res.data is None
    assert res.error.error_code == "logging_unavailable"


def test_non_json_503_is_cold_start():
    c, _ = client(FakeResponse(503, json_raises=True))
    assert c.predict("hello", RID).error.kind == ac.COLD_START


def test_exception_from_transport_is_classified():
    c, _ = client(requests.ConnectionError("Connection refused"))
    res = c.predict("hello", RID)
    assert not res.ok and res.error.kind == ac.OUTAGE and res.data is None


@pytest.mark.parametrize("bad", [
    good_prediction(logged=False),
    good_prediction(label="maybe"),
    good_prediction(request_id="99999999-0000-4000-8000-000000000000"),
    good_prediction(endpoint="predict_zero_shot"),
    {k: v for k, v in good_prediction().items() if k != "prediction_id"},
    good_prediction(latency_ms="fast"),
    ["not", "a", "dict"],
])
def test_incomplete_or_mismatched_2xx_reply_is_not_shown(bad):
    c, _ = client(FakeResponse(200, bad))
    res = c.predict("hello", RID)
    assert not res.ok and res.data is None
    assert res.error.kind == ac.BAD_RESPONSE


def test_predict_pair_shares_request_id_and_source():
    c, http = client(FakeResponse(200, good_prediction("predict")),
                     FakeResponse(200, good_prediction("predict_zero_shot", label="ham")))
    ft, zs, streak, rid = ac.predict_pair(c, "hello", 0, request_id=RID)
    assert ft.ok and zs.ok and streak == 0 and rid == RID
    assert [x["url"].rsplit("/", 1)[1] for x in http.calls] == ["predict", "predict_zero_shot"]
    assert {x["json"]["request_id"] for x in http.calls} == {RID}
    assert {x["json"]["source"] for x in http.calls} == {"ui_try_it"}


def test_predict_pair_generates_uuid4_when_not_given():
    import uuid

    c, http = client(FakeResponse(200, None), FakeResponse(200, None))
    _, _, _, rid = ac.predict_pair(c, "hello")
    assert uuid.UUID(rid).version == 4
    assert http.calls[0]["json"]["request_id"] == http.calls[1]["json"]["request_id"] == rid


def test_predict_pair_skips_second_call_when_unreachable():
    c, http = client(requests.ConnectionError("Connection refused"))
    ft, zs, streak, _ = ac.predict_pair(c, "hello", 0)
    assert len(http.calls) == 1
    assert not ft.ok and not zs.ok and zs.data is None
    assert streak == 1


def test_predict_pair_still_calls_second_model_after_api_error():
    c, http = client(FakeResponse(503, {"error_code": "model_unavailable", "detail": "d",
                                        "retryable": True}),
                     FakeResponse(200, good_prediction("predict_zero_shot", request_id=None)))
    ft, zs, _, rid = ac.predict_pair(c, "hello", 0)
    assert len(http.calls) == 2
    assert not ft.ok
    # The zero-shot reply above carries request_id=None, which mismatches -> rejected.
    assert not zs.ok and zs.error.kind == ac.BAD_RESPONSE


def test_predict_batch_payload_and_validation():
    texts = ["a", "b"]
    summary = {"run_name": "r", "n": 2, "total_latency_ms": 2.0, "mean_latency_ms": 1.0,
               "p95_latency_ms": 1.5, "n_spam": 1}
    body = {"request_id": RID, "fine_tuned": summary, "zero_shot": dict(summary, run_name="z"),
            "predictions": [good_prediction("predict"), good_prediction("predict"),
                            good_prediction("predict_zero_shot"),
                            good_prediction("predict_zero_shot")]}
    c, http = client(FakeResponse(200, body), FakeResponse(200, dict(body, zero_shot=None)))
    res = c.predict_batch(texts)
    assert res.ok
    assert http.calls[0]["url"].endswith("/predict_batch")
    assert http.calls[0]["json"] == {"texts": texts, "models": "both", "source": "ui_cost_batch"}
    missing = c.predict_batch(texts)
    assert not missing.ok and missing.error.kind == ac.BAD_RESPONSE


def test_health_descriptions():
    ok = ac.CallResult("healthz", ok=True, data={
        "status": "ok", "fine_tuned": {"loaded": True}, "zero_shot": {"loaded": True},
        "supabase": True})
    degraded = ac.CallResult("healthz", ok=True, data={
        "status": "degraded", "fine_tuned": {"loaded": False}, "zero_shot": {"loaded": True},
        "supabase": False})
    cold = ac.CallResult("healthz", ok=False, error=ac.classify_http_error(503, None))
    down = ac.CallResult("healthz", ok=False,
                         error=ac.classify_exception(requests.ConnectionError("refused")))
    assert ac.describe_health(ok)[0] == "ok"
    level, msg = ac.describe_health(degraded)
    assert level == "warning" and "fine-tuned" in msg and "withheld" in msg
    assert ac.describe_health(cold)[0] == "warning"
    assert ac.describe_health(down)[0] == "error"


def test_health_uses_healthz_path():
    c, http = client(FakeResponse(200, {"status": "ok"}))
    assert c.health().ok
    assert http.calls[0]["method"] == "GET" and http.calls[0]["url"].endswith("/healthz")
