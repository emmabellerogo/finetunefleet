"""Unit tests for the Cost & Latency tab's logged-aggregates path (GET /metrics).

Covers ui/api_client.validate_metrics + ApiClient.metrics, the MOCK client's metrics,
and ui/cost_model.metrics_rows. No network: a scripted fake transport is used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import requests

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
if str(UI_DIR) not in sys.path:
    sys.path.insert(0, str(UI_DIR))

import api_client as ac  # noqa: E402
import cost_model as cm  # noqa: E402
from mock_data import MockApiClient  # noqa: E402


def good_metrics(**overrides):
    data = {
        "window": "last 1000 predictions",
        "endpoints": [
            {"endpoint": "predict", "run_name": "ft-run", "n_predictions": 12,
             "latency_ms_p50": 3.2, "latency_ms_p95": 9.8, "spam_rate": 0.25},
            {"endpoint": "predict_zero_shot", "run_name": "zs-run", "n_predictions": 0,
             "latency_ms_p50": None, "latency_ms_p95": None, "spam_rate": None},
        ],
        "uptime_s": 321.0,
        "process_rss_mb": 401.5,
    }
    data.update(overrides)
    return data


class FakeResponse:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body


class FakeHttp:
    def __init__(self, *script):
        self.script = list(script)
        self.calls = []

    def request(self, method, url, json=None, timeout=None):
        self.calls.append({"method": method, "url": url, "json": json})
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def test_validate_metrics_accepts_contract_shape():
    assert ac.validate_metrics(good_metrics()) is None


@pytest.mark.parametrize("bad, fragment", [
    ("not a dict", "JSON object"),
    ({"endpoints": [], "uptime_s": 1}, "window"),
    (dict(good_metrics(), endpoints="x"), "not a list"),
    (dict(good_metrics(), endpoints=[{"endpoint": "predict"}]), "n_predictions"),
    (dict(good_metrics(), endpoints=[{"endpoint": "other", "n_predictions": 1}]), "unknown endpoint"),
    (dict(good_metrics(), endpoints=[{"endpoint": "predict", "n_predictions": -1}]), "negative"),
])
def test_validate_metrics_rejects_bad_shapes(bad, fragment):
    problem = ac.validate_metrics(bad)
    assert problem is not None and fragment in problem


def test_metrics_call_uses_get_and_returns_data():
    http = FakeHttp(FakeResponse(200, good_metrics()))
    res = ac.ApiClient("https://api.example.test/", http=http).metrics()
    assert res.ok and res.endpoint == "metrics" and not res.is_mock
    assert http.calls[0]["method"] == "GET"
    assert http.calls[0]["url"] == "https://api.example.test/metrics"
    assert http.calls[0]["json"] is None


def test_metrics_database_unavailable_is_an_api_error_with_no_data():
    body = {"error_code": "database_unavailable", "detail": "prediction log unavailable",
            "retryable": True}
    res = ac.ApiClient("https://x.test", http=FakeHttp(FakeResponse(503, body))).metrics()
    assert not res.ok and res.data is None
    assert res.error.kind == ac.API_ERROR and res.error.error_code == "database_unavailable"


def test_metrics_timeout_is_cold_start_not_stale_data():
    res = ac.ApiClient("https://x.test", http=FakeHttp(requests.ReadTimeout("t"))).metrics()
    assert not res.ok and res.data is None and res.error.kind == ac.COLD_START


def test_metrics_malformed_reply_is_not_shown():
    res = ac.ApiClient("https://x.test", http=FakeHttp(FakeResponse(200, {"window": "w"}))).metrics()
    assert not res.ok and res.error.kind == ac.BAD_RESPONSE


def test_metrics_rows_copy_values_and_keep_missing_as_none():
    rows = cm.metrics_rows(good_metrics(), is_mock=False)
    ft, zs = rows
    assert ft["Model"] == "Fine-tuned small model" and ft["Run"] == "ft-run"
    assert ft["Logged predictions in window"] == 12
    assert ft["Median server time (ms)"] == 3.2 and ft["95th percentile (ms)"] == 9.8
    assert ft["Share labelled spam"] == "25%"
    assert ft["source"].startswith("live API")
    assert zs["Median server time (ms)"] is None and zs["Share labelled spam"] is None


def test_mock_metrics_are_labelled_mock():
    res = MockApiClient().metrics()
    assert res.ok and res.is_mock
    assert res.data["window"].startswith("MOCK")
    rows = cm.metrics_rows(res.data, is_mock=True)
    assert all(r["Model"].startswith("MOCK - ") and r["source"] == "mock" for r in rows)


def test_mock_metrics_can_simulate_outage():
    res = MockApiClient("outage").metrics()
    assert not res.ok and res.error.simulated and res.data is None
