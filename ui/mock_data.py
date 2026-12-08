"""MOCK data and a MOCK API client, used only when configuration says so.

Every value produced here is visibly labelled:
* run names start with ``MOCK-``;
* model ids are ``mock/not-a-model``;
* rows carry ``source = "mock"`` and results carry ``is_mock = True``.

The mock "classifier" is a keyword rule, not a model. It exists only so the UI
can be built and demonstrated before the API is deployed. Mock mode is chosen
by ``config.resolve_config`` from secrets/env only; it is never a fallback for
a live service that fails.
"""
from __future__ import annotations

import random
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

from api_client import (
    CallResult,
    ServiceError,
    classify_exception,
    classify_http_error,
    validate_batch,
    validate_metrics,
    validate_predict,
)

MOCK_PREFIX = "MOCK-"
MOCK_SOURCE = "mock"
MOCK_MODEL_ID = "mock/not-a-model"
MOCK_FINE_TUNED_RUN = "MOCK-fine-tuned-small"
MOCK_ZERO_SHOT_RUN = "MOCK-zero-shot-baseline"

SIMULATIONS = {
    "none": "Normal mock answers",
    "cold_start": "Service waking up (platform 503)",
    "timeout": "Service did not answer in time",
    "outage": "Service unreachable (connection refused)",
    "logging_unavailable": "API: prediction could not be logged",
    "model_unavailable": "API: model not loaded",
    "invalid_input": "API: message rejected (422)",
}

_SPAM_WORDS = ("win", "won", "prize", "free", "claim", "urgent", "cash", "reward",
               "txt", "text ", "call now", "http", "crypto", "verify", "offer", "£", "$")


def _mock_score(text: str, sharpness: float) -> float:
    low = text.lower()
    hits = sum(1 for w in _SPAM_WORDS if w in low)
    caps = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    raw = 0.08 + 0.18 * hits + 0.6 * caps
    raw = min(max(raw, 0.01), 0.99)
    # Push towards 0/1 for the "fine-tuned" mock, softer for the "zero-shot" mock.
    return round(raw ** sharpness if raw < 0.5 else 1 - (1 - raw) ** sharpness, 4)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mock_prediction(text: str, request_id: str, endpoint: str) -> Dict:
    fine = endpoint == "predict"
    p = _mock_score(text, 1.6 if fine else 0.8)
    label = "spam" if p >= 0.5 else "ham"
    return {
        "request_id": request_id,
        "endpoint": endpoint,
        "experiment_id": -1,
        "run_name": MOCK_FINE_TUNED_RUN if fine else MOCK_ZERO_SHOT_RUN,
        "model_id": MOCK_MODEL_ID,
        "label": label,
        "label_id": 1 if label == "spam" else 0,
        "spam_probability": p,
        "latency_ms": round(random.uniform(8, 20) if fine else random.uniform(60, 140), 1),
        "input_hash": "MOCK-not-hashed",
        "logged": True,
        "prediction_id": -1,
        "served_at": _now(),
        "source": MOCK_SOURCE,
    }


def _simulated_error(simulate: str, consecutive_failures: int) -> Optional[ServiceError]:
    import requests

    err: Optional[ServiceError] = None
    if simulate == "cold_start":
        err = classify_http_error(503, None, consecutive_failures)
    elif simulate == "timeout":
        err = classify_exception(requests.ReadTimeout("mock"), consecutive_failures)
    elif simulate == "outage":
        err = classify_exception(requests.ConnectionError("mock: connection refused"),
                                 consecutive_failures)
    elif simulate in ("logging_unavailable", "model_unavailable"):
        err = classify_http_error(503, {"error_code": simulate,
                                        "detail": "MOCK simulated error",
                                        "retryable": True}, consecutive_failures)
    elif simulate == "invalid_input":
        err = classify_http_error(422, {"error_code": "invalid_input",
                                        "detail": "MOCK simulated error",
                                        "retryable": False}, consecutive_failures)
    if err is not None:
        err.simulated = True
    return err


class MockApiClient:
    """Same interface as ``api_client.ApiClient``; answers locally with MOCK data."""

    is_mock = True

    def __init__(self, simulate: str = "none"):
        self.simulate = simulate if simulate in SIMULATIONS else "none"

    def _result(self, endpoint: str, data: Optional[Dict], consecutive_failures: int,
                validator=None) -> CallResult:
        start = time.perf_counter()
        err = _simulated_error(self.simulate, consecutive_failures)
        rtt = (time.perf_counter() - start) * 1000.0
        if err is not None:
            return CallResult(endpoint, ok=False, error=err, round_trip_ms=rtt, is_mock=True)
        if validator is not None:
            problem = validator(data)
            assert problem is None, problem  # mock data must satisfy the contract
        return CallResult(endpoint, ok=True, data=data, round_trip_ms=rtt, is_mock=True)

    def health(self, consecutive_failures: int = 0) -> CallResult:
        data = {
            "status": "ok",
            "fine_tuned": {"loaded": True, "run_name": MOCK_FINE_TUNED_RUN},
            "zero_shot": {"loaded": True, "run_name": MOCK_ZERO_SHOT_RUN},
            "supabase": True,
            "source": MOCK_SOURCE,
        }
        return self._result("healthz", data, consecutive_failures)

    def metrics(self, consecutive_failures: int = 0) -> CallResult:
        """MOCK aggregates. Nothing is logged in mock mode, so these are made up."""
        data = {
            "window": "MOCK: made-up aggregates (nothing is logged in mock mode)",
            "endpoints": [
                {"endpoint": "predict", "run_name": MOCK_FINE_TUNED_RUN, "n_predictions": 40,
                 "latency_ms_p50": 12.0, "latency_ms_p95": 19.0, "spam_rate": 0.3},
                {"endpoint": "predict_zero_shot", "run_name": MOCK_ZERO_SHOT_RUN,
                 "n_predictions": 40, "latency_ms_p50": 95.0, "latency_ms_p95": 138.0,
                 "spam_rate": 0.45},
            ],
            "uptime_s": 0.0,
            "process_rss_mb": None,
            "source": MOCK_SOURCE,
        }
        return self._result("metrics", data, consecutive_failures, validate_metrics)

    def predict(self, text, request_id, source="ui_try_it", consecutive_failures=0):
        return self._result("predict", _mock_prediction(text, request_id, "predict"),
                            consecutive_failures,
                            lambda d: validate_predict(d, "predict", request_id))

    def predict_zero_shot(self, text, request_id, source="ui_try_it", consecutive_failures=0):
        return self._result("predict_zero_shot",
                            _mock_prediction(text, request_id, "predict_zero_shot"),
                            consecutive_failures,
                            lambda d: validate_predict(d, "predict_zero_shot", request_id))

    def predict_batch(self, texts: List[str], source="ui_cost_batch", models="both",
                      consecutive_failures=0):
        rid = "00000000-0000-4000-8000-000000000000"
        preds, summaries = [], {}
        for key, endpoint in (("fine_tuned", "predict"), ("zero_shot", "predict_zero_shot")):
            if models not in (key, "both"):
                continue
            rows = [_mock_prediction(t, rid, endpoint) for t in texts]
            preds.extend(rows)
            lat = sorted(r["latency_ms"] for r in rows)
            summaries[key] = {
                "run_name": rows[0]["run_name"],
                "n": len(rows),
                "total_latency_ms": round(sum(lat), 1),
                "mean_latency_ms": round(sum(lat) / len(lat), 1),
                "p95_latency_ms": lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))],
                "n_spam": sum(r["label"] == "spam" for r in rows),
            }
        data = {"request_id": rid, "predictions": preds, "source": MOCK_SOURCE, **summaries}
        return self._result("predict_batch", data, consecutive_failures,
                            lambda d: validate_batch(d, models, len(texts)))


# ---------------------------------------------------------------------------
# Mock leaderboard rows, in the SAME shape as the Supabase tables
# ---------------------------------------------------------------------------
_TS = "2026-01-01T00:00:00+00:00"  # fixed, obviously-placeholder mock timestamp


def _metric_cols(prefix_vals: Dict[str, tuple]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key, (v, lo, hi) in prefix_vals.items():
        out[key], out[f"{key}_ci_low"], out[f"{key}_ci_high"] = v, lo, hi
    return out


def mock_tables() -> Dict[str, List[dict]]:
    """MOCK experiments / evaluation_results / model_comparisons rows."""
    exps = [
        {"id": 1, "run_name": "MOCK-zero-shot-baseline", "kind": "zero_shot", "base_model": "mock/zero-shot",
         "is_selected": False, "is_deployed": True},
        {"id": 2, "run_name": "MOCK-ft-lr2e-5-ep3", "kind": "fine_tuned", "base_model": "mock/small-encoder",
         "is_selected": True, "is_deployed": True},
        {"id": 3, "run_name": "MOCK-ft-lr5e-5-ep3", "kind": "fine_tuned", "base_model": "mock/small-encoder",
         "is_selected": False, "is_deployed": False},
        {"id": 4, "run_name": "MOCK-ft-lr2e-5-ep1", "kind": "fine_tuned", "base_model": "mock/small-encoder",
         "is_selected": False, "is_deployed": False},
    ]
    for e in exps:
        e.update({"dataset_version": "MOCK-dataset", "seed": 0, "hyperparams": {},
                  "selection_metric": "validation_f1_spam", "status": "completed",
                  "notes": "MOCK row", "created_at": _TS})

    def ev(exp_id, split, n, n_spam, f1, p, r, a):
        row = {"experiment_id": exp_id, "split": split, "n_examples": n, "n_spam": n_spam,
               "confusion": {}, "bootstrap_samples": 2000, "latency_ms_p50": None,
               "latency_ms_p95": None, "eval_device": "mock", "created_at": _TS}
        row.update(_metric_cols({"f1_spam": f1, "precision_spam": p,
                                 "recall_spam": r, "accuracy": a}))
        return row

    evals = [
        ev(1, "validation", 800, 105, (0.62, 0.55, 0.69), (0.55, 0.47, 0.63), (0.71, 0.62, 0.79), (0.89, 0.87, 0.91)),
        ev(2, "validation", 800, 105, (0.93, 0.89, 0.96), (0.95, 0.91, 0.98), (0.91, 0.85, 0.96), (0.98, 0.97, 0.99)),
        ev(3, "validation", 800, 105, (0.92, 0.88, 0.95), (0.93, 0.88, 0.97), (0.91, 0.85, 0.96), (0.98, 0.97, 0.99)),
        ev(4, "validation", 800, 105, (0.86, 0.81, 0.90), (0.90, 0.84, 0.95), (0.82, 0.75, 0.89), (0.97, 0.95, 0.98)),
        ev(1, "test", 800, 104, (0.60, 0.53, 0.67), (0.53, 0.45, 0.61), (0.70, 0.61, 0.78), (0.88, 0.86, 0.90)),
        ev(2, "test", 800, 104, (0.91, 0.87, 0.95), (0.94, 0.89, 0.98), (0.89, 0.83, 0.94), (0.98, 0.97, 0.99)),
    ]

    def cmp(split, a, b, d, lo, hi):
        return {"split": split, "experiment_a_id": a, "experiment_b_id": b, "metric": "f1_spam",
                "delta": d, "ci_low": lo, "ci_high": hi, "method": "paired_bootstrap",
                "bootstrap_samples": 2000, "n_examples": 800, "created_at": _TS}

    comps = [
        cmp("validation", 2, 3, 0.01, -0.02, 0.04),   # CI contains 0
        cmp("validation", 2, 4, 0.07, 0.03, 0.11),    # detectable
        cmp("validation", 2, 1, 0.31, 0.24, 0.38),    # detectable
        cmp("test", 2, 1, 0.31, 0.23, 0.39),          # detectable
    ]
    return {"experiments": exps, "evaluation_results": evals, "model_comparisons": comps}
