"""HTTP client for the FineTuneFleet API, with plain-language error classification.

Pure Python: depends on ``requests`` only (no Streamlit, no pydantic, no ML
libraries), so every branch is unit-testable with a fake transport.

The JSON shapes mirrored here come from ``shared/schemas.py`` (PredictResponse,
PredictBatchResponse, Health, ErrorResponse). They are re-declared as plain
field lists instead of imported, because Streamlit Cloud installs only
``ui/requirements.txt``.

Failure categories shown to users
---------------------------------
``cold_start``     The hosting platform is probably waking the service up
                   (read timeout, or 502/503/504 with no API error body).
``outage``         The service cannot be reached at all (connection refused,
                   DNS failure), or cold-start symptoms kept repeating.
``api_error``      The service answered and declared an error
                   (ErrorResponse.error_code, e.g. ``logging_unavailable``).
``invalid_input``  The service rejected the message (422).
``bad_response``   The service answered 2xx but the reply was incomplete or
                   inconsistent, so it is not shown as a prediction.

No prediction is ever cached or reused: every call result carries its own
completion time, and a failed call returns no data.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

COLD_START = "cold_start"
OUTAGE = "outage"
API_ERROR = "api_error"
INVALID_INPUT = "invalid_input"
BAD_RESPONSE = "bad_response"

TRANSPORT_KINDS = (COLD_START, OUTAGE)

# After this many consecutive cold-start symptoms, call it an outage.
OUTAGE_AFTER_CONSECUTIVE_FAILURES = 3

PLATFORM_WAKE_STATUSES = (502, 503, 504)

MAX_INPUT_CHARS = 1000  # mirrors shared.contracts.MAX_INPUT_CHARS

# Mirrors shared.schemas.PredictResponse (required fields).
PREDICT_FIELDS = (
    "request_id", "endpoint", "experiment_id", "run_name", "model_id", "label",
    "label_id", "spam_probability", "latency_ms", "input_hash", "logged",
    "prediction_id", "served_at",
)
BATCH_SUMMARY_FIELDS = (
    "run_name", "n", "total_latency_ms", "mean_latency_ms", "p95_latency_ms", "n_spam",
)
# Mirrors shared.schemas.MetricsResponse / EndpointMetrics (GET /metrics).
METRICS_FIELDS = ("window", "endpoints", "uptime_s")
ENDPOINT_METRICS_FIELDS = ("endpoint", "n_predictions")
PREDICT_ENDPOINTS = ("predict", "predict_zero_shot")


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------
@dataclass
class ServiceError:
    kind: str
    title: str
    what_happened: str
    next_step: str
    status_code: Optional[int] = None
    error_code: Optional[str] = None
    retryable: bool = True
    detail: Optional[str] = None
    simulated: bool = False


@dataclass
class CallResult:
    endpoint: str
    ok: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[ServiceError] = None
    round_trip_ms: Optional[float] = None
    is_mock: bool = False
    completed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
_API_ERROR_TEXT = {
    "logging_unavailable": (
        "Prediction withheld: it could not be logged",
        "The model may have produced an answer, but the service could not save its "
        "required record of the request, so by design it did not return the answer. "
        "Nothing is shown here because an unlogged result is never displayed.",
        "Try again in a minute. If this keeps happening, the results database is "
        "probably down: tell the person who maintains the service.",
    ),
    "model_unavailable": (
        "The model is not ready",
        "The service is running but the model is not loaded (it may still be "
        "starting up, or it failed to load).",
        "Wait about a minute and press Try again. If it persists, the deployment "
        "needs attention from its maintainer.",
    ),
    "database_unavailable": (
        "The results database could not be reached",
        "The service is running but could not reach its database.",
        "Try again in a minute. If it persists, tell the service maintainer.",
    ),
    "invalid_input": (
        "The message was not accepted",
        f"Messages must contain some text and be at most {MAX_INPUT_CHARS} characters.",
        "Edit the message and try again.",
    ),
    "not_found": (
        "Not found",
        "The service could not find what was asked for.",
        "This usually means the service and this page are out of step. Tell the "
        "service maintainer.",
    ),
}


def _is_cold_start_streak_over(consecutive_failures: int) -> bool:
    """``consecutive_failures`` counts transport failures BEFORE this one."""
    return consecutive_failures + 1 >= OUTAGE_AFTER_CONSECUTIVE_FAILURES


def _cold_start_or_outage(what: str, consecutive_failures: int,
                          status_code: Optional[int] = None) -> ServiceError:
    if _is_cold_start_streak_over(consecutive_failures):
        return ServiceError(
            kind=OUTAGE,
            title="The service appears to be down",
            what_happened=(
                f"{what} This has now happened {consecutive_failures + 1} times in a "
                "row, which is longer than a normal wake-up."
            ),
            next_step=(
                "Check the service status in the sidebar. If it is still failing "
                "after a few minutes, contact the service maintainer. No results are "
                "shown until the service answers."
            ),
            status_code=status_code,
        )
    return ServiceError(
        kind=COLD_START,
        title="The service is probably waking up",
        what_happened=(
            f"{what} The free hosting plan puts the service to sleep when it is idle, "
            "and the first request after a pause can take up to about a minute."
        ),
        next_step="Wait 30 to 60 seconds, then press Try again.",
        status_code=status_code,
    )


def classify_http_error(status_code: int, body: Any,
                        consecutive_failures: int = 0) -> ServiceError:
    """Turn a non-2xx response into a ServiceError.

    ``body`` is the parsed JSON body (or None when the body was not JSON).
    """
    if isinstance(body, dict) and body.get("error_code") in _API_ERROR_TEXT:
        code = body["error_code"]
        title, what, nxt = _API_ERROR_TEXT[code]
        return ServiceError(
            kind=INVALID_INPUT if code == "invalid_input" else API_ERROR,
            title=title,
            what_happened=what,
            next_step=nxt,
            status_code=status_code,
            error_code=code,
            retryable=bool(body.get("retryable", code != "invalid_input")),
            detail=str(body.get("detail")) if body.get("detail") is not None else None,
        )
    if status_code == 422:
        title, what, nxt = _API_ERROR_TEXT["invalid_input"]
        return ServiceError(INVALID_INPUT, title, what, nxt, status_code=422,
                            error_code="invalid_input", retryable=False)
    if status_code in PLATFORM_WAKE_STATUSES:
        return _cold_start_or_outage(
            f"The hosting platform answered with status {status_code} instead of "
            "the service.", consecutive_failures, status_code)
    if status_code == 404:
        return ServiceError(
            API_ERROR, "This feature is not available on the service",
            "The service does not offer this request (status 404). The deployed "
            "service may be an older version than this page expects.",
            "Tell the service maintainer; trying again will not help.",
            status_code=404, retryable=False)
    if status_code >= 500:
        return ServiceError(
            API_ERROR, "The service hit an internal error",
            f"The service answered with an unexpected error (status {status_code}).",
            "Try again once. If it repeats, tell the service maintainer.",
            status_code=status_code)
    return ServiceError(
        API_ERROR, "The service refused the request",
        f"The service answered with status {status_code}.",
        "Tell the service maintainer.", status_code=status_code, retryable=False)


_DNS_MARKERS = ("nameresolution", "name or service not known", "nodename nor servname",
                "getaddrinfo", "temporary failure in name resolution", "no address associated")


def classify_exception(exc: BaseException, consecutive_failures: int = 0) -> ServiceError:
    """Turn a transport-level exception into a ServiceError."""
    if isinstance(exc, requests.Timeout):
        # Checked before ConnectionError: ConnectTimeout subclasses both.
        return _cold_start_or_outage("The service did not answer in time.",
                                     consecutive_failures)
    if isinstance(exc, requests.ConnectionError):
        text = repr(exc).lower()
        if any(m in text for m in _DNS_MARKERS):
            what = ("The service address could not be found (DNS lookup failed). "
                    "The address may be wrong or the service may have been removed.")
        else:
            what = ("A connection to the service could not be opened (it was refused "
                    "or dropped). The service is not running or not reachable.")
        return ServiceError(
            OUTAGE, "The service cannot be reached", what,
            "Check your internet connection, then the service status in the sidebar. "
            "If it stays unreachable, contact the service maintainer.")
    return ServiceError(
        OUTAGE, "The request could not be sent",
        f"An unexpected network problem occurred ({type(exc).__name__}).",
        "Try again. If it repeats, contact the service maintainer.")


def bad_response_error(problem: str) -> ServiceError:
    return ServiceError(
        BAD_RESPONSE, "The service's reply was incomplete",
        "The service answered, but its reply was missing information or did not "
        f"match this request ({problem}). It is not shown as a result.",
        "Try again. If it repeats, the service and this page are out of step: tell "
        "the service maintainer.")


def update_failure_streak(previous: int, result: CallResult) -> int:
    """Consecutive transport failures (cold start / outage). Any answer resets it."""
    if result.ok or result.error is None or result.error.kind not in TRANSPORT_KINDS:
        return 0
    return previous + 1


# ---------------------------------------------------------------------------
# Response validation (plain-Python mirror of shared/schemas.py)
# ---------------------------------------------------------------------------
def validate_predict(data: Any, endpoint: str, request_id: Optional[str]) -> Optional[str]:
    """Return a problem description, or None when ``data`` is a usable PredictResponse."""
    if not isinstance(data, dict):
        return "reply was not a JSON object"
    missing = [f for f in PREDICT_FIELDS if f not in data]
    if missing:
        return "missing " + ", ".join(missing)
    if data["logged"] is not True:
        return "reply was not marked as logged"
    if data["label"] not in ("ham", "spam"):
        return "unknown label"
    if data["endpoint"] != endpoint:
        return "reply came from a different endpoint"
    if request_id is not None and str(data["request_id"]) != str(request_id):
        return "reply belongs to a different request"
    try:
        float(data["spam_probability"])
        float(data["latency_ms"])
    except (TypeError, ValueError):
        return "non-numeric probability or latency"
    return None


def validate_batch(data: Any, models: str, n_texts: int) -> Optional[str]:
    if not isinstance(data, dict):
        return "reply was not a JSON object"
    wanted = {"fine_tuned": ("fine_tuned",), "zero_shot": ("zero_shot",),
              "both": ("fine_tuned", "zero_shot")}.get(models, ())
    for key in wanted:
        summary = data.get(key)
        if not isinstance(summary, dict):
            return f"missing {key} summary"
        missing = [f for f in BATCH_SUMMARY_FIELDS if f not in summary]
        if missing:
            return f"{key} summary missing " + ", ".join(missing)
    preds = data.get("predictions")
    if not isinstance(preds, list):
        return "missing predictions"
    for key in wanted:
        if int(data[key].get("n", -1)) != n_texts:
            return f"{key} summary covers {data[key].get('n')} messages, expected {n_texts}"
    for p in preds:
        if not isinstance(p, dict) or p.get("logged") is not True:
            return "a prediction was not marked as logged"
    return None


def validate_metrics(data: Any) -> Optional[str]:
    """Return a problem description, or None when ``data`` is a usable MetricsResponse."""
    if not isinstance(data, dict):
        return "reply was not a JSON object"
    missing = [f for f in METRICS_FIELDS if f not in data]
    if missing:
        return "missing " + ", ".join(missing)
    if not isinstance(data["endpoints"], list):
        return "endpoints was not a list"
    for row in data["endpoints"]:
        if not isinstance(row, dict):
            return "an endpoint entry was not a JSON object"
        gone = [f for f in ENDPOINT_METRICS_FIELDS if f not in row]
        if gone:
            return "endpoint entry missing " + ", ".join(gone)
        if row["endpoint"] not in PREDICT_ENDPOINTS:
            return "unknown endpoint in metrics"
        if int(row["n_predictions"]) < 0:
            return "negative prediction count"
        for key in ("latency_ms_p50", "latency_ms_p95", "spam_rate"):
            if row.get(key) is not None:
                float(row[key])
    return None


def validate_health(data: Any) -> Optional[str]:
    if not isinstance(data, dict) or data.get("status") not in ("ok", "degraded"):
        return "unexpected health reply"
    return None


def describe_health(result: CallResult) -> Tuple[str, str]:
    """Return (level, message); level is one of 'ok', 'warning', 'error'."""
    if not result.ok:
        err = result.error
        level = "warning" if err and err.kind == COLD_START else "error"
        return level, f"{err.title}. {err.next_step}" if err else "Status unknown."
    data = result.data or {}
    problems = []
    for key, name in (("fine_tuned", "fine-tuned model"), ("zero_shot", "zero-shot model")):
        status = data.get(key) or {}
        if not status.get("loaded"):
            problems.append(f"the {name} is not loaded")
    if data.get("supabase") is False:
        problems.append("the results database is unreachable, so predictions will be "
                        "withheld (they cannot be logged)")
    if data.get("status") == "ok" and not problems:
        return "ok", "Service is up and both models are loaded."
    return "warning", "Service is up but degraded: " + "; ".join(problems or ["reported 'degraded'"]) + "."


def new_request_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class ApiClient:
    """Live client. ``http`` is anything with ``request(method, url, json=, timeout=)``."""

    is_mock = False

    def __init__(self, base_url: str, http: Any = None,
                 timeout: Tuple[float, float] = (5.0, 60.0),
                 health_timeout: Tuple[float, float] = (5.0, 15.0),
                 clock: Callable[[], float] = time.perf_counter):
        self.base_url = base_url.rstrip("/")
        self.http = http if http is not None else requests
        self.timeout = timeout
        self.health_timeout = health_timeout
        self.clock = clock

    def _call(self, method: str, path: str, endpoint: str,
              payload: Optional[dict], timeout: Tuple[float, float],
              consecutive_failures: int,
              validator: Callable[[Any], Optional[str]]) -> CallResult:
        start = self.clock()
        try:
            resp = self.http.request(method, f"{self.base_url}{path}", json=payload,
                                     timeout=timeout)
        except requests.RequestException as exc:
            return CallResult(endpoint, ok=False,
                              error=classify_exception(exc, consecutive_failures),
                              round_trip_ms=(self.clock() - start) * 1000.0)
        rtt = (self.clock() - start) * 1000.0
        try:
            body = resp.json()
        except ValueError:
            body = None
        if not 200 <= resp.status_code < 300:
            return CallResult(endpoint, ok=False, round_trip_ms=rtt,
                              error=classify_http_error(resp.status_code, body,
                                                        consecutive_failures))
        try:
            problem = validator(body)
        except (TypeError, ValueError, KeyError, AttributeError):
            problem = "reply had unexpected value types"
        if problem:
            return CallResult(endpoint, ok=False, round_trip_ms=rtt,
                              error=bad_response_error(problem))
        return CallResult(endpoint, ok=True, data=body, round_trip_ms=rtt)

    def health(self, consecutive_failures: int = 0) -> CallResult:
        return self._call("GET", "/healthz", "healthz", None, self.health_timeout,
                          consecutive_failures, validate_health)

    def metrics(self, consecutive_failures: int = 0) -> CallResult:
        """GET /metrics: aggregates the service computes from its prediction log."""
        return self._call("GET", "/metrics", "metrics", None, self.health_timeout,
                          consecutive_failures, validate_metrics)

    def predict(self, text: str, request_id: str, source: str = "ui_try_it",
                consecutive_failures: int = 0) -> CallResult:
        return self._predict("/predict", "predict", text, request_id, source,
                             consecutive_failures)

    def predict_zero_shot(self, text: str, request_id: str, source: str = "ui_try_it",
                          consecutive_failures: int = 0) -> CallResult:
        return self._predict("/predict_zero_shot", "predict_zero_shot", text,
                             request_id, source, consecutive_failures)

    def _predict(self, path, endpoint, text, request_id, source, consecutive_failures):
        payload = {"text": text, "request_id": request_id, "source": source}
        return self._call("POST", path, endpoint, payload, self.timeout,
                          consecutive_failures,
                          lambda body: validate_predict(body, endpoint, request_id))

    def predict_batch(self, texts: List[str], source: str = "ui_cost_batch",
                      models: str = "both", consecutive_failures: int = 0) -> CallResult:
        payload = {"texts": list(texts), "models": models, "source": source}
        return self._call("POST", "/predict_batch", "predict_batch", payload,
                          (self.timeout[0], max(self.timeout[1], 120.0)),
                          consecutive_failures,
                          lambda body: validate_batch(body, models, len(texts)))


def predict_pair(client: Any, text: str, consecutive_failures: int = 0,
                 request_id: Optional[str] = None, source: str = "ui_try_it"
                 ) -> Tuple[CallResult, CallResult, int, str]:
    """Call /predict then /predict_zero_shot with ONE shared request_id.

    If the first call shows the service is unreachable, the second is not sent
    (it would only fail the same way after another long wait).
    Returns (fine_tuned_result, zero_shot_result, new_failure_streak, request_id).
    """
    rid = request_id or new_request_id()
    ft = client.predict(text, rid, source=source, consecutive_failures=consecutive_failures)
    streak = update_failure_streak(consecutive_failures, ft)
    if not ft.ok and ft.error is not None and ft.error.kind in TRANSPORT_KINDS:
        zs = CallResult("predict_zero_shot", ok=False, is_mock=ft.is_mock,
                        error=ServiceError(
                            ft.error.kind, "Not attempted",
                            "The zero-shot model was not called because the service "
                            "could not be reached for the first model.",
                            ft.error.next_step, simulated=ft.error.simulated))
        return ft, zs, streak, rid
    zs = client.predict_zero_shot(text, rid, source=source, consecutive_failures=streak)
    streak = update_failure_streak(streak, zs)
    return ft, zs, streak, rid
