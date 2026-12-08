"""Pure cost / latency arithmetic for the Cost & Latency tab (no Streamlit)."""
from __future__ import annotations

from typing import List, Optional


def estimate_tokens(text: str, chars_per_token: float) -> float:
    if chars_per_token <= 0:
        raise ValueError("chars_per_token must be positive")
    return len(text) / chars_per_token


def mean_message_tokens(texts: List[str], chars_per_token: float) -> float:
    if not texts:
        return 0.0
    return sum(estimate_tokens(t, chars_per_token) for t in texts) / len(texts)


def frontier_monthly_cost(messages_per_month: float, input_tokens_per_message: float,
                          output_tokens_per_message: float,
                          input_usd_per_mtok: Optional[float],
                          output_usd_per_mtok: Optional[float]) -> Optional[float]:
    """Estimated USD/month for sending every message to a prompted frontier LLM.

    Returns None when either price assumption is not set (never guesses).
    """
    if input_usd_per_mtok is None or output_usd_per_mtok is None:
        return None
    per_message = (input_tokens_per_message * input_usd_per_mtok
                   + output_tokens_per_message * output_usd_per_mtok) / 1_000_000
    return messages_per_month * per_message


def compute_seconds_per_month(messages_per_month: float, mean_latency_ms: float) -> float:
    return messages_per_month * mean_latency_ms / 1000.0


ENDPOINT_NAMES = {"predict": "Fine-tuned small model", "predict_zero_shot": "Zero-shot baseline"}


def _num(value, digits: int) -> Optional[float]:
    return None if value is None else round(float(value), digits)


def metrics_rows(data: dict, is_mock: bool) -> List[dict]:
    """Display rows for GET /metrics (already validated by api_client.validate_metrics).

    Values are copied from the service's reply, never recomputed or filled in:
    a missing aggregate stays None (shown as n/a).
    """
    rows = []
    for e in data.get("endpoints", []):
        name = ENDPOINT_NAMES.get(e["endpoint"], e["endpoint"])
        rate = e.get("spam_rate")
        rows.append({
            "Model": ("MOCK - " if is_mock else "") + name,
            "Run": e.get("run_name") or "unknown",
            "Logged predictions in window": int(e["n_predictions"]),
            "Median server time (ms)": _num(e.get("latency_ms_p50"), 1),
            "95th percentile (ms)": _num(e.get("latency_ms_p95"), 1),
            "Share labelled spam": None if rate is None else f"{float(rate):.0%}",
            "source": "mock" if is_mock else "live API /metrics (prediction log)",
        })
    return rows


def fmt_usd(value: Optional[float]) -> str:
    if value is None:
        return "assumption not yet set"
    if value == 0:
        return "$0.00"
    if value < 0.01:
        return f"${value:.4f}"
    return f"${value:,.2f}"
