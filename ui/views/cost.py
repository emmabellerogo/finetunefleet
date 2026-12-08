"""Cost & Latency tab: run a fixed batch, then compare against an assumed frontier-LLM cost."""
from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from api_client import CallResult
from content import cost_assumptions as A
from content.fixed_batch import FIXED_BATCH, FIXED_BATCH_VERSION
from cost_model import (
    compute_seconds_per_month,
    fmt_usd,
    frontier_monthly_cost,
    mean_message_tokens,
    metrics_rows,
)
from ui_config import UiConfig
from api_client import update_failure_streak
from views.common import (
    show_table,
    failure_streak,
    fmt_time,
    get_api_client,
    mock_tab_banner,
    set_failure_streak,
    show_error,
)

STATE_KEY = "cost_batch_result"
NOT_SET = A.ASSUMPTION_NOT_SET
RETRY_FLAG = "cost_retry_requested"
METRICS_KEY = "cost_metrics_result"
METRICS_RETRY_FLAG = "cost_metrics_retry_requested"


def _request_retry() -> None:
    st.session_state[RETRY_FLAG] = True


def _f(value) -> Optional[float]:
    return None if value is None else float(value)


def _status(value, file_value) -> str:
    if value is None or value == "":
        return NOT_SET
    if file_value is not None and value == file_value:
        return "from the project's assumptions file"
    if file_value is None:
        return "entered on this page (this session only)"
    return "changed on this page (this session only)"


def _run_batch(cfg: UiConfig) -> None:
    st.session_state.pop(STATE_KEY, None)  # never leave an old run looking current
    client = get_api_client(cfg)
    with st.spinner(f"Sending the fixed batch of {len(FIXED_BATCH)} messages to both models..."):
        res = client.predict_batch(FIXED_BATCH, source="ui_cost_batch", models="both",
                                   consecutive_failures=failure_streak())
    set_failure_streak(update_failure_streak(failure_streak(), res))
    st.session_state[STATE_KEY] = res


def _latency_table(res: CallResult) -> pd.DataFrame:
    rows = []
    for key, name in (("fine_tuned", "Fine-tuned small model"), ("zero_shot", "Zero-shot baseline")):
        s = res.data.get(key)
        if not s:
            continue
        rows.append({
            "Model": ("MOCK - " if res.is_mock else "") + name,
            "Run": s["run_name"],
            "Messages": s["n"],
            "Mean server time per message (ms)": round(float(s["mean_latency_ms"]), 1),
            "95th percentile (ms)": round(float(s["p95_latency_ms"]), 1),
            "Total server time (ms)": round(float(s["total_latency_ms"]), 1),
            "Flagged as spam": s["n_spam"],
            "source": "mock" if res.is_mock else "live API",
        })
    return pd.DataFrame(rows)


def _per_message(res: CallResult) -> Optional[pd.DataFrame]:
    preds = res.data.get("predictions") or []
    by_ep = {"predict": [], "predict_zero_shot": []}
    for p in preds:
        by_ep.setdefault(p.get("endpoint"), []).append(p)
    n = len(FIXED_BATCH)
    if len(by_ep["predict"]) != n or len(by_ep["predict_zero_shot"]) != n:
        return None
    return pd.DataFrame({
        "Message (synthetic)": FIXED_BATCH,
        "Fine-tuned": [p["label"] for p in by_ep["predict"]],
        "Fine-tuned spam prob.": [round(float(p["spam_probability"]), 3) for p in by_ep["predict"]],
        "Zero-shot": [p["label"] for p in by_ep["predict_zero_shot"]],
        "Zero-shot spam prob.": [round(float(p["spam_probability"]), 3) for p in by_ep["predict_zero_shot"]],
    })


def _request_metrics_retry() -> None:
    st.session_state[METRICS_RETRY_FLAG] = True


def _load_metrics(cfg: UiConfig) -> None:
    st.session_state.pop(METRICS_KEY, None)  # a failed reload must not leave old numbers up
    client = get_api_client(cfg)
    with st.spinner("Asking the service for its prediction-log aggregates..."):
        res = client.metrics(consecutive_failures=failure_streak())
    set_failure_streak(update_failure_streak(failure_streak(), res))
    st.session_state[METRICS_KEY] = res


def _render_aggregates(cfg: UiConfig) -> None:
    st.subheader("2. What the service has logged so far")
    st.write(
        "Totals the prediction service computes from its own prediction log. Every "
        "prediction it returns is logged (message text is never stored), so these cover "
        "all traffic in the window: Try It, fixed-batch runs from this tab, and any direct "
        "API calls. They are not limited to your session."
    )
    load = st.button("Load logged aggregates", key="metrics_load")
    retry = st.session_state.pop(METRICS_RETRY_FLAG, False)
    if load or retry:
        _load_metrics(cfg)
    res: Optional[CallResult] = st.session_state.get(METRICS_KEY)
    if res is None:
        st.caption("Not loaded yet in this session. Each load asks the service again.")
        return
    if not res.ok:
        show_error(res.error, "Aggregates not loaded")
        st.button("Try again", key="metrics_retry", on_click=_request_metrics_retry)
        return
    rows = metrics_rows(res.data, res.is_mock)
    if not rows:
        st.info("The service returned no per-model aggregates.")
    else:
        show_table(pd.DataFrame(rows))
    window = res.data.get("window", "unknown window")
    st.caption(
        f"Source: {'MOCK data, not the service' if res.is_mock else 'GET /metrics on the live API'}. "
        f"Window: {window}, newest first, across all models and request sources. "
        f"Fetched at {fmt_time(res.completed_at)}. Service uptime when fetched: "
        f"{float(res.data.get('uptime_s', 0)):,.0f} s. Server times are measured inside the "
        "service, so they exclude network and wake-up time."
    )
    if res.is_mock:
        st.caption("MOCK: these aggregates are made up. Nothing is logged in mock mode.")


def render(cfg: UiConfig) -> None:
    mock_tab_banner(cfg, "api")
    st.header("Cost & latency")
    st.write(
        "What would it cost, and how fast is it, to check every message your SMS form "
        "receives? Below we time both models on the same fixed set of "
        f"{len(FIXED_BATCH)} messages, then estimate what sending the same volume to a "
        "large hosted AI model (a 'frontier LLM') would cost, using the assumptions "
        "shown next to each number."
    )

    # ---------------- Part 1: measured latency ----------------
    st.subheader("1. Measured speed on a fixed batch")
    with st.expander(f"See the {len(FIXED_BATCH)} messages in the batch ({FIXED_BATCH_VERSION})"):
        st.caption("All messages are synthetic, written for this demo. None come from "
                   "real people or from the training data.")
        show_table(pd.DataFrame({"Message": FIXED_BATCH}))

    run = st.button("Run the fixed batch", type="primary", key="cost_run")
    retry = st.session_state.pop(RETRY_FLAG, False)
    if run or retry:
        _run_batch(cfg)
    state: Optional[CallResult] = st.session_state.get(STATE_KEY)

    mean_ft_ms: Optional[float] = None
    if state is None:
        st.caption("Not run yet in this session. Each run is a fresh live measurement.")
    elif not state.ok:
        show_error(state.error, "Batch not measured")
        st.button("Try again", key="cost_retry", on_click=_request_retry)
    else:
        st.caption(f"Measured at {fmt_time(state.completed_at)}. Server times are measured "
                   "inside the service; the round trip below also includes the network.")
        table = _latency_table(state)
        show_table(table)
        st.caption(f"Round trip for the whole batch from this page: {state.round_trip_ms:,.0f} ms "
                   "(includes network and any wake-up time).")
        if state.is_mock:
            st.caption("MOCK: times above are random demo numbers, not measurements.")
        else:
            st.caption("These batch predictions were logged by the service with source "
                       "'ui_cost_batch'.")
        per_msg = _per_message(state)
        if per_msg is not None:
            with st.expander("Per-message answers"):
                show_table(per_msg)
        ft = state.data.get("fine_tuned")
        mean_ft_ms = float(ft["mean_latency_ms"]) if ft else None

    # ---------------- Part 2: logged prediction aggregates ----------------
    _render_aggregates(cfg)

    # ---------------- Part 3: cost estimate ----------------
    st.subheader("3. Monthly cost estimate for your team")
    st.caption("Change any input. Values you type here apply only to your browser session.")

    c1, c2 = st.columns(2)
    msgs = c1.number_input("Messages your form receives per month", min_value=0,
                           value=int(A.DEFAULT_MESSAGES_PER_MONTH), step=100, key="cost_msgs")
    c1.caption("Default is an illustrative volume, not your real traffic. Edit it.")
    model_name = c2.text_input("Frontier LLM (model name)", value=A.FRONTIER_MODEL_NAME or "",
                               key="cost_model_name", placeholder=NOT_SET)
    price_date = c2.text_input("Date the price was checked", value=A.FRONTIER_PRICE_DATE_CHECKED or "",
                               key="cost_price_date", placeholder=NOT_SET)

    c3, c4, c5 = st.columns(3)
    in_price = c3.number_input("Input price, USD per 1M tokens", min_value=0.0, value=_f(A.FRONTIER_INPUT_USD_PER_MTOK),
                               step=0.05, format="%.4f", key="cost_in_price", placeholder=NOT_SET)
    out_price = c4.number_input("Output price, USD per 1M tokens", min_value=0.0, value=_f(A.FRONTIER_OUTPUT_USD_PER_MTOK),
                                step=0.05, format="%.4f", key="cost_out_price", placeholder=NOT_SET)
    host = c5.number_input("Hosting the small model, USD per month", min_value=0.0, value=_f(A.SELF_HOSTED_MONTHLY_USD),
                           step=1.0, format="%.2f", key="cost_host", placeholder=NOT_SET)

    c6, c7, c8 = st.columns(3)
    overhead = c6.number_input("Prompt instruction tokens per message", min_value=0,
                               value=int(A.PROMPT_OVERHEAD_TOKENS), step=10, key="cost_overhead")
    out_tokens = c7.number_input("Output tokens per message", min_value=0,
                                 value=int(A.OUTPUT_TOKENS_PER_MESSAGE), step=1, key="cost_out_tokens")
    cpt = c8.number_input("Characters per token", min_value=0.5, value=float(A.CHARS_PER_TOKEN),
                          step=0.5, key="cost_cpt")

    msg_tokens = mean_message_tokens(FIXED_BATCH, cpt)
    in_tokens = overhead + msg_tokens
    frontier = frontier_monthly_cost(msgs, in_tokens, out_tokens, in_price, out_price)

    r1, r2, r3 = st.columns(3)
    r1.metric("Frontier LLM, estimated per month", fmt_usd(frontier))
    r1.caption(f"Model: {model_name or NOT_SET} ({A.FRONTIER_PRICING_TIER} pricing); price checked: "
               f"{price_date or NOT_SET}. Source: {A.FRONTIER_PRICE_SOURCE or NOT_SET}. "
               "Price only: this model's accuracy and latency were not measured.")
    r2.metric("Small model hosting per month", fmt_usd(host))
    r2.caption(f"Basis: {A.SELF_HOSTED_BASIS}. Free-plan limits apply (memory, CPU, idle "
               "spin-down).")
    if mean_ft_ms is not None:
        secs = compute_seconds_per_month(msgs, mean_ft_ms)
        r3.metric("Small model compute time per month", f"{secs / 60:,.1f} min")
        r3.caption(f"{msgs:,} messages x {mean_ft_ms:.1f} ms mean server time"
                   + (" (MOCK timing)" if state is not None and state.is_mock else "")
                   + ".")
    else:
        r3.metric("Small model compute time per month", "run the batch first")

    assumptions = pd.DataFrame([
        ("Messages per month", f"{msgs:,}", _status(msgs, A.DEFAULT_MESSAGES_PER_MONTH)),
        ("Frontier LLM model", model_name or NOT_SET, _status(model_name or None, A.FRONTIER_MODEL_NAME)),
        ("Pricing tier", A.FRONTIER_PRICING_TIER, "from the project's assumptions file"),
        ("Input price (USD / 1M tokens)", NOT_SET if in_price is None else f"{in_price:.4f}",
         _status(in_price, A.FRONTIER_INPUT_USD_PER_MTOK)),
        ("Output price (USD / 1M tokens)", NOT_SET if out_price is None else f"{out_price:.4f}",
         _status(out_price, A.FRONTIER_OUTPUT_USD_PER_MTOK)),
        ("Price checked on", price_date or NOT_SET, _status(price_date or None, A.FRONTIER_PRICE_DATE_CHECKED)),
        ("Price source", A.FRONTIER_PRICE_SOURCE or NOT_SET, _status(A.FRONTIER_PRICE_SOURCE, A.FRONTIER_PRICE_SOURCE)),
        ("Prompt instruction tokens", f"{overhead}", "assumption, not measured"),
        ("Message tokens (batch average)", f"{msg_tokens:.1f}", f"batch characters / {cpt:g} chars per token (assumption: rough heuristic)"),
        ("Output tokens per message", f"{out_tokens}", "assumption, not measured"),
        ("Small model hosting (USD / month)", NOT_SET if host is None else f"{host:.2f}",
         _status(host, A.SELF_HOSTED_MONTHLY_USD)),
    ], columns=["Assumption", "Value used", "Where it comes from"])
    show_table(assumptions)

    st.caption(
        "Formula: messages x (input tokens x input price + output tokens x output price) "
        "/ 1,000,000. We did not call a frontier LLM, so its speed and accuracy are not "
        "measured here; only its price is estimated from the assumptions above. Any "
        "value marked 'assumption not yet set' must be filled in from the provider's "
        "current price page before the estimate means anything. " + A.EXCLUDED_FROM_ESTIMATE
    )
