"""FleetDeck: Streamlit front end for FineTuneFleet (SMS spam triage).

A THIN client. Predictions are HTTPS calls to the FastAPI service; published
results are read from Supabase with the public anon key through the query
builder. No model code, no SQL, and no privileged database key in this tier.

Secrets (st.secrets; see .streamlit/secrets.toml.example):
    API_URL, SUPABASE_URL, SUPABASE_ANON_KEY
Missing secrets, or FTF_UI_MOCK=1, run the affected screens on labelled MOCK
data with a MOCK MODE banner.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_UI_DIR = str(Path(__file__).resolve().parent)
if _UI_DIR not in sys.path:
    sys.path.insert(0, _UI_DIR)

import streamlit as st  # noqa: E402

from api_client import describe_health, update_failure_streak  # noqa: E402
from mock_data import SIMULATIONS  # noqa: E402
from ui_config import SECRET_KEYS, resolve_config  # noqa: E402
from views import cost, leaderboard, static_tabs, try_it  # noqa: E402
from views.common import (  # noqa: E402
    SIMULATE_KEY,
    failure_streak,
    fmt_time,
    get_api_client,
    set_failure_streak,
)

TAB_NAMES = ["Try It", "Experiment Leaderboard", "Cost & Latency", "Concepts", "Model Card",
             "About & Privacy"]


def read_secrets() -> dict:
    """Read only the three UI secrets. Never raises; never prints values."""
    out = {}
    try:
        if not st.secrets.load_if_toml_exists():
            return out
    except Exception:  # noqa: BLE001 - a malformed file is treated as missing
        return out
    for key in SECRET_KEYS:
        try:
            value = st.secrets.get(key)
        except Exception:  # noqa: BLE001
            value = None
        if value:
            out[key] = str(value)
    return out


def sidebar(cfg) -> None:
    with st.sidebar:
        st.header("Service status")
        check = st.button("Check service now", key="health_check")
        if check or "health_result" not in st.session_state:
            res = get_api_client(cfg).health(consecutive_failures=failure_streak())
            set_failure_streak(update_failure_streak(failure_streak(), res))
            st.session_state["health_result"] = res
        res = st.session_state["health_result"]
        level, message = describe_health(res)
        if res.is_mock:
            message = "MOCK: " + message
        {"ok": st.success, "warning": st.warning, "error": st.error}[level](message)
        st.caption(f"Checked {fmt_time(res.completed_at)}. A check also wakes a sleeping service.")

        if cfg.api_mock:
            st.divider()
            st.subheader("Mock mode: simulate a failure")
            st.selectbox("Simulated service behaviour", list(SIMULATIONS),
                         format_func=SIMULATIONS.get, key=SIMULATE_KEY)
            st.caption("Lets you see each error message without a live service.")


def main() -> None:
    st.set_page_config(page_title="FleetDeck: SMS spam triage", layout="wide")
    cfg = resolve_config(read_secrets(), os.environ)

    st.title("FleetDeck: SMS spam triage")
    st.caption("Sorts messages from your public SMS form into likely spam and genuine "
               "messages, and shows how the model was chosen and what it costs to run.")
    banner = cfg.banner_text()
    if banner:
        st.error(banner)

    sidebar(cfg)

    tabs = st.tabs(TAB_NAMES)
    with tabs[0]:
        try_it.render(cfg)
    with tabs[1]:
        leaderboard.render(cfg)
    with tabs[2]:
        cost.render(cfg)
    with tabs[3]:
        static_tabs.render_concepts(cfg)
    with tabs[4]:
        static_tabs.render_model_card(cfg)
    with tabs[5]:
        static_tabs.render_about(cfg)


main()
