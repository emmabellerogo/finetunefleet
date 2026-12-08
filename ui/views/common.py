"""Shared Streamlit helpers: mock banners, error boxes, clients, leaderboard loading."""
from __future__ import annotations

from typing import Optional, Tuple

import streamlit as st

from api_client import COLD_START, ApiClient, ServiceError
from ui_config import UiConfig
from data_access import (
    Leaderboard,
    build_leaderboard,
    describe_db_error,
    fetch_tables,
    make_anon_client,
    utc_now,
)
from mock_data import MockApiClient, mock_tables

STREAK_KEY = "api_fail_streak"
SIMULATE_KEY = "mock_simulate"


def mock_tab_banner(cfg: UiConfig, part: str) -> None:
    """Per-tab MOCK MODE reminder. ``part`` is 'api', 'db' or 'any'."""
    is_mock = {"api": cfg.api_mock, "db": cfg.db_mock, "any": cfg.any_mock}[part]
    if is_mock:
        st.warning(
            "**MOCK MODE** on this screen: the values below are made-up demo data "
            "(labelled MOCK), not real model output or real results."
        )


def show_error(err: ServiceError, context: str = "") -> None:
    prefix = "MOCK SIMULATION (not a real failure): " if err.simulated else ""
    where = f"{context}: " if context else ""
    body = (f"**{prefix}{where}{err.title}.** {err.what_happened}\n\n"
            f"**What to do next:** {err.next_step}")
    (st.warning if err.kind == COLD_START else st.error)(body)
    tech = []
    if err.status_code is not None:
        tech.append(f"HTTP status {err.status_code}")
    if err.error_code:
        tech.append(f"error_code {err.error_code}")
    tech.append(f"category {err.kind}")
    if err.detail:
        tech.append(f"service detail: {err.detail}")
    st.caption("Technical details: " + "; ".join(tech))


def get_api_client(cfg: UiConfig):
    if cfg.api_mock:
        return MockApiClient(st.session_state.get(SIMULATE_KEY, "none"))
    return ApiClient(cfg.api_url)


def failure_streak() -> int:
    return int(st.session_state.get(STREAK_KEY, 0))


def set_failure_streak(value: int) -> None:
    st.session_state[STREAK_KEY] = int(value)


@st.cache_resource(show_spinner=False)
def _anon_client(url: str, anon_key: str):
    return make_anon_client(url, anon_key)


BOARD_KEY = "leaderboard_state"


def load_leaderboard(cfg: UiConfig, force: bool = False
                     ) -> Tuple[Optional[Leaderboard], Optional[str], object]:
    """Return (board, error_message, fetched_at). Never substitutes mock for live."""
    state = st.session_state.get(BOARD_KEY)
    if state is not None and not force:
        return state
    fetched_at = utc_now()
    if cfg.db_mock:
        result = (build_leaderboard(mock_tables(), source="mock"), None, fetched_at)
    else:
        try:
            client = _anon_client(cfg.supabase_url, cfg.supabase_anon_key)
            board = build_leaderboard(fetch_tables(client), source="supabase")
            result = (board, None, fetched_at)
        except Exception as exc:  # noqa: BLE001 - any read failure is reported, not hidden
            result = (None, describe_db_error(exc), fetched_at)
    st.session_state[BOARD_KEY] = result
    return result


_ARROW_OK: Optional[bool] = None


def _arrow_available() -> bool:
    global _ARROW_OK
    if _ARROW_OK is None:
        try:
            import pyarrow  # noqa: F401
            _ARROW_OK = True
        except Exception:  # noqa: BLE001 - e.g. a pyarrow/numpy version mismatch
            _ARROW_OK = False
    return _ARROW_OK


def show_table(df, column_config=None, hide_index: bool = True) -> None:
    """st.dataframe (click-to-sort) when pyarrow works, else an escaped HTML table."""
    if _arrow_available():
        st.dataframe(df, use_container_width=True, hide_index=hide_index,
                     column_config=column_config)
        return
    html = df.to_html(index=not hide_index, escape=True, na_rep="n/a",
                      float_format=lambda v: f"{v:.3f}", border=0)
    st.markdown(html, unsafe_allow_html=True)


def fmt_time(dt) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC") if dt else "unknown"
