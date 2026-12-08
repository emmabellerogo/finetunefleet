"""Experiment Leaderboard tab: validation leaderboard, final test results, paired comparisons."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from data_access import METRICS, NO_DIFFERENCE, SPLIT_LABELS, sort_board
from ui_config import UiConfig
from views.common import fmt_time, load_leaderboard, mock_tab_banner, show_table

_NUMBER_COLS = {label: st.column_config.NumberColumn(label, format="%.3f") for _, label in METRICS}


def _table(df: pd.DataFrame, sort_by: str, ascending: bool) -> None:
    if df.empty:
        st.info("No rows published for this split yet.")
        return
    show_table(sort_board(df, sort_by, ascending), column_config=_NUMBER_COLS)


def _comparisons(comps: pd.DataFrame, split: str) -> None:
    if comps.empty or "Split" not in comps.columns:
        st.caption("No paired comparisons published for this split.")
        return
    rows = comps[comps["Split"] == split]
    if rows.empty:
        st.caption("No paired comparisons published for this split.")
        return
    show_table(rows.drop(columns=["Split"]))
    for _, r in rows.iterrows():
        if r["Verdict"] == NO_DIFFERENCE:
            st.warning(
                f"**{r['Run A']} vs {r['Run B']}: {NO_DIFFERENCE.lower()}.** The "
                f"difference in {r['Metric']} is {r['Difference (A - B)']:+.3f} with a 95% "
                f"interval of {r['95% CI (paired bootstrap)']}, which includes 0. These two "
                "cannot be told apart on this data. That is not proof they are equivalent."
            )


def render(cfg: UiConfig) -> None:
    mock_tab_banner(cfg, "db")
    st.header("Experiment leaderboard")
    st.write(
        "Every model configuration we tried, scored on messages it never trained on. "
        "**Spam F1** is the main score: it balances catching spam (recall) against not "
        "flagging genuine messages (precision). Each score has a 95% bootstrap "
        "interval in brackets, showing how much it could move with a different sample "
        "of messages."
    )

    c1, c2, c3 = st.columns([2, 1, 1])
    sort_by = c1.selectbox("Sort by", [label for _, label in METRICS], index=0, key="lb_sort")
    ascending = c2.radio("Order", ["Highest first", "Lowest first"], key="lb_order",
                         horizontal=True) == "Lowest first"
    refresh = c3.button("Reload results", key="lb_refresh")

    board, error, fetched_at = load_leaderboard(cfg, force=refresh)
    if error:
        st.error(
            f"**The leaderboard could not be loaded.** {error} No results are shown "
            "rather than old or made-up ones.\n\n**What to do next:** press "
            "**Reload results** in a minute. If it keeps failing, tell the person who "
            "maintains the results database."
        )
        st.caption(f"Last attempt: {fmt_time(fetched_at)}")
        return

    source = "MOCK data" if board.source == "mock" else "Supabase (read-only public key)"
    st.caption(
        f"Data as of {fmt_time(board.as_of)} (newest row in the results). Loaded "
        f"{fmt_time(fetched_at)} from {source}. Selected run: "
        f"`{board.selected_run or 'none yet'}`."
    )
    st.info(
        "**How the model was chosen:** only the validation spam F1 was used to pick the "
        "winning configuration. Test results come after each choice and are shown "
        "separately below. The test split was first scored on 2026-12-07 for the earlier "
        "BERT-Mini selection; the DistilBERT test result is a second, pre-registered use of "
        "it, not a first untouched test. BERT-Mini rows are supplementary history. Do not compare runs by whether their intervals overlap; use "
        "the paired comparisons, which test the difference directly."
    )

    st.subheader("1. Validation leaderboard (used to choose the model)")
    _table(board.split("validation"), sort_by, ascending)
    _comparisons(board.comparisons, "validation")

    st.subheader("2. Final test results (held-out, scored only after choosing)")
    st.caption(SPLIT_LABELS["test"] + ". Scored here: the selected fine-tuned run, the "
               "zero-shot baseline, and a separately labelled zero-shot diagnostic (the same "
               "model with a threshold tuned on validation). The diagnostic is shown for "
               "context only; it is not the baseline and was not used to choose anything.")
    _table(board.split("test"), sort_by, ascending)
    _comparisons(board.comparisons, "test")

    if not board.split("adversarial_local").empty:
        st.subheader("3. " + SPLIT_LABELS["adversarial_local"])
        _table(board.split("adversarial_local"), sort_by, ascending)
        _comparisons(board.comparisons, "adversarial_local")

    with st.expander("How to read the paired comparisons"):
        st.markdown(
            "- Both models are scored on the **same** resampled sets of messages "
            "(a paired bootstrap), and we look at the difference A minus B.\n"
            "- If the 95% interval of that difference **excludes 0**, one model is "
            "detectably better on this data.\n"
            f"- If it **includes 0**: *{NO_DIFFERENCE.lower()}*. That never means the "
            "models are equivalent; it means this test set is too small to tell.\n"
            "- Two runs whose own intervals overlap can still differ detectably, so "
            "overlap alone is not used to judge."
        )
