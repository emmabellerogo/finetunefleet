"""Concepts, Model Card and About / Data & privacy tabs (mostly static content)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from content import concepts as C
from data_access import deployed_test_summary
from ui_config import UiConfig
from views.common import fmt_time, load_leaderboard, mock_tab_banner, show_table

MODEL_CARD_PATH = Path(__file__).resolve().parent.parent / "content" / "model_card.md"


def render_concepts(cfg: UiConfig) -> None:
    mock_tab_banner(cfg, "any")
    st.header("Concepts: how language models are pre-trained, and which to use")
    st.write(
        "Before a model is fine-tuned for spam, it is pre-trained on large amounts of "
        "text with a self-supervised objective. The objective shapes what the model is "
        "good at. Notation: $x = (x_1, \\dots, x_T)$ is a token sequence, "
        "$p_\\theta$ the model, $\\mathcal{D}$ the pre-training corpus."
    )
    for obj in C.OBJECTIVES:
        st.subheader(obj["name"])
        st.caption(f"Typical models: {obj['example_models']}")
        st.latex(obj["latex"])
        st.markdown(obj["plain"])
        st.markdown(f"**Tasks it favors:** {obj['favors']}")

    st.subheader("Task suitability matrix")
    matrix = pd.DataFrame.from_dict(C.MATRIX_ROWS, orient="index", columns=C.MATRIX_COLUMNS)
    show_table(matrix, hide_index=False)
    st.caption(C.MATRIX_NOTE)

    st.subheader("Why a fine-tuned small model for this inbox")
    st.write(C.WHY_SMALL_MODEL)

    st.subheader("When prompting a large model with no training (zero-shot) would beat it")
    st.markdown("\n".join(f"- {item}" for item in C.WHEN_ZERO_SHOT_WINS))
    st.markdown("**Where the fine-tuned small model keeps the edge:**")
    st.markdown("\n".join(f"- {item}" for item in C.WHEN_FINE_TUNED_WINS))
    st.info(C.HONESTY_NOTE)


def render_model_card(cfg: UiConfig) -> None:
    mock_tab_banner(cfg, "db")
    st.header("Model card")
    board, error, fetched_at = load_leaderboard(cfg)
    with st.container(border=True):
        st.markdown("**Live published results for the deployed model (test split)**")
        if error:
            st.error(f"Could not load published results: {error} Nothing is shown "
                     "instead. Try **Reload results** on the Leaderboard tab.")
        else:
            summary = deployed_test_summary(board, "fine_tuned")
            if summary is None:
                st.caption("No test-split result for a deployed fine-tuned model has "
                           "been published yet (pending).")
            else:
                tag = " (MOCK)" if board.source == "mock" else ""
                st.markdown(
                    f"Run `{summary['run_name']}`{tag}, {summary['n_examples']} test messages, "
                    f"data as of {fmt_time(board.as_of)}:\n"
                    + "\n".join(f"- {k}: {v}" for k, v in summary.items()
                                if k not in ("run_name", "n_examples"))
                )
    try:
        st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    except OSError:
        st.error("The model card file could not be read.")


def render_about(cfg: UiConfig) -> None:
    mock_tab_banner(cfg, "any")
    st.header("About, data & privacy")
    st.markdown(
        "**What this is.** FleetDeck is the front end of FineTuneFleet: a small "
        "language model fine-tuned to sort incoming SMS messages from a public form into "
        "spam and genuine messages, shown next to a zero-shot baseline.\n\n"
        "**How it is built.** This page (Streamlit) sends messages to a separate "
        "prediction service over HTTPS. The models run only in that service; this page "
        "contains no model. Published experiment results are read directly from the "
        "results database with a public, read-only key.\n\n"
        "**What is stored when you press Check.**\n"
        "- Your message text is **not stored** anywhere: not in the database, not in "
        "logs.\n"
        "- The service logs each prediction with a **keyed hash** (a fingerprint that "
        "cannot be reversed without a secret key held only by the service), the "
        "message length, the label, the spam probability, the time taken, which model "
        "answered, and where the request came from (Try It or the cost batch).\n"
        "- If that log row cannot be written, the service withholds the prediction "
        "instead of returning an unlogged answer.\n\n"
        "**What this page can access.** Only a public read-only key that can read the "
        "published summary tables (dataset versions, experiments, evaluation results, "
        "model comparisons). It cannot read the logged predictions or the training "
        "messages, and it cannot write anything.\n\n"
        "**Training data.** The public SMS Spam Collection (UCI, CC BY 4.0). See the "
        "Model card tab for limitations.\n\n"
        "**Mock mode.** When the service or database is not configured, the page runs "
        "on labelled MOCK demo values and shows a MOCK MODE banner. It never switches to "
        "mock data because a configured service is failing; failures are reported as "
        "failures."
    )
