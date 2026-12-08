"""Mock-mode selection/labelling, leaderboard statistics wording, cost arithmetic."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
if str(UI_DIR) not in sys.path:
    sys.path.insert(0, str(UI_DIR))

import cost_model  # noqa: E402
import data_access as da  # noqa: E402
import mock_data as md  # noqa: E402
from content import cost_assumptions, fixed_batch  # noqa: E402
from ui_config import resolve_config  # noqa: E402

LIVE = {"API_URL": "https://api.example.test", "SUPABASE_URL": "https://abc.supabase.co",
        "SUPABASE_ANON_KEY": "aaa.bbb.ccc"}


# ---------------------------------------------------------------------------
# Mock-mode selection
# ---------------------------------------------------------------------------
def test_all_secrets_present_means_live_with_no_banner():
    cfg = resolve_config(LIVE, {})
    assert not cfg.api_mock and not cfg.db_mock
    assert cfg.banner_text() is None


def test_missing_secrets_means_mock_with_reason():
    cfg = resolve_config({}, {})
    assert cfg.api_mock and cfg.db_mock
    text = cfg.banner_text()
    assert text.startswith("MOCK MODE")
    assert "API_URL is not set" in text


def test_partial_secrets_mock_only_the_missing_backend():
    cfg = resolve_config({"API_URL": LIVE["API_URL"]}, {})
    assert not cfg.api_mock and cfg.db_mock
    assert "experiment results" in cfg.banner_text()


def test_placeholder_values_from_example_are_treated_as_missing():
    example = {"API_URL": "https://your-service.onrender.com",
               "SUPABASE_URL": "https://your-project-ref.supabase.co",
               "SUPABASE_ANON_KEY": "your-anon-key"}
    cfg = resolve_config(example, {})
    assert cfg.all_mock
    assert "placeholder" in cfg.banner_text()


@pytest.mark.parametrize("flag", ["1", "true", "YES"])
def test_env_flag_forces_mock_even_with_secrets(flag):
    cfg = resolve_config(LIVE, {"FTF_UI_MOCK": flag})
    assert cfg.all_mock and "FTF_UI_MOCK=1" in cfg.banner_text()


def test_anon_key_not_in_repr():
    assert LIVE["SUPABASE_ANON_KEY"] not in repr(resolve_config(LIVE, {}))


# ---------------------------------------------------------------------------
# Mock labelling
# ---------------------------------------------------------------------------
def test_mock_predictions_are_labelled_mock():
    c = md.MockApiClient()
    ft = c.predict("WIN a FREE prize", "rid")
    zs = c.predict_zero_shot("hello there", "rid")
    for res in (ft, zs):
        assert res.ok and res.is_mock
        assert res.data["run_name"].startswith(md.MOCK_PREFIX)
        assert res.data["source"] == "mock"
        assert res.data["model_id"] == md.MOCK_MODEL_ID


def test_mock_batch_is_labelled_and_matches_contract():
    res = md.MockApiClient().predict_batch(fixed_batch.FIXED_BATCH)
    assert res.ok and res.is_mock
    assert res.data["fine_tuned"]["run_name"].startswith(md.MOCK_PREFIX)
    assert res.data["zero_shot"]["n"] == len(fixed_batch.FIXED_BATCH)


@pytest.mark.parametrize("sim,kind", [("cold_start", "cold_start"), ("timeout", "cold_start"),
                                      ("outage", "outage"),
                                      ("logging_unavailable", "api_error"),
                                      ("invalid_input", "invalid_input")])
def test_mock_simulations_are_marked_simulated(sim, kind):
    res = md.MockApiClient(sim).predict("x", "rid")
    assert not res.ok and res.data is None
    assert res.error.kind == kind and res.error.simulated


def test_mock_leaderboard_rows_all_marked_mock():
    board = da.build_leaderboard(md.mock_tables(), source="mock")
    for split in ("validation", "test"):
        df = board.split(split)
        assert not df.empty
        assert set(df["source"]) == {"mock"}
        assert all(name.startswith(md.MOCK_PREFIX) for name in df["Run"])
    assert set(board.comparisons["source"]) == {"mock"}


# ---------------------------------------------------------------------------
# Statistics wording
# ---------------------------------------------------------------------------
def test_ci_containing_zero_is_no_detectable_difference_never_equivalent():
    d = da.describe_comparison(0.01, -0.02, 0.04, "A", "B")
    assert d["verdict"] == "No detectable difference at this sample size"
    assert "not mean they are equivalent" in d["sentence"]
    assert "equivalent" not in d["verdict"].lower()


def test_ci_boundary_touching_zero_counts_as_containing_zero():
    assert da.describe_comparison(0.03, 0.0, 0.06, "A", "B")["verdict"].startswith("No detectable")


@pytest.mark.parametrize("delta,lo,hi,winner", [(0.07, 0.03, 0.11, "A"), (-0.05, -0.09, -0.01, "B")])
def test_ci_excluding_zero_names_the_higher_run(delta, lo, hi, winner):
    d = da.describe_comparison(delta, lo, hi, "A", "B")
    assert d["verdict"] == f"{winner} is higher (detectable difference)"


def test_format_metric_with_ci():
    assert da.fmt_metric_with_ci(0.9123, 0.88, 0.9411) == "0.912 (95% CI [0.880, 0.941])"
    assert da.fmt_ci(None, 0.5) == "CI not available"


def test_leaderboard_keeps_validation_and_test_separate_with_ci_beside_each_metric():
    board = da.build_leaderboard(md.mock_tables(), source="mock")
    val, test = board.split("validation"), board.split("test")
    assert len(val) == 4 and len(test) == 2
    for label in ("Spam F1", "Spam precision", "Spam recall", "Accuracy"):
        cols = list(val.columns)
        assert cols[cols.index(label) + 1] == f"{label} 95% CI"
    assert board.selected_run == "MOCK-ft-lr2e-5-ep3"
    assert val.iloc[0]["Run"] == "MOCK-ft-lr2e-5-ep3"  # sorted by spam F1 descending
    assert board.as_of is not None


def test_vs_selected_uses_paired_comparisons_only():
    board = da.build_leaderboard(md.mock_tables(), source="mock")
    val = board.split("validation").set_index("Run")
    col = "vs selected run (paired bootstrap, spam F1)"
    assert val.loc["MOCK-ft-lr2e-5-ep3", col] == "this is the selected run"
    assert val.loc["MOCK-ft-lr5e-5-ep3", col] == da.NO_DIFFERENCE
    assert "detectable difference" in val.loc["MOCK-ft-lr2e-5-ep1", col]


def test_missing_comparison_is_not_inferred_from_overlap():
    tables = md.mock_tables()
    tables["model_comparisons"] = []
    board = da.build_leaderboard(tables, source="mock")
    col = "vs selected run (paired bootstrap, spam F1)"
    values = set(board.split("validation")[col])
    assert "not compared (overlapping intervals alone are not evidence)" in values


def test_sorting_and_deployed_summary():
    board = da.build_leaderboard(md.mock_tables(), source="mock")
    asc = da.sort_board(board.split("validation"), "Spam recall", ascending=True)
    assert list(asc["Spam recall"]) == sorted(asc["Spam recall"])
    summary = da.deployed_test_summary(board)
    assert summary["run_name"] == "MOCK-ft-lr2e-5-ep3"
    assert "95% CI" in summary["Spam F1"]


def test_db_error_descriptions_are_plain():
    assert "DNS" in da.describe_db_error(Exception("getaddrinfo failed"))
    assert "anon key" in da.describe_db_error(Exception("401 Invalid JWT"))


# ---------------------------------------------------------------------------
# Cost assumptions and arithmetic
# ---------------------------------------------------------------------------
def test_recorded_price_assumptions_are_dated_and_sourced():
    a = cost_assumptions
    assert (a.FRONTIER_MODEL_NAME, a.FRONTIER_PRICING_TIER) == ("gpt-6.2-sol", "Standard")
    assert (a.FRONTIER_INPUT_USD_PER_MTOK, a.FRONTIER_OUTPUT_USD_PER_MTOK) == (2.0, 10.0)
    assert a.FRONTIER_PRICE_DATE_CHECKED == "2026-12-07"
    assert a.FRONTIER_PRICE_SOURCE == "https://developers.openai.com/api/docs/pricing"
    assert a.SELF_HOSTED_MONTHLY_USD == 0.0 and "free" in a.SELF_HOSTED_BASIS.lower()
    assert (a.DEFAULT_MESSAGES_PER_MONTH, a.PROMPT_OVERHEAD_TOKENS,
            a.OUTPUT_TOKENS_PER_MESSAGE, a.CHARS_PER_TOKEN) == (2000, 80, 3, 4.0)
    assert "labor" in a.EXCLUDED_FROM_ESTIMATE and "excluded" in a.EXCLUDED_FROM_ESTIMATE


def test_default_monthly_estimate_uses_the_recorded_assumptions():
    from content.fixed_batch import FIXED_BATCH

    a = cost_assumptions
    in_tok = a.PROMPT_OVERHEAD_TOKENS + cost_model.mean_message_tokens(FIXED_BATCH, a.CHARS_PER_TOKEN)
    got = cost_model.frontier_monthly_cost(a.DEFAULT_MESSAGES_PER_MONTH, in_tok,
                                           a.OUTPUT_TOKENS_PER_MESSAGE,
                                           a.FRONTIER_INPUT_USD_PER_MTOK, a.FRONTIER_OUTPUT_USD_PER_MTOK)
    expected = 2000 * (in_tok * 2.0 + 3 * 10.0) / 1_000_000
    assert got == pytest.approx(expected)


def test_frontier_cost_is_none_when_prices_unset():
    assert cost_model.frontier_monthly_cost(1000, 100, 3, None, 1.0) is None
    assert cost_model.fmt_usd(None) == "assumption not yet set"
    assert cost_model.fmt_usd(0.0) == "$0.00"


def test_frontier_cost_arithmetic():
    # 1000 msgs x (100 tok x $2/M + 4 tok x $10/M) = 1000 x 0.00024 = $0.24
    assert cost_model.frontier_monthly_cost(1000, 100, 4, 2.0, 10.0) == pytest.approx(0.24)
    assert cost_model.compute_seconds_per_month(3600, 10.0) == pytest.approx(36.0)


def test_fixed_batch_is_fixed_and_synthetic():
    batch = fixed_batch.FIXED_BATCH
    assert len(batch) == 20 and len(set(batch)) == 20
    import re

    for text in batch:
        for url in re.findall(r"https?://([^/\s]+)", text):
            assert url.endswith((".example.com", ".example.net", ".example.org"))
        for phone in re.findall(r"\b\d{3}-\d{4}\b", text):
            assert phone.startswith("555-01")
