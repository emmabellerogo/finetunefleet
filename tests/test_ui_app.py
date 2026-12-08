"""Streamlit AppTest smoke tests for ui/app.py (no network in mock mode)."""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")
TABS = ["Try It", "Experiment Leaderboard", "Cost & Latency", "Concepts", "Model Card", "About & Privacy"]


def _texts(elements):
    return [str(e.value) for e in elements]


@pytest.fixture
def mock_app(monkeypatch):
    monkeypatch.setenv("FTF_UI_MOCK", "1")
    return AppTest.from_file(APP, default_timeout=60).run()


def test_all_tabs_render_in_mock_mode_with_banner(mock_app):
    at = mock_app
    assert not at.exception, _texts(at.exception)
    assert [t.label for t in at.tabs] == TABS
    assert any(t.startswith("MOCK MODE") for t in _texts(at.error)), "top banner missing"
    # A MOCK MODE reminder inside every tab.
    for tab in at.tabs:
        assert any("MOCK MODE" in w for w in _texts(tab.warning)), f"no banner in {tab.label}"


def test_concepts_has_four_objectives_in_latex(mock_app):
    concepts = mock_app.tabs[3]
    latex = " ".join(_texts(concepts.latex))
    for token in ("MLM", "CLM", "SC", "InfoNCE"):
        assert token in latex


def test_try_it_mock_flow_shows_labelled_results(mock_app):
    at = mock_app
    at.text_area(key="try_it_text").input("WIN a FREE prize! Claim at http://x.example.com").run()
    at.button(key="try_it_check").click().run()
    assert not at.exception, _texts(at.exception)
    try_tab = at.tabs[0]
    subheaders = _texts(try_tab.subheader)
    assert "MOCK - Fine-tuned small model" in subheaders
    assert "MOCK - Zero-shot baseline" in subheaders
    assert any("nothing was logged" in c for c in _texts(try_tab.caption))
    assert any("request id" in c for c in _texts(try_tab.caption))


def test_simulated_logging_failure_withholds_prediction_and_recovers(mock_app):
    at = mock_app
    at.selectbox(key="mock_simulate").select("logging_unavailable").run()
    at.text_area(key="try_it_text").input("hello").run()
    at.button(key="try_it_check").click().run()
    errors = " ".join(_texts(at.tabs[0].error))
    assert "Prediction withheld" in errors and "MOCK SIMULATION" in errors
    assert not at.tabs[0].metric  # no prediction is displayed
    # Service "recovers": the retry button re-sends without a page reload.
    at.selectbox(key="mock_simulate").select("none").run()
    at.button(key="try_it_retry").click().run()
    assert not at.exception
    assert len(at.tabs[0].metric) == 2
    assert "Prediction withheld" not in " ".join(_texts(at.tabs[0].error))


def test_cost_batch_mock_flow(mock_app):
    at = mock_app
    at.button(key="cost_run").click().run()
    assert not at.exception, _texts(at.exception)
    values = _texts(at.tabs[2].metric)
    # Recorded defaults (ui/content/cost_assumptions.py): both fee estimates are set.
    assert "assumption not yet set" not in values
    assert "$0.00" in values  # hosting under the current free plans
    assert any(v.startswith("$") and v != "$0.00" for v in values)  # frontier estimate
    assert "run the batch first" not in values
    captions = " ".join(_texts(at.tabs[2].caption))
    assert "https://developers.openai.com/api/docs/pricing" in captions
    assert "not measured" in captions and "labor" in captions


def test_live_secrets_with_unreachable_service_is_outage_not_mock(monkeypatch):
    """Real-looking secrets + dead endpoints must show failures, never mock data."""
    monkeypatch.delenv("FTF_UI_MOCK", raising=False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["API_URL"] = "http://127.0.0.1:9"
    at.secrets["SUPABASE_URL"] = "http://127.0.0.1:9"
    at.secrets["SUPABASE_ANON_KEY"] = "aaaa.bbbb.cccc"
    at.run()
    assert not at.exception, _texts(at.exception)
    all_text = " ".join(_texts(at.error) + _texts(at.warning))
    assert "MOCK MODE" not in all_text
    assert "cannot be reached" in " ".join(_texts(at.sidebar.error))
    assert any("leaderboard could not be loaded" in e for e in _texts(at.tabs[1].error))
    at.text_area(key="try_it_text").input("hello").run()
    at.button(key="try_it_check").click().run()
    assert not at.exception
    assert "MOCK" not in " ".join(_texts(at.tabs[0].subheader))
    assert any("cannot be reached" in e for e in _texts(at.tabs[0].error))
    assert not at.tabs[0].metric
