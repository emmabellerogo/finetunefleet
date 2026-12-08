"""The validation-tuned zero-shot run must never be labelled as the zero-shot baseline."""
from __future__ import annotations

import sys
from pathlib import Path

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
if str(UI_DIR) not in sys.path:
    sys.path.insert(0, str(UI_DIR))

import data_access as da  # noqa: E402


def _tables():
    def ev(exp_id, f1):
        row = {"experiment_id": exp_id, "split": "validation", "n_examples": 774, "n_spam": 96,
               "confusion": {}, "bootstrap_samples": 2000, "created_at": "2026-12-08T00:00:00+00:00"}
        for k in ("f1_spam", "precision_spam", "recall_spam", "accuracy"):
            row.update({k: f1, f"{k}_ci_low": f1 - 0.05, f"{k}_ci_high": f1 + 0.01})
        return row

    exps = [
        {"id": 1, "run_name": "ft_x", "kind": "fine_tuned", "is_selected": True, "notes": ""},
        {"id": 2, "run_name": "zero_shot_m", "kind": "zero_shot", "notes": "PRIMARY zero-shot baseline"},
        {"id": 3, "run_name": "zero_shot_m_valtuned", "kind": "zero_shot",
         "notes": "DIAGNOSTIC only: threshold tuned on validation"},
    ]
    return {"experiments": exps, "evaluation_results": [ev(1, 0.97), ev(2, 0.52), ev(3, 0.61)],
            "model_comparisons": []}


def test_diagnostic_row_is_labelled_as_diagnostic_not_baseline():
    board = da.build_leaderboard(_tables())
    types = dict(zip(board.split("validation")["Run"], board.split("validation")["Type"]))
    assert types["zero_shot_m"] == "Zero-shot baseline"
    assert types["zero_shot_m_valtuned"] == da.DIAGNOSTIC_LABEL
    assert types["ft_x"] == "Fine-tuned small model"


def test_either_marker_is_enough():
    assert da.is_diagnostic({"kind": "zero_shot", "run_name": "a_valtuned"})
    assert da.is_diagnostic({"kind": "zero_shot", "run_name": "a", "notes": "DIAGNOSTIC only"})
    assert not da.is_diagnostic({"kind": "fine_tuned", "run_name": "a_valtuned"})
    assert not da.is_diagnostic({"kind": "zero_shot", "run_name": "a", "notes": "PRIMARY"})
