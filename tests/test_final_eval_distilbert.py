"""training/final_eval_distilbert.py: the guards that run BEFORE the test split is loaded.

Offline: no torch, no weights, no data, and the test split is never read. The scoring
itself is exercised only by the one approved run.
"""
from __future__ import annotations

import json
import subprocess

import pytest

from training import final_eval_distilbert as fe


def test_refuses_without_explicit_confirmation():
    with pytest.raises(SystemExit, match="confirm-second-test-use"):
        fe.run(confirm=False)


def _fake_git(tracked: bool, clean: bool, commit: str = "abc123"):
    def git(*args):
        rc, out = 0, ""
        if args[0] == "ls-files":
            rc = 0 if tracked else 1
        elif args[0] == "diff":
            rc = 0 if clean else 1
        elif args[0] == "log":
            out = commit + "\n"
        return subprocess.CompletedProcess(args, rc, out, "")
    return git


def test_selection_must_be_committed(monkeypatch):
    monkeypatch.setattr(fe, "_git", _fake_git(tracked=False, clean=True))
    with pytest.raises(SystemExit, match="not committed"):
        fe.selection_is_committed()


def test_selection_must_match_the_commit(monkeypatch):
    monkeypatch.setattr(fe, "_git", _fake_git(tracked=True, clean=False))
    with pytest.raises(SystemExit, match="differs from the committed version"):
        fe.selection_is_committed()


def test_committed_selection_returns_its_commit(monkeypatch):
    monkeypatch.setattr(fe, "_git", _fake_git(tracked=True, clean=True, commit="deadbeef"))
    assert fe.selection_is_committed() == "deadbeef"


def _isolate_outputs(monkeypatch, tmp_path):
    out = tmp_path / "results" / "experiments" / "distilbert"
    (out / "scores").mkdir(parents=True)
    monkeypatch.setattr(fe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fe, "SCORES", out / "scores")
    for name, f in (("EVALS_TEST", "evaluations_test.json"), ("COMPS_TEST", "comparisons_test.json"),
                    ("DIAGS_TEST", "diagnostics_test.json"), ("RECORD", "final_test_record.json")):
        monkeypatch.setattr(fe, name, out / f)
    return out


def test_one_use_only_detects_any_existing_test_output(monkeypatch, tmp_path):
    out = _isolate_outputs(monkeypatch, tmp_path)
    assert fe.outputs_exist() == []
    (out / "scores" / "ft_distilbert_x__test.json").write_text("{}")
    assert fe.outputs_exist() == ["results/experiments/distilbert/scores/ft_distilbert_x__test.json"]


def test_preflight_stops_when_outputs_exist(monkeypatch, tmp_path):
    out = _isolate_outputs(monkeypatch, tmp_path)
    (out / "final_test_record.json").write_text("{}")
    monkeypatch.setattr(fe, "selection_is_committed", lambda: "abc")
    with pytest.raises(SystemExit, match="one use only"):
        fe.preflight({"selected_fine_tuned_run": "ft_distilbert_lr5e-5_bs32_ep3_s42"})


def test_preflight_rejects_unregistered_winner(monkeypatch, tmp_path):
    _isolate_outputs(monkeypatch, tmp_path)
    monkeypatch.setattr(fe, "selection_is_committed", lambda: "abc")
    with pytest.raises(SystemExit, match="not a pre-registered DistilBERT run"):
        fe.preflight({"selected_fine_tuned_run": "ft_bertmini_lr3e-4_s42"})


def test_reused_scores_must_reproduce_published_confusion(monkeypatch, tmp_path):
    scores = tmp_path / "scores"
    scores.mkdir()
    (scores / "zs__test.json").write_text(json.dumps(
        {"labels": [1, 0, 1, 0], "p_spam": [0.9, 0.2, 0.4, 0.7]}))
    monkeypatch.setattr(fe, "RESULTS_DIR", tmp_path)
    ok = {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert fe.reuse_published_scores("zs", [1, 0, 1, 0], 0.5, ok) == [0.9, 0.2, 0.4, 0.7]
    # The same scores at the diagnostic threshold give a different confusion.
    with pytest.raises(SystemExit, match="do not reproduce"):
        fe.reuse_published_scores("zs", [1, 0, 1, 0], 0.8, ok)
    with pytest.raises(SystemExit, match="different labels"):
        fe.reuse_published_scores("zs", [0, 0, 1, 0], 0.5, ok)


def test_outputs_stay_out_of_bertmini_records():
    for p in (fe.EVALS_TEST, fe.COMPS_TEST, fe.DIAGS_TEST, fe.RECORD):
        assert p.parent == fe.OUT_DIR
        assert p.name not in ("evaluations.json", "comparisons.json", "selection.json",
                              "experiments.json")


def test_published_comparator_rows_exist():
    pub = fe.published_rows("test")
    for r in (fe.ZS_RUN, fe.ZS_TUNED_RUN, fe.BERTMINI_RUN):
        assert r in pub, r
