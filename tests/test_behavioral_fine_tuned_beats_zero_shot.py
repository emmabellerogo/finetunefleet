"""Behavioral check on REAL results: the fine-tuned model strictly beats the zero-shot baseline.

PRIMARY (the brief's requirement): the ACTIVE selection,
results/experiments/distilbert/selection_distilbert.json, chosen on VALIDATION by the rule
pre-registered in commit 5387988. Its final test row is
results/experiments/distilbert/evaluations_test.json; the PRIMARY zero-shot baseline's
test row is the published one in results/experiments/evaluations.json (scored 2026-12-07).
The DistilBERT test score is a SECOND, disclosed use of the test split; the test checks
that final_test_record.json says so and is tied to the committed selection file.

SUPPLEMENTARY: the earlier BERT-Mini selection (results/experiments/selection.json) and its
own test rows, kept exactly as recorded. Its checks are separate and labelled as such; they
never stand in for the primary check.

Diagnostics (the validation-tuned zero-shot threshold) are reported, never used as the
baseline.

Skip vs fail:
  * SKIP only when a results file does not exist yet.
  * FAIL when files exist but are missing a name, inconsistent, or ambiguous.
No model is loaded and nothing is recomputed; only saved files are read.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import pytest

from shared.contracts import ComparisonRecord, EvaluationRecord, ExperimentRecord, ModelManifest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "experiments"
DB = RES / "distilbert"
TEST = "test"


def _load(path: Path):
    if not path.exists():
        pytest.skip(f"{path.relative_to(ROOT)} not found (final evaluation not produced yet)")
    return json.loads(path.read_text(encoding="utf-8"))


def _name(selection: dict, key: str, label: str) -> str:
    value = selection.get(key)
    if not isinstance(value, str) or not value:
        pytest.fail(f"{label} exists but has no run name under '{key}'")
    return value


def _manifest(run: str) -> ModelManifest:
    mp = ROOT / "artifacts" / run / "manifest.json"
    if not mp.exists():
        pytest.fail(f"{mp.relative_to(ROOT)} is missing for a run that has TEST results")
    m = ModelManifest.model_validate_json(mp.read_text(encoding="utf-8"))
    assert m.run_name == run, f"{mp.relative_to(ROOT)} has run_name {m.run_name!r}, expected {run!r}"
    return m


def _one_test_row(rows, run, where):
    found = [r for r in rows if r.run_name == run and r.split == TEST]
    assert len(found) <= 1, f"{where} has more than one TEST row for {run}"
    assert found, f"{where} has no TEST row for {run}"
    return found[0]


def _test_comparison(comparisons, a, b):
    """Return (delta, lo, hi) oriented as a - b, or None. Fails on duplicates."""
    found = []
    for c in comparisons:
        if c.split == TEST and c.metric == "f1_spam" and c.method == "paired_bootstrap":
            if (c.run_a, c.run_b) == (a, b):
                found.append((c.delta, c.ci_low, c.ci_high))
            elif (c.run_a, c.run_b) == (b, a):
                found.append((-c.delta, -c.ci_high, -c.ci_low))
    assert len(found) <= 1, f"more than one TEST f1_spam comparison for {a} vs {b}"
    return found[0] if found else None


def _report(label, a, b, cmp):
    delta, lo, hi = cmp
    assert lo <= delta <= hi
    msg = (f"{label}: TEST paired Δ f1_spam ({a} - {b}) = {delta:+.4f}, 95% CI "
           f"[{lo:+.4f}, {hi:+.4f}]; lower bound > 0: {lo > 0}")
    print(msg)
    warnings.warn(msg, UserWarning)


# =========================================================================== PRIMARY
@pytest.fixture(scope="module")
def active():
    sel_path = DB / "selection_distilbert.json"
    selection = _load(sel_path)
    record = _load(DB / "final_test_record.json")
    db_test = [EvaluationRecord.model_validate(e) for e in _load(DB / "evaluations_test.json")]
    db_comps = [ComparisonRecord.model_validate(c) for c in _load(DB / "comparisons_test.json")]
    published = [EvaluationRecord.model_validate(e) for e in _load(RES / "evaluations.json")]

    label = "selection_distilbert.json"
    assert selection.get("selection_split") == "validation", f"{label} must be VALIDATION-based"
    assert selection.get("family") == "distilbert"
    ft = _name(selection, "selected_fine_tuned_run", label)
    zs = _name(selection, "zero_shot_baseline_run", label)
    assert ft.startswith("ft_distilbert_") and ft != zs
    assert selection.get("deployment_intent", {}).get("predict") == ft
    board = [r["run_name"] for r in selection.get("leaderboard_validation", [])]
    assert ft in board and len(board) >= 3, "the active selection must list the pre-registered sweep"

    # The test result is tied to THIS committed selection, and discloses the second use.
    assert record.get("selected_run") == ft
    assert record.get("selection_sha256") == hashlib.sha256(sel_path.read_bytes()).hexdigest(), \
        "final_test_record.json was produced from a different selection file"
    assert "second" in record.get("test_split_use", ""), "the second test-split use is not disclosed"
    assert "already scored once" in record.get("test_split_disclosure", "")

    assert {r.run_name for r in db_test} == {ft}, "DistilBERT TEST rows exist for runs other than the selected one"
    ft_row = _one_test_row(db_test, ft, "distilbert/evaluations_test.json")
    zs_row = _one_test_row(published, zs, "evaluations.json")
    m = _manifest(ft)
    assert m.kind == "fine_tuned" and m.base_model == "distilbert/distilbert-base-uncased"
    assert _manifest(zs).kind == "zero_shot"
    return {"ft": ft, "zs": zs, "ft_row": ft_row, "zs_row": zs_row, "comparisons": db_comps}


def test_selected_distilbert_strictly_beats_primary_zero_shot_on_test(active):
    ft, zs = active["ft_row"], active["zs_row"]
    assert (ft.n_examples, ft.n_spam) == (zs.n_examples, zs.n_spam), \
        "both models must be scored on the same test set"
    assert ft.f1_spam.value > zs.f1_spam.value, (
        f"selected {active['ft']} test spam F1 {ft.f1_spam.value:.4f} does not exceed the "
        f"primary zero-shot baseline {active['zs']} {zs.f1_spam.value:.4f}")


def test_primary_paired_delta_ci_reported(active):
    cmp = _test_comparison(active["comparisons"], active["ft"], active["zs"])
    assert cmp is not None, f"no paired TEST comparison for {active['ft']} vs {active['zs']}"
    _report("PRIMARY", active["ft"], active["zs"], cmp)


# =========================================================================== SUPPLEMENTARY
@pytest.fixture(scope="module")
def bertmini():
    """The earlier BERT-Mini selection and its test rows, exactly as recorded."""
    selection = _load(RES / "selection.json")
    experiments = [ExperimentRecord.model_validate(e) for e in _load(RES / "experiments.json")]
    evaluations = [EvaluationRecord.model_validate(e) for e in _load(RES / "evaluations.json")]
    comparisons = [ComparisonRecord.model_validate(c) for c in _load(RES / "comparisons.json")]
    test_rows = [e for e in evaluations if e.split == TEST]
    if not test_rows:
        pytest.skip("the BERT-Mini TEST split results are not present")

    label = "selection.json"
    assert selection.get("selection_split") == "validation", f"{label} must be VALIDATION-based"
    ft = _name(selection, "selected_fine_tuned_run", label)
    zs = _name(selection, "zero_shot_baseline_run", label)
    diagnostics = selection.get("zero_shot_diagnostic_runs") or []
    assert isinstance(diagnostics, list) and zs not in diagnostics and ft != zs

    exps = {}
    for e in experiments:
        assert e.run_name not in exps, f"experiments.json lists {e.run_name} twice"
        exps[e.run_name] = e
    assert ft in exps and exps[ft].kind == "fine_tuned"
    assert zs in exps and exps[zs].kind == "zero_shot"
    # experiments.json is the BERT-Mini record as written at the time; it still marks its
    # own winner. The ACTIVE selection lives in selection_distilbert.json.
    assert [e.run_name for e in experiments if e.is_selected] == [ft]
    for d in diagnostics:
        assert d in exps and exps[d].kind == "zero_shot"
        assert not exps[d].is_selected and not exps[d].is_deployed

    by_run = {}
    for e in test_rows:
        assert e.run_name not in by_run, f"evaluations.json has more than one TEST row for {e.run_name}"
        by_run[e.run_name] = e
    extra = sorted(set(by_run) - {ft, zs, *diagnostics})
    assert not extra, f"TEST rows exist for runs that selection.json does not allow: {extra}"
    for run in (ft, zs):
        assert run in by_run, f"TEST results exist but none for {run}"
    _manifest(ft), _manifest(zs)
    return {"ft": ft, "zs": zs, "diagnostics": diagnostics, "evals": by_run,
            "comparisons": comparisons}


def test_supplementary_bertmini_beats_zero_shot_on_test(bertmini):
    ft, zs = bertmini["evals"][bertmini["ft"]], bertmini["evals"][bertmini["zs"]]
    assert (ft.n_examples, ft.n_spam) == (zs.n_examples, zs.n_spam)
    assert ft.f1_spam.value > zs.f1_spam.value


def test_supplementary_bertmini_paired_delta_ci_reported(bertmini):
    cmp = _test_comparison(bertmini["comparisons"], bertmini["ft"], bertmini["zs"])
    assert cmp is not None
    _report("SUPPLEMENTARY (BERT-Mini)", bertmini["ft"], bertmini["zs"], cmp)


def test_diagnostic_runs_are_reported_separately(bertmini, active):
    """Diagnostics are informational: reported next to the baseline, never replacing it."""
    if not bertmini["diagnostics"]:
        pytest.skip("selection.json lists no diagnostic zero-shot runs")
    for d in bertmini["diagnostics"]:
        assert d not in (bertmini["zs"], active["zs"])
        for label, pool, ft in (("DIAGNOSTIC vs DistilBERT", active["comparisons"], active["ft"]),
                                ("DIAGNOSTIC vs BERT-Mini", bertmini["comparisons"], bertmini["ft"])):
            cmp = _test_comparison(pool, ft, d)
            if cmp is not None:
                _report(label + " (not the baseline)", ft, d, cmp)
