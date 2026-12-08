"""Behavioral check on REAL results: selected fine-tuned run vs zero-shot baseline.

Runs only when workstream B's artifacts exist:
  results/experiments/{experiments,evaluations,comparisons}.json
  artifacts/<run_name>/manifest.json for both runs
Otherwise it skips with the reason. No model is loaded; this reads the frozen
TEST evaluation produced after selection.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from shared.contracts import ComparisonRecord, EvaluationRecord, ExperimentRecord, ModelManifest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "experiments"


def _load(name):
    p = RES / name
    if not p.exists():
        pytest.skip(f"{p.relative_to(ROOT)} not found (workstream B has not produced results yet)")
    return json.loads(p.read_text(encoding="utf-8"))


def _selected_run(experiments):
    sel = [e for e in experiments if e.kind == "fine_tuned" and e.is_selected]
    if len(sel) == 1:
        return sel[0].run_name
    sp = RES / "selection.json"
    if sp.exists():
        data = json.loads(sp.read_text(encoding="utf-8"))
        for key in ("selected_run", "selected_run_name", "run_name", "fine_tuned_run"):
            if isinstance(data, dict) and isinstance(data.get(key), str):
                return data[key]
    pytest.skip("cannot identify exactly one selected fine-tuned run")


@pytest.fixture(scope="module")
def real():
    experiments = [ExperimentRecord.model_validate(e) for e in _load("experiments.json")]
    evaluations = [EvaluationRecord.model_validate(e) for e in _load("evaluations.json")]
    comparisons = [ComparisonRecord.model_validate(c) for c in _load("comparisons.json")]
    ft = _selected_run(experiments)
    test_evals = {e.run_name: e for e in evaluations if e.split == "test"}
    zs_runs = [e.run_name for e in experiments if e.kind == "zero_shot" and e.run_name in test_evals]
    if ft not in test_evals:
        pytest.skip(f"no TEST evaluation for selected run {ft!r} yet")
    if len(zs_runs) != 1:
        pytest.skip(f"expected exactly one zero-shot baseline with a TEST evaluation, found {zs_runs}")
    zs = zs_runs[0]
    for run in (ft, zs):
        mp = ROOT / "artifacts" / run / "manifest.json"
        if not mp.exists():
            pytest.skip(f"manifest {mp.relative_to(ROOT)} not found")
        ModelManifest.model_validate_json(mp.read_text(encoding="utf-8"))
    return {"ft": ft, "zs": zs, "evals": test_evals, "comparisons": comparisons}


def test_fine_tuned_test_f1_beats_zero_shot(real):
    ft, zs = real["evals"][real["ft"]], real["evals"][real["zs"]]
    assert ft.n_examples == zs.n_examples, "both models must be scored on the same test set"
    assert ft.f1_spam.value > zs.f1_spam.value, (
        f"selected {real['ft']} test spam F1 {ft.f1_spam.value:.4f} does not exceed "
        f"zero-shot {real['zs']} {zs.f1_spam.value:.4f}"
    )


def test_paired_delta_ci_reported(real):
    ft, zs = real["ft"], real["zs"]
    cmp = None
    for c in real["comparisons"]:
        if c.split == "test" and c.metric == "f1_spam" and c.method == "paired_bootstrap":
            if (c.run_a, c.run_b) == (ft, zs):
                cmp = (c.delta, c.ci_low, c.ci_high)
            elif (c.run_a, c.run_b) == (zs, ft):
                cmp = (-c.delta, -c.ci_high, -c.ci_low)  # orient as ft - zs
    assert cmp is not None, f"no paired-bootstrap TEST f1_spam comparison for {ft} vs {zs}"
    delta, lo, hi = cmp
    assert lo <= delta <= hi
    msg = (f"TEST paired Δ f1_spam ({ft} - {zs}) = {delta:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}]; "
           f"lower bound > 0: {lo > 0}")
    print(msg)
    warnings.warn(msg, UserWarning)  # surfaces in the pytest summary either way
