"""Behavioral check on REAL results: the selected fine-tuned run vs the PRIMARY zero-shot baseline.

Both run names come from results/experiments/selection.json, which was frozen on
VALIDATION before the test split was scored:
  * ``selected_fine_tuned_run``    the validation winner;
  * ``zero_shot_baseline_run``     the a-priori zero-shot baseline (threshold 0.5);
  * ``zero_shot_diagnostic_runs``  e.g. the validation-tuned threshold. These are kept
    separate and are NEVER used as the baseline in the beat-baseline check.

Skip vs fail:
  * SKIP only when final evaluation artifacts are missing: a results file does not
    exist yet, or the test split has not been scored (no TEST rows at all).
  * FAIL when artifacts exist but are ambiguous or inconsistent, e.g. selection.json
    lacks a name, a named run is missing or has the wrong kind, the baseline is also
    listed as a diagnostic, a run has duplicate TEST rows, or a manifest disagrees.

No model is loaded and no result is recomputed; this only reads the saved files.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from shared.contracts import ComparisonRecord, EvaluationRecord, ExperimentRecord, ModelManifest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "experiments"
TEST = "test"


def _load(name):
    p = RES / name
    if not p.exists():
        pytest.skip(f"{p.relative_to(ROOT)} not found (final evaluation not produced yet)")
    return json.loads(p.read_text(encoding="utf-8"))


def _name(selection: dict, key: str) -> str:
    value = selection.get(key)
    if not isinstance(value, str) or not value:
        pytest.fail(f"selection.json exists but has no run name under '{key}'")
    return value


def _manifest(run: str) -> ModelManifest:
    mp = ROOT / "artifacts" / run / "manifest.json"
    if not mp.exists():
        pytest.fail(f"{mp.relative_to(ROOT)} is missing for a run that has TEST results")
    m = ModelManifest.model_validate_json(mp.read_text(encoding="utf-8"))
    assert m.run_name == run, f"{mp.relative_to(ROOT)} has run_name {m.run_name!r}, expected {run!r}"
    return m


@pytest.fixture(scope="module")
def real():
    selection = _load("selection.json")
    experiments = [ExperimentRecord.model_validate(e) for e in _load("experiments.json")]
    evaluations = [EvaluationRecord.model_validate(e) for e in _load("evaluations.json")]
    comparisons = [ComparisonRecord.model_validate(c) for c in _load("comparisons.json")]

    test_rows = [e for e in evaluations if e.split == TEST]
    if not test_rows:
        pytest.skip("the TEST split has not been scored yet (no test rows in evaluations.json)")

    # From here on the artifacts exist, so ambiguity or inconsistency is a failure.
    assert selection.get("selection_split") == "validation", \
        "selection.json must record a VALIDATION-based selection"
    ft = _name(selection, "selected_fine_tuned_run")
    zs = _name(selection, "zero_shot_baseline_run")
    diagnostics = selection.get("zero_shot_diagnostic_runs") or []
    assert isinstance(diagnostics, list), "selection.json zero_shot_diagnostic_runs must be a list"
    assert zs not in diagnostics, f"{zs} is listed both as THE baseline and as a diagnostic"
    assert ft != zs, "selected run and baseline must differ"

    exps = {}
    for e in experiments:
        assert e.run_name not in exps, f"experiments.json lists {e.run_name} twice"
        exps[e.run_name] = e
    assert ft in exps and exps[ft].kind == "fine_tuned", f"{ft} is not a fine-tuned experiment"
    assert zs in exps and exps[zs].kind == "zero_shot", f"{zs} is not a zero-shot experiment"
    selected = [e.run_name for e in experiments if e.is_selected]
    assert selected == [ft], f"is_selected must mark exactly {ft}; found {selected}"
    for d in diagnostics:
        assert d in exps and exps[d].kind == "zero_shot", f"diagnostic {d} is not a zero-shot experiment"
        assert not exps[d].is_selected and not exps[d].is_deployed, f"diagnostic {d} must not be selected/deployed"

    by_run = {}
    for e in test_rows:
        assert e.run_name not in by_run, f"evaluations.json has more than one TEST row for {e.run_name}"
        by_run[e.run_name] = e
    allowed = {ft, zs, *diagnostics}
    extra = sorted(set(by_run) - allowed)
    assert not extra, f"TEST rows exist for runs that selection.json does not allow: {extra}"
    for run in (ft, zs):
        assert run in by_run, f"TEST results exist but none for {run}"

    ft_manifest, zs_manifest = _manifest(ft), _manifest(zs)
    assert ft_manifest.kind == "fine_tuned" and zs_manifest.kind == "zero_shot"
    for d in diagnostics:
        if d in by_run:
            _manifest(d)
    return {"ft": ft, "zs": zs, "diagnostics": diagnostics, "evals": by_run,
            "comparisons": comparisons}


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


def test_fine_tuned_test_f1_beats_zero_shot(real):
    ft, zs = real["evals"][real["ft"]], real["evals"][real["zs"]]
    assert ft.n_examples == zs.n_examples, "both models must be scored on the same test set"
    assert ft.n_spam == zs.n_spam, "both models must be scored on the same test set"
    assert ft.f1_spam.value > zs.f1_spam.value, (
        f"selected {real['ft']} test spam F1 {ft.f1_spam.value:.4f} does not exceed "
        f"primary zero-shot baseline {real['zs']} {zs.f1_spam.value:.4f}"
    )


def test_paired_delta_ci_reported(real):
    ft, zs = real["ft"], real["zs"]
    cmp = _test_comparison(real["comparisons"], ft, zs)
    assert cmp is not None, f"no paired-bootstrap TEST f1_spam comparison for {ft} vs {zs}"
    delta, lo, hi = cmp
    assert lo <= delta <= hi
    msg = (f"TEST paired Δ f1_spam ({ft} - {zs}) = {delta:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}]; "
           f"lower bound > 0: {lo > 0}")
    print(msg)
    warnings.warn(msg, UserWarning)  # surfaces in the pytest summary either way


def test_diagnostic_runs_are_reported_separately(real):
    """Diagnostics are informational: reported next to the baseline, never replacing it."""
    if not real["diagnostics"]:
        pytest.skip("selection.json lists no diagnostic zero-shot runs")
    for d in real["diagnostics"]:
        assert d != real["zs"]
        if d not in real["evals"]:
            continue
        cmp = _test_comparison(real["comparisons"], real["ft"], d)
        if cmp is not None:
            delta, lo, hi = cmp
            assert lo <= delta <= hi
            warnings.warn(f"DIAGNOSTIC (not the baseline): TEST paired Δ f1_spam "
                          f"({real['ft']} - {d}) = {delta:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}]",
                          UserWarning)
