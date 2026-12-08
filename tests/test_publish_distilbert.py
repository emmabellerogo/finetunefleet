"""scripts/publish_results.py --distilbert: active DistilBERT selection, BERT-Mini kept.

Offline. Synthetic cases use the in-memory fake database from test_publish_results.py.
The real-file cases read the committed results and skip if the DistilBERT outputs are absent.
"""
from __future__ import annotations

import hashlib

import pytest

from scripts import publish_results as pr
from shared.contracts import ComparisonRecord
from tests import test_publish_results as tp

FT_C, FT_D = "ft_c_distil", "ft_d_distil"


def merged(tie_order=None, with_d=False, winner=FT_C):
    base = tp.inputs()
    exps = [e.model_copy(update={"is_selected": False}) if e.run_name == tp.FT_A else e
            for e in base.experiments]
    new = [tp.exp(FT_C, "fine_tuned", selected=(winner == FT_C), sha="sha-c")]
    evals = list(base.evaluations) + [tp.ev(FT_C, "validation", 0.97), tp.ev(winner, "test", 0.93)]
    if with_d:
        new.append(tp.exp(FT_D, "fine_tuned", selected=(winner == FT_D), sha="sha-d"))
        evals.append(tp.ev(FT_D, "validation", 0.97))
    comps = list(base.comparisons) + [ComparisonRecord(
        split="test", run_a=winner, run_b=tp.ZS, delta=0.35, ci_low=0.30, ci_high=0.40,
        n_examples=100)]
    board = [FT_C, FT_D] if with_d else [FT_C]
    sel = {"selection_split": "validation", "selection_metric": "f1_spam", "family": "distilbert",
           "selected_fine_tuned_run": winner, "zero_shot_baseline_run": tp.ZS,
           "leaderboard_validation": [{"run_name": r} for r in board],
           "tie_tolerance": 1e-12, "tie_order": tie_order or board}
    exps += new
    manifests = {**base.manifests, **{e.run_name: tp.manifest(e) for e in new}}
    return pr.Inputs(exps, evals, comps, sel, manifests, base.dataset_counts,
                     historical_selections=[base.selection])


# --------------------------------------------------------------------------- validation
def test_merged_inputs_are_publishable():
    assert pr.validate(merged()) == []


def test_family_scoped_winner_ignores_other_families():
    inp = merged()
    # The historical family's winner has a HIGHER validation F1; that is not a problem,
    # because the active selection ranks only its own leaderboard.
    a = next(e for e in inp.evaluations if e.run_name == tp.FT_A and e.split == "validation")
    a.f1_spam = tp.m(0.99)
    assert pr.validate(inp) == []


def test_tie_must_follow_the_preregistered_order():
    assert pr.validate(merged(with_d=True, tie_order=[FT_C, FT_D])) == []
    problems = pr.validate(merged(with_d=True, tie_order=[FT_D, FT_C]))
    assert any("pre-registered order" in p for p in problems)


def test_historical_winner_keeps_its_test_row_but_not_selection():
    inp = merged()
    assert [e.run_name for e in inp.experiments if e.is_selected] == [FT_C]
    assert any(e.run_name == tp.FT_A and e.split == "test" for e in inp.evaluations)
    assert pr.validate(inp) == []


def test_unlisted_run_still_may_not_have_test_rows():
    inp = merged(with_d=True)
    inp.evaluations.append(tp.ev(FT_D, "test", 0.9))
    assert any(FT_D in p and "TEST row" in p for p in pr.validate(inp))


def test_plan_names_active_and_historical_selection():
    text = "\n".join(pr.describe_plan(merged()))
    assert f"ACTIVE selection: {FT_C}" in text
    assert f"historical selection kept as evidence: {tp.FT_A}" in text


# --------------------------------------------------------------------------- apply
def _published_bertmini_db(deployed_a=False):
    db = tp.FakeDb()
    pr.apply(tp.inputs(), db, log=tp.quiet)
    if deployed_a:
        next(r for r in db.tables["experiments"] if r["run_name"] == tp.FT_A)["is_deployed"] = True
    return db


def test_selection_move_requires_the_explicit_flag():
    db = _published_bertmini_db()
    n = len(db.writes())
    with pytest.raises(pr.PublishError, match="refusing to move the selection"):
        pr.apply(merged(), db, log=tp.quiet)
    assert len(db.writes()) == n


def test_explicit_move_from_the_historical_winner():
    db = _published_bertmini_db(deployed_a=True)
    pr.apply(merged(), db, log=tp.quiet, allow_selection_move_from=tp.FT_A)
    rows = {r["run_name"]: r for r in db.tables["experiments"]}
    assert [n for n, r in rows.items() if r["is_selected"]] == [FT_C]
    assert rows[FT_C]["is_deployed"] is False                 # never deployed by publishing
    assert rows[tp.FT_A]["is_deployed"] is True                # verified status preserved
    # BERT-Mini rows are kept, including the historical winner's test row.
    a_id = rows[tp.FT_A]["id"]
    assert any(r["experiment_id"] == a_id and r["split"] == "test"
               for r in db.tables["evaluation_results"])
    # Idempotent rerun: nothing left to move, no duplicates.
    before = {t: len(v) for t, v in db.tables.items()}
    pr.apply(merged(), db, log=tp.quiet, allow_selection_move_from=tp.FT_A)
    assert {t: len(v) for t, v in db.tables.items()} == before


def test_move_is_refused_from_any_other_selected_run():
    db = _published_bertmini_db()
    next(r for r in db.tables["experiments"] if r["run_name"] == tp.FT_A)["is_selected"] = False
    db.add("experiments", {"run_name": "someone_else", "kind": "fine_tuned", "is_selected": True,
                           "base_model": "x", "base_model_revision": "y", "dataset_version": tp.DV})
    with pytest.raises(pr.PublishError, match="refusing to move the selection"):
        pr.apply(merged(), db, log=tp.quiet, allow_selection_move_from=tp.FT_A)


# --------------------------------------------------------------------------- real files
@pytest.fixture(scope="module")
def real():
    if not (pr.DISTILBERT_DIR / "final_test_record.json").is_file():
        pytest.skip("DistilBERT final evaluation outputs not present")
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (pr.RESULTS_DIR / f for f in ("experiments.json", "evaluations.json",
                                            "comparisons.json", "selection.json"))}
    base = pr.load_inputs()
    inp = pr.load_distilbert(base)
    after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before}
    return base, inp, before == after


def test_real_merge_validates_and_reads_bertmini_unchanged(real):
    base, inp, unchanged = real
    assert unchanged, "loading must not modify any BERT-Mini file"
    assert pr.validate(inp) == []
    assert len(inp.experiments) == len(base.experiments) + 3
    assert not any(e.is_deployed for e in inp.experiments)


def test_real_active_selection_is_the_distilbert_winner(real):
    base, inp, _ = real
    winner = inp.selection["selected_fine_tuned_run"]
    assert winner.startswith("ft_distilbert_")
    assert [e.run_name for e in inp.experiments if e.is_selected] == [winner]
    hist = base.selection["selected_fine_tuned_run"]
    h = next(e for e in inp.experiments if e.run_name == hist)
    assert not h.is_selected and "HISTORICAL selection" in (h.notes or "")
    # The base object itself (the BERT-Mini record as read) still marks its own winner.
    assert next(e for e in base.experiments if e.run_name == hist).is_selected
