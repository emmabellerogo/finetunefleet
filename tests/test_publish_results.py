"""Tests for scripts/publish_results.py: validation, idempotency, is_deployed preservation.

No network: an in-memory fake of the supabase-py query builder stands in for Supabase.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from scripts import publish_results as pr
from shared.contracts import (ComparisonRecord, EvaluationRecord, ExperimentRecord,
                              ManifestFile, MetricWithCI, ModelManifest)

DV = "dv-test"
COUNTS = {"validation": {"ham": 90, "spam": 10, "rows": 100, "groups": 100},
          "test": {"ham": 90, "spam": 10, "rows": 100, "groups": 100}}
FT_A, FT_B, ZS = "ft_a", "ft_b", "zs_base"


# --------------------------------------------------------------------------- builders
def m(v, lo=None, hi=None):
    return MetricWithCI(value=v, ci_low=v - 0.05 if lo is None else lo,
                        ci_high=min(1.0, v + 0.05) if hi is None else hi)


def ev(run, split, f1, tp=8):
    return EvaluationRecord(run_name=run, split=split, n_examples=100, n_spam=10,
                            f1_spam=m(f1), precision_spam=m(0.9), recall_spam=m(0.8),
                            accuracy=m(0.95), confusion={"tp": tp, "fp": 1, "fn": 10 - tp,
                                                         "tn": 100 - 10 - 1})


def exp(run, kind, selected=False, sha="w-" + "0" * 8):
    return ExperimentRecord(run_name=run, kind=kind, dataset_version=DV, base_model="org/base",
                            base_model_revision="rev1", is_selected=selected,
                            artifact_sha256=sha if kind == "fine_tuned" else None)


def manifest(e: ExperimentRecord) -> ModelManifest:
    files = [ManifestFile(path="model.safetensors", sha256=e.artifact_sha256, bytes=1)] \
        if e.kind == "fine_tuned" else []
    return ModelManifest(run_name=e.run_name, kind=e.kind, base_model=e.base_model,
                         base_model_revision=e.base_model_revision, max_length=128,
                         dataset_version=e.dataset_version if e.kind == "fine_tuned" else None,
                         files=files, torch_version="t", transformers_version="x",
                         created_at=datetime(2026, 1, 1, tzinfo=timezone.utc))


def inputs(with_test=True) -> pr.Inputs:
    exps = [exp(FT_A, "fine_tuned", selected=True, sha="sha-a"),
            exp(FT_B, "fine_tuned", sha="sha-b"), exp(ZS, "zero_shot")]
    evals = [ev(FT_A, "validation", 0.96), ev(FT_B, "validation", 0.95), ev(ZS, "validation", 0.60)]
    comps = [ComparisonRecord(split="validation", run_a=FT_A, run_b=ZS, delta=0.36,
                              ci_low=0.30, ci_high=0.42, n_examples=100)]
    if with_test:
        evals += [ev(FT_A, "test", 0.94), ev(ZS, "test", 0.58)]
        comps.append(ComparisonRecord(split="test", run_a=FT_A, run_b=ZS, delta=0.36,
                                      ci_low=0.29, ci_high=0.43, n_examples=100))
    sel = {"selection_split": "validation", "selection_metric": "f1_spam",
           "selected_fine_tuned_run": FT_A, "zero_shot_baseline_run": ZS,
           "zero_shot_diagnostic_runs": []}
    return pr.Inputs(exps, evals, comps, sel, {e.run_name: manifest(e) for e in exps}, {DV: COUNTS})


# --------------------------------------------------------------------------- fake db
class Query:
    def __init__(self, db, table):
        self.db, self.table, self.filters, self.op, self.payload, self.conflict = db, table, [], "select", None, None

    def select(self, *_a, **_k):
        self.op = "select"
        return self

    def eq(self, col, val):
        self.filters.append(lambda r, c=col, v=val: str(r.get(c)).lower() == str(v).lower())
        return self

    def in_(self, col, vals):
        self.filters.append(lambda r, c=col, v=tuple(vals): r.get(c) in v)
        return self

    def insert(self, rows):
        self.op, self.payload = "insert", rows
        return self

    def update(self, payload):
        self.op, self.payload = "update", payload
        return self

    def upsert(self, rows, on_conflict):
        self.op, self.payload, self.conflict = "upsert", rows, on_conflict.split(",")
        return self

    def execute(self):
        rows = self.db.tables.setdefault(self.table, [])
        self.db.calls.append((self.table, self.op))
        if self.op == "select":
            return SimpleNamespace(data=[copy.deepcopy(r) for r in rows if all(f(r) for f in self.filters)])
        if self.op == "insert":
            for r in self.payload:
                self.db.add(self.table, dict(r))
        elif self.op == "update":
            for r in rows:
                if all(f(r) for f in self.filters):
                    r.update(self.payload)
        elif self.op == "upsert":
            for new in self.payload:
                hit = next((r for r in rows if all(r.get(k) == new[k] for k in self.conflict)), None)
                if hit is None:
                    self.db.add(self.table, dict(new))
                else:
                    hit.update(new)
        return SimpleNamespace(data=[])


class FakeDb:
    def __init__(self):
        self.tables = {"dataset_versions": [{"dataset_version": DV}]}
        self.calls, self.next_id = [], 1

    def add(self, table, row):
        if table == "experiments" and "is_deployed" not in row:
            row["is_deployed"] = False  # column default
        row.setdefault("id", self.next_id)
        self.next_id += 1
        self.tables.setdefault(table, []).append(row)

    def table(self, name):
        return Query(self, name)

    def writes(self):
        return [c for c in self.calls if c[1] != "select"]


def quiet(*_a, **_k):
    pass


# --------------------------------------------------------------------------- validation
def test_valid_inputs_have_no_problems():
    assert pr.validate(inputs()) == []
    assert pr.validate(inputs(with_test=False)) == []


@pytest.mark.parametrize("mutate, fragment", [
    (lambda i: i.experiments[0].__setattr__("is_deployed", True), "never marks a model deployed"),
    (lambda i: i.selection.__setitem__("selection_split", "test"), "selection_split"),
    (lambda i: i.experiments[1].__setattr__("is_selected", True), "exactly the selection winner"),
    (lambda i: i.selection.__setitem__("selected_fine_tuned_run", FT_B) or
     [i.experiments[0].__setattr__("is_selected", False), i.experiments[1].__setattr__("is_selected", True)],
     "does not have the highest validation"),
    (lambda i: i.evaluations.append(ev(FT_B, "test", 0.9)), "has a TEST row"),
    (lambda i: i.evaluations.append(ev(FT_A, "validation", 0.9)), "duplicate row"),
    (lambda i: i.evaluations.append(ev("ghost", "validation", 0.9)), "unknown run_name ghost"),
    (lambda i: i.manifests[FT_A].__setattr__("run_name", "other"), "manifest run_name"),
    (lambda i: i.experiments[0].__setattr__("artifact_sha256", "changed"), "artifact_sha256"),
    (lambda i: i.evaluations[0].__setattr__("n_examples", 99), "confusion counts"),
    (lambda i: i.evaluations[0].f1_spam.__setattr__("value", 0.5), "outside its CI"),
    (lambda i: i.comparisons.append(ComparisonRecord(split="validation", run_a=ZS, run_b=FT_A,
                                                     delta=-0.36, ci_low=-0.42, ci_high=-0.30,
                                                     n_examples=100)), "both directions"),
])
def test_validate_rejects(mutate, fragment):
    inp = inputs()
    mutate(inp)
    problems = pr.validate(inp)
    assert any(fragment in p for p in problems), problems


def test_missing_file_is_reported_before_anything_else(tmp_path):
    with pytest.raises(pr.PublishError, match="missing required file"):
        pr.load_inputs(results_dir=tmp_path, artifacts_dir=tmp_path, dataset_dir=tmp_path)


def test_plan_has_no_deploy_and_keeps_splits_apart():
    text = "\n".join(pr.describe_plan(inputs()))
    assert "is_deployed: new rows -> false; existing rows -> left unchanged" in text
    assert "evaluation_results [validation] (3)" in text and "evaluation_results [test] (2)" in text


def test_update_payload_never_carries_is_deployed():
    for e in inputs().experiments:
        assert "is_deployed" not in pr.experiment_payload(e)
        assert pr.experiment_insert_row(e)["is_deployed"] is False


# --------------------------------------------------------------------------- apply
def test_first_publish_inserts_with_is_deployed_false():
    db = FakeDb()
    stats = pr.apply(inputs(), db, log=quiet)
    assert stats == {"experiments_inserted": 3, "experiments_updated": 0,
                     "evaluations_upserted": 5, "comparisons_upserted": 2}
    assert all(r["is_deployed"] is False for r in db.tables["experiments"])
    assert [r["run_name"] for r in db.tables["experiments"] if r["is_selected"]] == [FT_A]


def test_rerun_is_idempotent_and_preserves_verified_deployment():
    db = FakeDb()
    pr.apply(inputs(), db, log=quiet)
    # Deployment verified separately, outside this script:
    next(r for r in db.tables["experiments"] if r["run_name"] == FT_A)["is_deployed"] = True
    before = {t: len(rows) for t, rows in db.tables.items()}
    stats = pr.apply(inputs(), db, log=quiet)
    assert stats["experiments_inserted"] == 0 and stats["experiments_updated"] == 3
    assert {t: len(rows) for t, rows in db.tables.items()} == before  # no duplicates
    deployed = {r["run_name"]: r["is_deployed"] for r in db.tables["experiments"]}
    assert deployed == {FT_A: True, FT_B: False, ZS: False}


def test_validation_only_publish_then_test_publish():
    db = FakeDb()
    pr.apply(inputs(with_test=False), db, log=quiet)
    assert {r["split"] for r in db.tables["evaluation_results"]} == {"validation"}
    pr.apply(inputs(), db, log=quiet)
    splits = sorted(r["split"] for r in db.tables["evaluation_results"])
    assert splits == ["test", "test", "validation", "validation", "validation"]


def test_changed_test_metrics_are_refused_before_any_write():
    db = FakeDb()
    pr.apply(inputs(), db, log=quiet)
    inp = inputs()
    t = next(e for e in inp.evaluations if e.run_name == FT_A and e.split == "test")
    t.f1_spam = m(0.97)
    n_writes = len(db.writes())
    with pytest.raises(pr.PublishError, match="scored once"):
        pr.apply(inp, db, log=quiet)
    assert len(db.writes()) == n_writes


def test_selection_is_not_moved_silently():
    db = FakeDb()
    db.add("experiments", {"run_name": "older_run", "kind": "fine_tuned", "is_selected": True,
                           "base_model": "x", "base_model_revision": "y", "dataset_version": DV})
    with pytest.raises(pr.PublishError, match="refusing to move the selection"):
        pr.apply(inputs(), db, log=quiet)
    assert db.writes() == []


def test_run_name_reuse_for_a_different_model_is_refused():
    db = FakeDb()
    db.add("experiments", {"run_name": FT_A, "kind": "fine_tuned", "is_selected": False,
                           "base_model": "different/model", "base_model_revision": "rev1",
                           "dataset_version": DV})
    with pytest.raises(pr.PublishError, match="different base_model"):
        pr.apply(inputs(), db, log=quiet)
    assert db.writes() == []


def test_deployed_weights_hash_cannot_change():
    db = FakeDb()
    pr.apply(inputs(), db, log=quiet)
    row = next(r for r in db.tables["experiments"] if r["run_name"] == FT_A)
    row["is_deployed"], row["artifact_sha256"] = True, "the-deployed-hash"
    with pytest.raises(pr.PublishError, match="marked deployed"):
        pr.apply(inputs(), db, log=quiet)


def test_missing_dataset_version_row_is_refused():
    db = FakeDb()
    db.tables["dataset_versions"] = []
    with pytest.raises(pr.PublishError, match="dataset_versions row"):
        pr.apply(inputs(), db, log=quiet)
    assert db.writes() == []
