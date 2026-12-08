"""training/evaluate_distilbert.py: the pre-registered tie rule and the manifest checks.

Offline: no torch, no weights, no data. The scoring stage itself needs the saved weights
and is exercised by running it, not here.
"""
from __future__ import annotations

import json

import pytest

from training import evaluate_distilbert as ed
from training.configs import DISTILBERT_ORDER, get_config, run_name

A, B, C = (run_name(k) for k in DISTILBERT_ORDER)  # anchor, lr2e-5, bs16_ep4


def test_exact_tie_goes_to_the_earlier_preregistered_config():
    f1 = {A: 0.9680851063829787, B: 0.9621621621621622, C: 0.9680851063829787}
    assert ed.rank(f1) == [[A, C], [B]]
    # Order of insertion does not matter, only DISTILBERT_ORDER does.
    assert ed.rank({C: f1[C], B: f1[B], A: f1[A]})[0] == [A, C]


def test_tie_tolerance_is_1e_12_and_no_wider():
    assert ed.rank({A: 0.9, C: 0.9 + 5e-13, B: 0.5})[0] == [A, C]      # within 1e-12: tie
    assert ed.rank({A: 0.9, C: 0.9 + 1e-9, B: 0.5}) == [[C], [A], [B]]  # beyond: C strictly wins


def test_strict_winner_is_not_overridden_by_order():
    assert ed.rank({A: 0.95, B: 0.97, C: 0.96})[0] == [B]


def _write_manifest(tmp_path, key, **over):
    cfg = get_config(key)
    repo, rev = ed.FT_BASES[ed.DISTILBERT_BASE_KEY]
    hp = {k: v for k, v in cfg.items() if k not in ("seed", "base_key")}
    hp.update(train_threads=4, data_pipeline="hf_datasets")
    m = {"run_name": run_name(key), "kind": "fine_tuned", "base_model": repo,
         "base_model_revision": rev, "seed": cfg["seed"], "decision_threshold": 0.5,
         "hyperparams": hp}
    for k, v in over.items():
        if k in hp:
            m["hyperparams"][k] = v
        else:
            m[k] = v
    d = tmp_path / run_name(key)
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps(m))


def test_check_run_accepts_the_preregistered_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(ed, "ARTIFACTS_DIR", tmp_path)
    _write_manifest(tmp_path, DISTILBERT_ORDER[2])
    assert ed.check_run(DISTILBERT_ORDER[2])["run_name"] == C


@pytest.mark.parametrize("over,needle", [
    ({"learning_rate": 3e-5}, "learning_rate"),
    ({"per_device_train_batch_size": 8}, "per_device_train_batch_size"),
    ({"num_train_epochs": 5}, "num_train_epochs"),
    ({"base_model": "google/bert_uncased_L-4_H-256_A-4"}, "base model"),
    ({"data_pipeline": "torch_dataset"}, "data_pipeline"),
    ({"seed": 7}, "seed"),
])
def test_check_run_rejects_drift_from_preregistration(tmp_path, monkeypatch, over, needle):
    monkeypatch.setattr(ed, "ARTIFACTS_DIR", tmp_path)
    _write_manifest(tmp_path, DISTILBERT_ORDER[0], **over)
    with pytest.raises(SystemExit, match=needle):
        ed.check_run(DISTILBERT_ORDER[0])


def test_outputs_never_touch_bertmini_records():
    for p in (ed.EVALS, ed.COMPS, ed.SELECTION_DB, ed.SCORES):
        assert ed.OUT_DIR in p.parents or p == ed.SCORES
    assert ed.SELECTION_DB.name == "selection_distilbert.json"
    assert ed.BERTMINI_SELECTION.name == "selection.json"
    assert ed.BERTMINI_SELECTION not in (ed.EVALS, ed.COMPS, ed.SELECTION_DB)


def test_select_refuses_to_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(ed, "SELECTION_DB", tmp_path / "selection_distilbert.json")
    monkeypatch.setattr(ed, "EVALS", tmp_path / "evals.json")
    (tmp_path / "selection_distilbert.json").write_text("{}")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        ed.stage_select()


def test_disclosure_names_prior_test_use():
    t = ed.TEST_DISCLOSURE
    assert "already scored once" in t and "second" in t and "not a first untouched" in t
