"""scripts/publish_results.py --compressed: int8 serving variants as separate experiment rows.

Offline and synthetic: files are written to tmp_path; no database, no model.
"""
from __future__ import annotations

import json

import pytest

from scripts import publish_results as pr
from shared.contracts import ComparisonRecord
from tests import test_publish_results as tp
from tests.test_publish_distilbert import FT_C, merged

FP = "f" * 64


def _write(tmp_path, *, fingerprint=FP, chosen_zs=True):
    comp, arts = tmp_path / "compression", tmp_path / "artifacts"
    comp.mkdir()
    base = merged()
    exps = {e.run_name: e for e in base.experiments}
    chosen = {"fine_tuned": (FT_C, FT_C + "__int8"), "zero_shot": (tp.ZS, tp.ZS + "__int8")}
    if not chosen_zs:
        chosen["zero_shot"] = (tp.ZS, None)
    sel = {"selection_split": "validation", "chosen": {}}
    evals, comps = [], []
    for kind, (parent, served) in chosen.items():
        sel["chosen"][kind] = {"parent_run": parent, "served_run": served,
                               "state_fingerprint_sha256": FP if served else None}
        if not served:
            continue
        m = tp.manifest(exps[parent]).model_copy(update={
            "run_name": served,
            "hyperparams": {"runtime_compression": {"method": "m", "scope": "linear",
                                                    "parent_run": parent,
                                                    "state_fingerprint_sha256": fingerprint}}})
        (arts / served).mkdir(parents=True)
        (arts / served / "manifest.json").write_text(m.model_dump_json())
        evals.append(tp.ev(served, "validation", 0.96).model_dump(mode="json"))
        comps.append(ComparisonRecord(split="validation", run_a=served, run_b=parent, delta=-0.01,
                                      ci_low=-0.02, ci_high=0.01, n_examples=100).model_dump(mode="json"))
    (comp / "selection_compression.json").write_text(json.dumps(sel))
    (comp / "evaluations_validation.json").write_text(json.dumps(evals))
    (comp / "comparisons_validation.json").write_text(json.dumps(comps))
    return base, comp, arts


def test_compressed_variants_are_publishable_and_never_selected_or_deployed(tmp_path):
    base, comp, arts = _write(tmp_path)
    inp = pr.load_compressed(base, comp, arts)
    assert pr.validate(inp) == []
    new = {e.run_name: e for e in inp.experiments if "runtime_compression" in e.hyperparams}
    assert set(new) == {FT_C + "__int8", tp.ZS + "__int8"}
    for e in new.values():
        assert e.is_selected is False and e.is_deployed is False
        assert "SERVING VARIANT" in e.notes and "not scored on test" in e.notes
    assert new[FT_C + "__int8"].artifact_sha256 == "sha-c"  # same source weights as the parent
    assert [e.run_name for e in inp.experiments if e.is_selected] == [FT_C]
    assert len(inp.experiments) == len(base.experiments) + 2


def test_unchosen_model_gets_no_variant(tmp_path):
    base, comp, arts = _write(tmp_path, chosen_zs=False)
    inp = pr.load_compressed(base, comp, arts)
    assert [e.run_name for e in inp.experiments if "runtime_compression" in e.hyperparams] == [FT_C + "__int8"]
    assert pr.validate(inp) == []


def test_fingerprint_mismatch_is_refused(tmp_path):
    base, comp, arts = _write(tmp_path, fingerprint="0" * 64)
    with pytest.raises(pr.PublishError, match="does not match selection_compression.json"):
        pr.load_compressed(base, comp, arts)


def test_compressed_variant_may_not_have_a_test_row(tmp_path):
    base, comp, arts = _write(tmp_path)
    inp = pr.load_compressed(base, comp, arts)
    inp.evaluations.append(tp.ev(FT_C + "__int8", "test", 0.93))
    assert any("has a TEST row" in p for p in pr.validate(inp))


def test_compressed_needs_distilbert_flag(capsys):
    assert pr.main(["--compressed"]) == 1
    assert "needs --distilbert" in capsys.readouterr().err
