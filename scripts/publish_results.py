"""Publish evaluated experiment results to Supabase (integrator-owned).

    .venv/bin/python -m scripts.publish_results            # dry run (default): no database
    .venv/bin/python -m scripts.publish_results --apply    # write to Supabase (service role)
    .venv/bin/python -m scripts.publish_results --distilbert           # dry run, DistilBERT active
    .venv/bin/python -m scripts.publish_results --distilbert --apply   # publish it
    .venv/bin/python -m scripts.publish_results --distilbert --compressed  # + int8 serving variants

``--compressed`` (needs --distilbert) adds the validated int8-weight serving variants from
results/experiments/compression/ (training/compress_eval.py): one experiment row per served
variant (``<run>__int8``; is_selected=false, is_deployed=false, hyperparams record the
compression and the parent run), its VALIDATION row and the paired variant-vs-original
comparison. No test row exists for a compressed variant.

``--distilbert`` adds the DistilBERT sweep (results/experiments/distilbert/) to the
BERT-Mini records and makes selection_distilbert.json the ACTIVE selection:
  * the three DistilBERT experiments are built from their committed manifests and Trainer
    run_config.json files (is_selected only for the DistilBERT winner, is_deployed=false);
  * their validation rows, the winner's test row and the paired comparisons are added;
  * every BERT-Mini file is read unchanged. In the published rows, the earlier BERT-Mini
    winner gets is_selected=false and a note naming it as the historical selection
    (results/experiments/selection.json stays in Git as the evidence);
  * the winner check is scoped to the selection's own leaderboard (the DistilBERT family)
    and applies its pre-registered tie rule; BERT-Mini is not compared for selection;
  * final_test_record.json must match the selection file and disclose the second test use;
  * with --apply, the database selection may move ONLY from the historical BERT-Mini winner
    to the DistilBERT winner. Any other selected row still stops the run.

Reads only the files workstream B writes under ``results/experiments/``:
``experiments.json`` (ExperimentRecord), ``evaluations.json`` (EvaluationRecord),
``comparisons.json`` (ComparisonRecord) and ``selection.json``. Also reads
``artifacts/<run>/manifest.json`` and ``results/dataset/<version>.json``. It never
reads message text, the raw corpus or score files.

Before anything is written, every check below must pass, or nothing is published:
  * all files exist and parse into the shared contract models;
  * run names are unique, and every evaluation/comparison names a known experiment;
  * each experiment's manifest exists and matches it (run_name, kind, base model and
    revision, dataset version, weights sha256);
  * selection.json used validation spam F1, names an existing fine-tuned winner whose
    validation spam F1 is the highest, and is the ONLY experiment with is_selected;
  * validation and test rows stay separate: one row per (run, split), and test rows
    exist only for the selected run and the zero-shot runs named in selection.json;
  * metric values lie inside their CIs, confusion counts add up, and n_examples/n_spam
    match the dataset version's published split counts;
  * no input record claims is_deployed=true (publishing never deploys).

Writes (--apply), in order, each idempotent:
  1. experiments: new run_names are INSERTED with is_deployed=false. Existing rows are
     UPDATED by id with a payload that has no is_deployed key, so any deployment
     status verified separately is preserved. This script never sets is_deployed=true.
  2. evaluation_results: upsert on (experiment_id, split).
  3. model_comparisons: upsert on (split, experiment_a_id, experiment_b_id, metric).
Rows in the database that are not in the files are reported and never deleted.

Database guards (--apply, checked before the first write):
  * the dataset_versions row exists;
  * an existing experiment with the same run_name has the same kind, base model,
    revision and dataset version (a run_name is never reused for a different model);
  * a deployed experiment's weights hash may not change;
  * no other experiment is already marked is_selected (selection is not silently moved);
  * already-published TEST metrics may not change (the test split is scored once).

PostgREST calls are not one transaction. If a run stops partway, rerun it: every step
is idempotent. Credentials come from SUPABASE_URL and SUPABASE_SERVICE_KEY (env or
the git-ignored .env) and are never printed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from pydantic import ValidationError

from shared.contracts import (
    PRIMARY_METRIC,
    REPORTED_METRICS,
    SELECTION_METRIC,
    SELECTION_SPLIT,
    ComparisonRecord,
    EvaluationRecord,
    ExperimentRecord,
    ModelManifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "experiments"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
DATASET_RESULTS_DIR = REPO_ROOT / "results" / "dataset"
DISTILBERT_DIR = RESULTS_DIR / "distilbert"
TRAINER_LOG_DIR = REPO_ROOT / "logs" / "trainer"
COMPRESSION_DIR = RESULTS_DIR / "compression"

EXPERIMENT_UPDATE_FIELDS = (
    # Everything in ExperimentRecord except run_name (the key) and is_deployed.
    "kind", "dataset_version", "base_model", "base_model_revision", "seed", "hyperparams",
    "selection_metric", "best_checkpoint_step", "train_examples", "train_duration_s",
    "train_device", "status", "is_selected", "artifact_sha256", "git_sha", "notes",
)
IDENTITY_FIELDS = ("kind", "base_model", "base_model_revision", "dataset_version")
TEST_SPLIT = "test"
EPS = 1e-9


class PublishError(Exception):
    """A check failed. Nothing (more) is written."""


# --------------------------------------------------------------------------- loading
@dataclass
class Inputs:
    experiments: List[ExperimentRecord]
    evaluations: List[EvaluationRecord]
    comparisons: List[ComparisonRecord]
    selection: Dict[str, Any]
    manifests: Dict[str, ModelManifest]
    dataset_counts: Dict[str, Dict[str, Dict[str, int]]]  # version -> split -> counts
    # Earlier selections kept as evidence (e.g. the BERT-Mini selection.json when the
    # DistilBERT selection is active). Their winners may keep their TEST rows.
    historical_selections: List[Dict[str, Any]] = field(default_factory=list)


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise PublishError(f"missing required file: {_rel(path)}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PublishError(f"{_rel(path)} is not valid JSON ({exc.msg})") from None


def _parse_list(path: Path, model) -> list:
    data = _read_json(path)
    if not isinstance(data, list):
        raise PublishError(f"{_rel(path)} must hold a JSON list")
    out = []
    for i, row in enumerate(data):
        try:
            out.append(model(**row))
        except (ValidationError, TypeError) as exc:
            raise PublishError(f"{_rel(path)} item {i}: does not match "
                               f"{model.__name__} ({exc.__class__.__name__})") from None
    return out


def load_inputs(results_dir: Path = RESULTS_DIR, artifacts_dir: Path = ARTIFACTS_DIR,
                dataset_dir: Path = DATASET_RESULTS_DIR) -> Inputs:
    experiments = _parse_list(results_dir / "experiments.json", ExperimentRecord)
    evaluations = _parse_list(results_dir / "evaluations.json", EvaluationRecord)
    comparisons = _parse_list(results_dir / "comparisons.json", ComparisonRecord)
    selection = _read_json(results_dir / "selection.json")
    if not isinstance(selection, dict):
        raise PublishError("selection.json must hold a JSON object")

    manifests: Dict[str, ModelManifest] = {}
    for e in experiments:
        path = artifacts_dir / e.run_name / "manifest.json"
        if not path.is_file():
            raise PublishError(f"missing manifest for {e.run_name}: artifacts/{e.run_name}/manifest.json")
        try:
            manifests[e.run_name] = ModelManifest(**json.loads(path.read_text(encoding="utf-8")))
        except (ValidationError, json.JSONDecodeError, TypeError):
            raise PublishError(f"manifest for {e.run_name} does not match ModelManifest") from None

    counts: Dict[str, Dict[str, Dict[str, int]]] = {}
    for version in sorted({e.dataset_version for e in experiments}):
        report = _read_json(dataset_dir / f"{version}.json")
        try:
            counts[version] = report["dataset_version_row"]["counts"]
        except (KeyError, TypeError):
            raise PublishError(f"results/dataset/{version}.json has no dataset_version_row.counts") from None
    return Inputs(experiments, evaluations, comparisons, selection, manifests, counts)


# --------------------------------------------------------------------------- DistilBERT
def _train_device(rc: Dict[str, Any]) -> Optional[str]:
    if not rc:
        return None
    plat = rc.get("platform", {})
    return f"cpu ({rc.get('train_threads')} threads, {plat.get('system')} {plat.get('machine')})"


def load_distilbert(base: Inputs, distil_dir: Optional[Path] = None,
                    artifacts_dir: Optional[Path] = None,
                    trainer_dir: Optional[Path] = None) -> Inputs:
    """``base`` (the BERT-Mini records, read unchanged) plus the DistilBERT sweep, with
    selection_distilbert.json as the ACTIVE selection and base.selection kept as historical.
    Builds new objects; no file is written."""
    distil_dir = distil_dir or DISTILBERT_DIR
    artifacts_dir = artifacts_dir or ARTIFACTS_DIR
    trainer_dir = trainer_dir or TRAINER_LOG_DIR
    sel_path = distil_dir / "selection_distilbert.json"
    sel = _read_json(sel_path)
    record = _read_json(distil_dir / "final_test_record.json")
    if not isinstance(sel, dict) or sel.get("family") != "distilbert":
        raise PublishError("selection_distilbert.json is not a DistilBERT selection")
    winner = sel.get("selected_fine_tuned_run")
    if record.get("selected_run") != winner:
        raise PublishError("final_test_record.json names a different run than selection_distilbert.json")
    if record.get("selection_sha256") != hashlib.sha256(sel_path.read_bytes()).hexdigest():
        raise PublishError("final_test_record.json was produced from a different selection file")
    if "second" not in str(record.get("test_split_use", "")):
        raise PublishError("final_test_record.json does not disclose the second use of the test split")

    historical = base.selection.get("selected_fine_tuned_run")
    runs = [r["run_name"] for r in sel.get("leaderboard_validation", [])]
    tied = set(sel.get("exact_tie_at_top") or [])
    manifests = dict(base.manifests)
    new_exps: List[ExperimentRecord] = []
    for r in runs:
        mp = artifacts_dir / r / "manifest.json"
        if not mp.is_file():
            raise PublishError(f"missing manifest for {r}: artifacts/{r}/manifest.json")
        try:
            m = ModelManifest(**json.loads(mp.read_text(encoding="utf-8")))
        except (ValidationError, json.JSONDecodeError, TypeError):
            raise PublishError(f"manifest for {r} does not match ModelManifest") from None
        manifests[r] = m
        rc_path = trainer_dir / r / "run_config.json"
        rc = json.loads(rc_path.read_text(encoding="utf-8")) if rc_path.is_file() else {}
        weights = next((f.sha256 for f in m.files if f.path == "model.safetensors"), None)
        note = (f"DistilBERT sweep (brief variant A); changed factor(s) vs anchor: "
                f"{m.hyperparams.get('changed_factor')}; ranked by selection_distilbert.json")
        if r in tied:
            note += ("; EXACT validation tie at the top, resolved by the pre-registered order"
                     + (" (selected)" if r == winner else " (not selected)"))
        new_exps.append(ExperimentRecord(
            run_name=r, kind="fine_tuned", dataset_version=m.dataset_version,
            base_model=m.base_model, base_model_revision=m.base_model_revision, seed=m.seed,
            hyperparams=m.hyperparams, best_checkpoint_step=m.best_checkpoint_step,
            train_examples=rc.get("train_examples"), train_duration_s=rc.get("train_duration_s"),
            train_device=_train_device(rc), is_selected=(r == winner), is_deployed=False,
            artifact_sha256=weights, git_sha=m.git_sha, notes=note))

    old_exps = []
    for e in base.experiments:
        if e.run_name == historical:
            e = e.model_copy(update={
                "is_selected": False,
                "notes": (f"{e.notes + '; ' if e.notes else ''}HISTORICAL selection: validation "
                          "winner of the BERT-Mini sweep (results/experiments/selection.json, "
                          "frozen 2026-12-08); superseded for deployment by "
                          f"{winner} (selection_distilbert.json) because the brief requires "
                          "distilbert-base-uncased; kept as supplementary evidence")})
        old_exps.append(e)

    evals = list(base.evaluations)
    evals += _parse_list(distil_dir / "evaluations_validation.json", EvaluationRecord)
    evals += _parse_list(distil_dir / "evaluations_test.json", EvaluationRecord)
    comps = list(base.comparisons)
    comps += _parse_list(distil_dir / "comparisons_validation.json", ComparisonRecord)
    comps += _parse_list(distil_dir / "comparisons_test.json", ComparisonRecord)

    counts = dict(base.dataset_counts)
    for e in new_exps:
        if e.dataset_version not in counts:
            raise PublishError(f"{e.run_name}: dataset version {e.dataset_version} has no published counts")
    return Inputs(old_exps + new_exps, evals, comps, sel, manifests, counts,
                  historical_selections=[*base.historical_selections, base.selection])


# --------------------------------------------------------------------------- compression
def load_compressed(base: Inputs, comp_dir: Optional[Path] = None,
                    artifacts_dir: Optional[Path] = None) -> Inputs:
    """``base`` plus the int8-weight serving variants chosen on validation. No file is written."""
    comp_dir = comp_dir or COMPRESSION_DIR
    artifacts_dir = artifacts_dir or ARTIFACTS_DIR
    sel = _read_json(comp_dir / "selection_compression.json")
    if not isinstance(sel, dict) or sel.get("selection_split") != SELECTION_SPLIT:
        raise PublishError("selection_compression.json must be a validation-only choice")
    exps = {e.run_name: e for e in base.experiments}
    manifests = dict(base.manifests)
    new: List[ExperimentRecord] = []
    for kind, c in (sel.get("chosen") or {}).items():
        served, parent = c.get("served_run"), c.get("parent_run")
        if not served:
            continue
        if parent not in exps or exps[parent].kind != kind:
            raise PublishError(f"compressed variant {served}: parent {parent} is not a published {kind} run")
        mp = artifacts_dir / served / "manifest.json"
        if not mp.is_file():
            raise PublishError(f"missing derived manifest artifacts/{served}/manifest.json")
        try:
            m = ModelManifest(**json.loads(mp.read_text(encoding="utf-8")))
        except (ValidationError, json.JSONDecodeError, TypeError):
            raise PublishError(f"derived manifest for {served} does not match ModelManifest") from None
        spec = m.hyperparams.get("runtime_compression") or {}
        if (m.run_name != served or spec.get("parent_run") != parent
                or spec.get("state_fingerprint_sha256") != c.get("state_fingerprint_sha256")):
            raise PublishError(f"derived manifest for {served} does not match selection_compression.json")
        manifests[served] = m
        p = exps[parent]
        new.append(p.model_copy(update={
            "run_name": served, "hyperparams": m.hyperparams, "is_selected": False,
            "is_deployed": False, "train_duration_s": None, "train_device": None,
            "notes": (f"SERVING VARIANT of {parent} (same trained weights, no retraining): "
                      f"{spec.get('method')}, scope {spec.get('scope')}; chosen on VALIDATION "
                      "fidelity only (selection_compression.json); not scored on test")}))
    evals = list(base.evaluations) + _parse_list(comp_dir / "evaluations_validation.json", EvaluationRecord)
    comps = list(base.comparisons) + _parse_list(comp_dir / "comparisons_validation.json", ComparisonRecord)
    return Inputs(base.experiments + new, evals, comps, base.selection, manifests,
                  base.dataset_counts, historical_selections=base.historical_selections)


# --------------------------------------------------------------------------- validation
def _dupes(items: Iterable) -> List:
    seen, out = set(), []
    for x in items:
        if x in seen and x not in out:
            out.append(x)
        seen.add(x)
    return out


def validate(inp: Inputs) -> List[str]:
    """Return a list of problems (empty means publishable). Pure: no I/O."""
    problems: List[str] = []
    exps = {e.run_name: e for e in inp.experiments}

    # --- run names
    for name in _dupes(e.run_name for e in inp.experiments):
        problems.append(f"experiments.json: duplicate run_name {name}")
    if not inp.experiments:
        problems.append("experiments.json is empty")
    for ev in inp.evaluations:
        if ev.run_name not in exps:
            problems.append(f"evaluations.json: unknown run_name {ev.run_name}")
    for c in inp.comparisons:
        for r in (c.run_a, c.run_b):
            if r not in exps:
                problems.append(f"comparisons.json: unknown run_name {r}")
        if c.run_a == c.run_b:
            problems.append(f"comparisons.json: {c.run_a} compared with itself")

    # --- manifests match experiments
    for name, e in exps.items():
        m = inp.manifests.get(name)
        if m is None:
            problems.append(f"{name}: no manifest")
            continue
        if m.run_name != name:
            problems.append(f"{name}: manifest run_name is {m.run_name}")
        for f in ("kind", "base_model", "base_model_revision"):
            if getattr(m, f) != getattr(e, f):
                problems.append(f"{name}: manifest {f} differs from experiments.json")
        if e.kind == "fine_tuned":
            if m.dataset_version != e.dataset_version:
                problems.append(f"{name}: manifest dataset_version differs from experiments.json")
            weights = next((f.sha256 for f in m.files if f.path == "model.safetensors"), None)
            if weights is None or weights != e.artifact_sha256:
                problems.append(f"{name}: artifact_sha256 does not match the manifest's model.safetensors")

    # --- never deploy by publishing
    for e in inp.experiments:
        if e.is_deployed:
            problems.append(f"{e.run_name}: is_deployed=true in experiments.json; publishing never "
                            "marks a model deployed (set it only after verifying the live service)")

    # --- selection (validation only)
    sel = inp.selection
    winner = sel.get("selected_fine_tuned_run")
    baseline = sel.get("zero_shot_baseline_run")
    zs_allowed = {baseline, *(sel.get("zero_shot_diagnostic_runs") or [])} - {None}
    historical = [h.get("selected_fine_tuned_run") for h in inp.historical_selections]
    for h in inp.historical_selections:
        zs_allowed |= {h.get("zero_shot_baseline_run"), *(h.get("zero_shot_diagnostic_runs") or [])} - {None}
    for h in historical:
        if h not in exps or exps[h].kind != "fine_tuned":
            problems.append(f"historical selection {h} is not a fine-tuned experiment")
        if h == winner:
            problems.append(f"{h} is both the active and a historical selection")
    test_allowed = {winner, *historical} | zs_allowed
    if sel.get("selection_split") != SELECTION_SPLIT:
        problems.append(f"selection.json: selection_split must be '{SELECTION_SPLIT}'")
    if sel.get("selection_metric") != SELECTION_METRIC:
        problems.append(f"selection.json: selection_metric must be '{SELECTION_METRIC}'")
    if winner not in exps or exps[winner].kind != "fine_tuned":
        problems.append("selection.json: selected_fine_tuned_run is not a fine-tuned experiment")
    if baseline not in exps or exps[baseline].kind != "zero_shot":
        problems.append("selection.json: zero_shot_baseline_run is not a zero-shot experiment")
    for r in zs_allowed:
        if r in exps and exps[r].kind != "zero_shot":
            problems.append(f"selection.json: {r} is listed as zero-shot but is not")
    selected = [e.run_name for e in inp.experiments if e.is_selected]
    if selected != [winner]:
        problems.append(f"is_selected must be true for exactly the selection winner "
                        f"({winner}); found {selected or 'none'}")

    # --- evaluations: one per (run, split); validation vs test kept apart
    for key in _dupes((ev.run_name, ev.split) for ev in inp.evaluations):
        problems.append(f"evaluations.json: duplicate row for {key}")
    val = {ev.run_name: ev for ev in inp.evaluations if ev.split == SELECTION_SPLIT}
    for name, e in exps.items():
        if e.kind == "fine_tuned" and name not in val:
            problems.append(f"{name}: no validation evaluation")
    # The winner is compared with the runs its own selection ranked (its leaderboard, e.g. the
    # DistilBERT family); without a leaderboard, with every fine-tuned run.
    family = [r.get("run_name") for r in (sel.get("leaderboard_validation") or [])]
    for r in family:
        if r not in exps or r not in val:
            problems.append(f"selection leaderboard run {r} has no experiment or validation row")
    if winner in val and exps[winner].kind == "fine_tuned":
        pool = family or [n for n in val if n in exps and exps[n].kind == "fine_tuned"]
        ft_val = {n: val[n].f1_spam.value for n in pool if n in val}
        best = max(ft_val.values())
        tol = sel.get("tie_tolerance")
        order = sel.get("tie_order")
        if tol is not None and order:
            tied = [n for n in order if n in ft_val and best - ft_val[n] <= float(tol)]
            if not tied or tied[0] != winner:
                problems.append(f"selection winner {winner} is not the first of the runs tied at "
                                f"the best validation spam F1 under its pre-registered order {tied}")
        elif ft_val[winner] + EPS < best:
            problems.append(f"selection.json winner {winner} does not have the highest "
                            f"validation spam F1 ({ft_val[winner]:.4f} < {best:.4f})")
    for ev in inp.evaluations:
        if ev.split == TEST_SPLIT and ev.run_name not in test_allowed:
            problems.append(f"{ev.run_name}: has a TEST row but is neither the selected run, a "
                            "historical selection, nor a zero-shot run named in a selection")

    # --- metric sanity and split counts
    for ev in inp.evaluations:
        tag = f"{ev.run_name}/{ev.split}"
        for m in REPORTED_METRICS:
            v = getattr(ev, m)
            if not all(math.isfinite(x) and -EPS <= x <= 1 + EPS for x in (v.value, v.ci_low, v.ci_high)):
                problems.append(f"{tag}: {m} outside [0, 1]")
            elif not (v.ci_low - EPS <= v.value <= v.ci_high + EPS):
                problems.append(f"{tag}: {m} value is outside its CI")
        conf = ev.confusion
        if set(conf) != {"tp", "fp", "fn", "tn"}:
            problems.append(f"{tag}: confusion must have tp, fp, fn, tn")
        else:
            if sum(conf.values()) != ev.n_examples:
                problems.append(f"{tag}: confusion counts do not add up to n_examples")
            if conf["tp"] + conf["fn"] != ev.n_spam:
                problems.append(f"{tag}: tp + fn does not equal n_spam")
        e = exps.get(ev.run_name)
        split_counts = inp.dataset_counts.get(e.dataset_version, {}).get(ev.split) if e else None
        if split_counts is None:
            problems.append(f"{tag}: no published counts for split '{ev.split}'")
        else:
            expected_n = split_counts["ham"] + split_counts["spam"]
            if ev.n_examples != expected_n or ev.n_spam != split_counts["spam"]:
                problems.append(f"{tag}: n_examples/n_spam ({ev.n_examples}/{ev.n_spam}) differ "
                                f"from the dataset's {ev.split} split ({expected_n}/{split_counts['spam']})")

    # --- comparisons
    for key in _dupes((c.split, c.run_a, c.run_b, c.metric) for c in inp.comparisons):
        problems.append(f"comparisons.json: duplicate row for {key}")
    pairs = {(c.split, c.run_a, c.run_b, c.metric) for c in inp.comparisons}
    for (split, a, b, metric) in pairs:
        if (split, b, a, metric) in pairs:
            problems.append(f"comparisons.json: {a} vs {b} ({split}) appears in both directions")
    for c in inp.comparisons:
        if not (c.ci_low - EPS <= c.delta <= c.ci_high + EPS):
            problems.append(f"comparison {c.run_a} - {c.run_b} ({c.split}): delta outside its CI")
        if c.split == TEST_SPLIT:
            for r in (c.run_a, c.run_b):
                if r not in test_allowed:
                    problems.append(f"test comparison uses {r}, which may not be scored on test")
    return problems


# --------------------------------------------------------------------------- rows
def experiment_payload(e: ExperimentRecord) -> Dict[str, Any]:
    """Update payload: no run_name key, and deliberately no is_deployed key."""
    d = e.model_dump(mode="json")
    return {k: d[k] for k in EXPERIMENT_UPDATE_FIELDS}


def experiment_insert_row(e: ExperimentRecord) -> Dict[str, Any]:
    return {"run_name": e.run_name, **experiment_payload(e), "is_deployed": False}


def evaluation_row(ev: EvaluationRecord, experiment_id: int) -> Dict[str, Any]:
    row: Dict[str, Any] = {"experiment_id": experiment_id, "split": ev.split,
                           "n_examples": ev.n_examples, "n_spam": ev.n_spam}
    for m in REPORTED_METRICS:
        v = getattr(ev, m)
        row[m], row[f"{m}_ci_low"], row[f"{m}_ci_high"] = v.value, v.ci_low, v.ci_high
    row.update(confusion=ev.confusion, bootstrap_samples=ev.bootstrap_samples,
               bootstrap_seed=ev.bootstrap_seed, latency_ms_p50=ev.latency_ms_p50,
               latency_ms_p95=ev.latency_ms_p95, eval_device=ev.eval_device)
    return row


def comparison_row(c: ComparisonRecord, ids: Dict[str, int]) -> Dict[str, Any]:
    return {"split": c.split, "experiment_a_id": ids[c.run_a], "experiment_b_id": ids[c.run_b],
            "metric": c.metric, "delta": c.delta, "ci_low": c.ci_low, "ci_high": c.ci_high,
            "method": c.method, "bootstrap_samples": c.bootstrap_samples,
            "bootstrap_seed": c.bootstrap_seed, "n_examples": c.n_examples}


# --------------------------------------------------------------------------- reporting
def describe_plan(inp: Inputs) -> List[str]:
    sel = inp.selection
    lines = [
        f"dataset version(s): {', '.join(sorted(inp.dataset_counts))}",
        f"{'ACTIVE ' if inp.historical_selections else ''}selection: "
        f"{sel.get('selected_fine_tuned_run')} (validation {PRIMARY_METRIC}); "
        f"zero-shot baseline: {sel.get('zero_shot_baseline_run')}",
    ]
    for h in inp.historical_selections:
        lines.append(f"historical selection kept as evidence: {h.get('selected_fine_tuned_run')} "
                     "(is_selected -> false in the published row; its file is unchanged)")
    if sel.get("exact_tie_at_top"):
        lines.append(f"note: exact validation tie {sel['exact_tie_at_top']}, resolved by the "
                     "pre-registered order")
    if sel.get("family"):
        lines.append(f"note: the winner is ranked within the {sel['family']} family only "
                     "(pre-registered deployment rule); other families are not compared for selection")
    if sel.get("test_split_disclosure"):
        lines.append("note: the active run's TEST result is a second, disclosed use of the test split")
    lines.append(f"experiments ({len(inp.experiments)}):")
    for e in inp.experiments:
        lines.append(f"  {e.run_name:40s} {e.kind:10s} is_selected={str(e.is_selected).lower()}")
    lines.append("  is_deployed: new rows -> false; existing rows -> left unchanged")
    for split in ("validation", "test", "adversarial_local"):
        rows = sorted((ev for ev in inp.evaluations if ev.split == split),
                      key=lambda ev: -ev.f1_spam.value)
        if rows:
            lines.append(f"evaluation_results [{split}] ({len(rows)}):")
            for ev in rows:
                f = ev.f1_spam
                lines.append(f"  {ev.run_name:40s} spam F1 {f.value:.4f} "
                             f"[{f.ci_low:.4f}, {f.ci_high:.4f}] n={ev.n_examples}")
    if not any(ev.split == TEST_SPLIT for ev in inp.evaluations):
        lines.append("evaluation_results [test]: none yet (test split not scored)")
    lines.append(f"model_comparisons ({len(inp.comparisons)}):")
    for c in inp.comparisons:
        lines.append(f"  [{c.split}] {c.run_a} - {c.run_b}: {c.metric} {c.delta:+.4f} "
                     f"[{c.ci_low:+.4f}, {c.ci_high:+.4f}]")
    return lines


# --------------------------------------------------------------------------- database
def _close(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9
    return a == b


def apply(inp: Inputs, client: Any, log=print,
          allow_selection_move_from: Optional[str] = None) -> Dict[str, int]:
    """Write to Supabase. Every guard runs before the first write.

    ``allow_selection_move_from``: the ONE run that may currently be selected in the
    database and will be unselected by this publish (the historical selection). Any other
    selected row still stops the run."""
    names = [e.run_name for e in inp.experiments]
    winner = inp.selection["selected_fine_tuned_run"]

    # ---- guards (reads only)
    for version in inp.dataset_counts:
        found = (client.table("dataset_versions").select("dataset_version")
                 .eq("dataset_version", version).execute().data or [])
        if not found:
            raise PublishError(f"dataset_versions row {version} is not in the database "
                               "(run scripts.load_sms --apply first)")

    cols = "id,run_name,is_deployed,is_selected,artifact_sha256," + ",".join(IDENTITY_FIELDS)
    existing = {r["run_name"]: r for r in
                (client.table("experiments").select(cols).in_("run_name", names).execute().data or [])}
    for e in inp.experiments:
        row = existing.get(e.run_name)
        if row is None:
            continue
        for f in IDENTITY_FIELDS:
            if row.get(f) != getattr(e, f):
                raise PublishError(f"{e.run_name}: database row has a different {f}; a run_name "
                                   "is never reused for a different model")
        if row.get("is_deployed") and row.get("artifact_sha256") != e.artifact_sha256:
            raise PublishError(f"{e.run_name} is marked deployed and its weights hash would change")

    other_selected = [r["run_name"] for r in
                      (client.table("experiments").select("run_name").eq("is_selected", "true")
                       .execute().data or []) if r["run_name"] != winner]
    if other_selected:
        movable = (allow_selection_move_from is not None
                   and other_selected == [allow_selection_move_from]
                   and allow_selection_move_from in {h.get("selected_fine_tuned_run")
                                                     for h in inp.historical_selections})
        if not movable:
            raise PublishError(f"another experiment is already selected in the database "
                               f"({', '.join(other_selected)}); refusing to move the selection")
        log(f"selection will move: {allow_selection_move_from} -> {winner} (explicit, historical "
            "selection kept as evidence)")

    existing_ids = [r["id"] for r in existing.values()]
    published = {}
    if existing_ids:
        for r in (client.table("evaluation_results").select("*")
                  .in_("experiment_id", existing_ids).execute().data or []):
            published[(r["experiment_id"], r["split"])] = r
    for ev in inp.evaluations:
        row = existing.get(ev.run_name)
        if ev.split != TEST_SPLIT or row is None:
            continue
        old = published.get((row["id"], TEST_SPLIT))
        if old is None:
            continue
        new = evaluation_row(ev, row["id"])
        changed = [k for k in new if k.startswith(tuple(REPORTED_METRICS)) and not _close(old.get(k), new[k])]
        if changed:
            raise PublishError(f"{ev.run_name}: published TEST metrics would change "
                               f"({', '.join(sorted(changed))}); the test split is scored once")

    # ---- 1. experiments
    stats = {"experiments_inserted": 0, "experiments_updated": 0,
             "evaluations_upserted": 0, "comparisons_upserted": 0}
    # Updates first (this is where a historical selection is unselected), then inserts, so
    # two rows are never selected at the same time.
    for e in inp.experiments:
        row = existing.get(e.run_name)
        if row is not None:
            client.table("experiments").update(experiment_payload(e)).eq("id", row["id"]).execute()
            stats["experiments_updated"] += 1
            log(f"updated {e.run_name} (is_deployed left as {str(bool(row.get('is_deployed'))).lower()})")
    to_insert = [experiment_insert_row(e) for e in inp.experiments if e.run_name not in existing]
    if to_insert:
        client.table("experiments").insert(to_insert).execute()
        stats["experiments_inserted"] = len(to_insert)
        log(f"inserted {len(to_insert)} experiment(s) with is_deployed=false: "
            + ", ".join(r["run_name"] for r in to_insert))

    ids = {r["run_name"]: int(r["id"]) for r in
           (client.table("experiments").select("id,run_name").in_("run_name", names).execute().data or [])}
    missing = [n for n in names if n not in ids]
    if missing:
        raise PublishError(f"experiments not found after write: {', '.join(missing)}")

    # ---- 2. evaluation_results
    eval_rows = [evaluation_row(ev, ids[ev.run_name]) for ev in inp.evaluations]
    if eval_rows:
        client.table("evaluation_results").upsert(eval_rows, on_conflict="experiment_id,split").execute()
        stats["evaluations_upserted"] = len(eval_rows)
        log(f"upserted {len(eval_rows)} evaluation row(s)")

    # ---- 3. model_comparisons
    comp_rows = [comparison_row(c, ids) for c in inp.comparisons]
    if comp_rows:
        client.table("model_comparisons").upsert(
            comp_rows, on_conflict="split,experiment_a_id,experiment_b_id,metric").execute()
        stats["comparisons_upserted"] = len(comp_rows)
        log(f"upserted {len(comp_rows)} comparison row(s)")

    # ---- report (never delete) rows the files do not contain
    id_list = list(ids.values())
    db_evals = client.table("evaluation_results").select("experiment_id,split") \
        .in_("experiment_id", id_list).execute().data or []
    want = {(r["experiment_id"], r["split"]) for r in eval_rows}
    extra = [r for r in db_evals if (r["experiment_id"], r["split"]) not in want]
    by_id = {v: k for k, v in ids.items()}
    for r in extra:
        log(f"note: database also has {by_id.get(r['experiment_id'])}/{r['split']}, "
            "which is not in the files (left unchanged)")
    if len(db_evals) - len(extra) != len(eval_rows):
        raise PublishError("evaluation row count after upsert does not match the files")
    return stats


def make_client():
    url, key = os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_SERVICE_KEY")
    missing = [n for n, v in (("SUPABASE_URL", url), ("SUPABASE_SERVICE_KEY", key)) if not v]
    if missing:
        raise PublishError(f"--apply needs env vars: {', '.join(missing)} (values are never printed)")
    from supabase import create_client  # lazy: the dry run needs no client
    return create_client(url, key)


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(REPO_ROOT / ".env", override=False)


# --------------------------------------------------------------------------- main
def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--apply", action="store_true",
                   help="write to Supabase (default is a dry run that needs no database)")
    p.add_argument("--distilbert", action="store_true",
                   help="add the DistilBERT sweep and make selection_distilbert.json the active "
                        "selection (the BERT-Mini selection is kept as historical evidence)")
    p.add_argument("--compressed", action="store_true",
                   help="with --distilbert: also add the validated int8-weight serving variants")
    args = p.parse_args(argv)
    if args.compressed and not args.distilbert:
        print("ERROR: --compressed needs --distilbert", file=sys.stderr)
        return 1
    try:
        inp = load_inputs()
        move_from = None
        if args.distilbert:
            move_from = inp.selection.get("selected_fine_tuned_run")
            inp = load_distilbert(inp)
        if args.compressed:
            inp = load_compressed(inp)
            for e in inp.experiments:
                if "runtime_compression" in e.hyperparams:
                    print(f"compressed serving variant: {e.run_name} "
                          f"(parent {e.hyperparams['runtime_compression']['parent_run']}, "
                          "validation only, not selected, not deployed)")
        problems = validate(inp)
        if problems:
            print("NOT PUBLISHABLE. Fix these first (nothing was written):", file=sys.stderr)
            for msg in problems:
                print(f"  - {msg}", file=sys.stderr)
            return 1
        print("all checks passed")
        for line in describe_plan(inp):
            print(line)
        if not args.apply:
            print("dry run: no database contacted, nothing written (use --apply to publish)")
            return 0
        _load_dotenv()
        stats = apply(inp, make_client(), allow_selection_move_from=move_from)
        print("published: " + ", ".join(f"{k}={v}" for k, v in stats.items()))
        return 0
    except PublishError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
