"""Evaluation, selection and the one-time test report (workstream B).

Stages (run in this order; each refuses to run out of order):

    .venv/bin/python -m training.evaluate --stage validation   # leaderboard, all runs
    .venv/bin/python -m training.evaluate --stage select       # writes selection.json
    .venv/bin/python -m training.evaluate --stage test         # ONCE, selected + zero-shot

All scores come from ``shared.inference.load_scorer``, the code path the API serves.
torch is pinned to 1 thread (as on Render). Metrics and bootstrap CIs come from
``training/metrics.py`` (tested in tests/test_metrics_core.py).

Zero-shot runs:
* ``zero_shot_mobilebert_mnli``          the PRIMARY baseline, frozen a priori (thr 0.5).
* ``zero_shot_mobilebert_mnli_valtuned`` OPTIONAL diagnostic: the same probabilities with
  the threshold that maximises VALIDATION spam F1 (training.metrics.best_threshold_by_f1).
  Never selected or deployed as "the baseline"; reported alongside the primary row.

Outputs in results/experiments/: evaluations.json, comparisons.json, experiments.json,
selection.json, diagnostics.json (AUROC / PR-AUC, thresholds) and scores/<run>__<split>.json
(per-example P(spam) and gold label, no text).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from shared.contracts import (BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, ComparisonRecord,  # noqa: E402
                              EvaluationRecord, ExperimentRecord, ModelManifest)
from shared.inference import configure_torch_threads, load_manifest, load_scorer  # noqa: E402
from shared.sms_data import dataset_version_info, load_records, split_texts  # noqa: E402
from training.artifact_utils import weights_sha256  # noqa: E402
from training.common import (ARTIFACTS_DIR, RESULTS_DIR, TRAINER_LOG_DIR, git_sha,  # noqa: E402
                             now_utc, write_json)
from training.configs import CONFIG_ORDER, SELECTION_RULE, run_name  # noqa: E402
from training.metrics import (auroc, average_precision, best_threshold_by_f1,  # noqa: E402
                              bootstrap_metrics, confusion, latency_percentiles,
                              paired_bootstrap_delta, threshold_labels)

ZS_RUN = "zero_shot_mobilebert_mnli"
ZS_TUNED_RUN = "zero_shot_mobilebert_mnli_valtuned"
SCORES_DIR = RESULTS_DIR / "scores"
SELECTION = RESULTS_DIR / "selection.json"
EVAL_DEVICE = f"cpu ({platform.system()} {platform.machine()}, 1 torch thread)"
LATENCY_N = 100
LATENCY_WARMUP = 5


# --------------------------------------------------------------------------- io
def _load(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def _manifest_path(run: str) -> Path:
    return ARTIFACTS_DIR / run / "manifest.json"


def _ft_runs() -> list[str]:
    return [run_name(k) for k in CONFIG_ORDER if _manifest_path(run_name(k)).exists()]


def _score(run: str, split: str, texts, labels, scorer_cache: dict) -> list[float]:
    """Score a split once and cache P(spam) (no text) under results/experiments/scores."""
    path = SCORES_DIR / f"{run}__{split}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached["labels"] == list(labels):
            return cached["p_spam"]
    if run not in scorer_cache:
        scorer_cache[run] = load_scorer(_manifest_path(run))
    t0 = time.time()
    probs = scorer_cache[run].spam_probabilities(texts)
    write_json(path, {"run_name": run, "split": split, "n": len(labels),
                      "scored_s": round(time.time() - t0, 2),
                      "labels": list(labels), "p_spam": [round(p, 7) for p in probs]})
    return probs


def _latency(scorer, texts) -> tuple[float, float]:
    for t in texts[:LATENCY_WARMUP]:
        scorer.spam_probabilities([t])
    ms = []
    for t in texts[:LATENCY_N]:
        t0 = time.perf_counter()
        scorer.spam_probabilities([t])
        ms.append((time.perf_counter() - t0) * 1000)
    p50, p95 = latency_percentiles(ms)
    return round(p50, 2), round(p95, 2)


def _eval_record(run, split, labels, probs, threshold, latency=None) -> EvaluationRecord:
    preds = threshold_labels(probs, threshold)
    bm = bootstrap_metrics(labels, preds)
    return EvaluationRecord(
        run_name=run, split=split, n_examples=len(labels), n_spam=int(sum(labels)),
        f1_spam=bm["f1_spam"], precision_spam=bm["precision_spam"],
        recall_spam=bm["recall_spam"], accuracy=bm["accuracy"],
        confusion=confusion(labels, preds), bootstrap_samples=BOOTSTRAP_SAMPLES,
        bootstrap_seed=BOOTSTRAP_SEED,
        latency_ms_p50=latency[0] if latency else None,
        latency_ms_p95=latency[1] if latency else None, eval_device=EVAL_DEVICE)


def _comparison(split, run_a, run_b, labels, preds_a, preds_b) -> ComparisonRecord:
    d = paired_bootstrap_delta(labels, preds_a, preds_b)
    return ComparisonRecord(split=split, run_a=run_a, run_b=run_b, delta=d["delta"],
                            ci_low=d["ci_low"], ci_high=d["ci_high"],
                            n_examples=d["n_examples"])


def _upsert(path: Path, rows: list[dict], key) -> None:
    existing = [r for r in _load(path, []) if key(r) not in {key(x) for x in rows}]
    write_json(path, existing + rows)


def _threshold(run: str) -> float:
    return load_manifest(_manifest_path(run)).decision_threshold


# --------------------------------------------------------------------------- stages
def stage_validation() -> None:
    if any(r["split"] == "test" for r in _load(RESULTS_DIR / "evaluations.json", [])):
        raise SystemExit("test results already exist; validation leaderboard is frozen")
    configure_torch_threads(1)
    records = load_records()
    texts, labels = split_texts(records, "validation")
    cache: dict = {}
    probs = {r: _score(r, "validation", texts, labels, cache) for r in _ft_runs() + [ZS_RUN]}

    # optional validation-tuned zero-shot threshold (diagnostic run, never "the baseline")
    thr, f1 = best_threshold_by_f1(labels, probs[ZS_RUN], prefer=0.5)
    base = load_manifest(_manifest_path(ZS_RUN))
    tuned = base.model_copy(update={
        "run_name": ZS_TUNED_RUN, "decision_threshold": round(thr, 7),
        "hyperparams": {**base.hyperparams, "calibration": "threshold tuned on VALIDATION",
                        "threshold_source": "argmax validation spam F1 over observed scores; "
                        "ties -> closest to 0.5, then larger",
                        "validation_f1_at_threshold": f1,
                        "role": "diagnostic only; not the baseline, not deployed"},
        "created_at": now_utc()})
    write_json(_manifest_path(ZS_TUNED_RUN), tuned.model_dump(mode="json"))
    probs[ZS_TUNED_RUN] = probs[ZS_RUN]

    evals, diags = [], {}
    for run, p in probs.items():
        evals.append(_eval_record(run, "validation", labels, p, _threshold(run)))
        diags[run] = {"split": "validation", "threshold": _threshold(run),
                      "auroc": auroc(labels, p), "pr_auc_average_precision":
                      average_precision(labels, p)}
    _upsert(RESULTS_DIR / "evaluations.json", [e.model_dump(mode="json") for e in evals],
            key=lambda r: (r["run_name"], r["split"]))

    # comparisons on validation: best FT vs zero-shot (both), top two FT
    ft_sorted = _rank_ft([e for e in evals if e.run_name in _ft_runs()])
    preds = {r: threshold_labels(p, _threshold(r)) for r, p in probs.items()}
    comps = [_comparison("validation", ft_sorted[0], ZS_RUN, labels, preds[ft_sorted[0]],
                         preds[ZS_RUN]),
             _comparison("validation", ft_sorted[0], ZS_TUNED_RUN, labels, preds[ft_sorted[0]],
                         preds[ZS_TUNED_RUN])]
    if len(ft_sorted) > 1:
        comps.append(_comparison("validation", ft_sorted[0], ft_sorted[1], labels,
                                 preds[ft_sorted[0]], preds[ft_sorted[1]]))
    _upsert(RESULTS_DIR / "comparisons.json", [c.model_dump(mode="json") for c in comps],
            key=lambda r: (r["split"], r["run_a"], r["run_b"], r["metric"]))
    d = _load(RESULTS_DIR / "diagnostics.json", {})
    d["validation"] = diags
    write_json(RESULTS_DIR / "diagnostics.json", d)
    for e in evals:
        print(f"{e.run_name:40s} val F1 {e.f1_spam.value:.4f} "
              f"[{e.f1_spam.ci_low:.4f}, {e.f1_spam.ci_high:.4f}] {e.confusion}")


def _rank_ft(evals) -> list[str]:
    """Sort FT runs by validation spam F1 desc; exact ties -> earlier in CONFIG_ORDER."""
    order = {run_name(k): i for i, k in enumerate(CONFIG_ORDER)}
    return [e.run_name for e in sorted(evals, key=lambda e: (-round(e.f1_spam.value, 12),
                                                             order[e.run_name]))]


def stage_select() -> None:
    evals = [EvaluationRecord(**r) for r in _load(RESULTS_DIR / "evaluations.json", [])]
    if any(e.split == "test" for e in evals):
        raise SystemExit("test results already exist; selection cannot be changed")
    val = [e for e in evals if e.split == "validation" and e.run_name in _ft_runs()]
    ranked = _rank_ft(val)
    by = {e.run_name: e for e in val}
    winner = ranked[0]
    trainer_best = {}
    for r in ranked:
        rc = _load(TRAINER_LOG_DIR / r / "run_config.json", {})
        trainer_best[r] = rc.get("best_validation_f1_spam_trainer")
    sel = {
        "frozen_at": now_utc().isoformat(),
        "dataset_version": dataset_version_info().dataset_version,
        "selection_split": "validation", "selection_metric": "f1_spam",
        "rule": SELECTION_RULE,
        "leaderboard_validation": [
            {"run_name": r, "f1_spam": by[r].f1_spam.value,
             "ci": [by[r].f1_spam.ci_low, by[r].f1_spam.ci_high],
             "trainer_best_checkpoint_f1_spam": trainer_best[r]} for r in ranked],
        "selected_fine_tuned_run": winner,
        "zero_shot_baseline_run": ZS_RUN,
        "zero_shot_baseline_note": "a-priori frozen method, threshold 0.5; this is THE baseline",
        "zero_shot_diagnostic_runs": [ZS_TUNED_RUN],
        "deployment_intent": {"predict": winner, "predict_zero_shot": ZS_RUN},
        "test_plan": ("score test ONCE for " + winner + ", " + ZS_RUN + " and the diagnostic "
                      + ZS_TUNED_RUN + "; paired bootstrap delta spam F1 (selected - each "
                      "zero-shot run). No re-selection after test."),
        "git_sha": git_sha(),
    }
    if SELECTION.exists():
        raise SystemExit("selection.json already exists; refusing to overwrite")
    write_json(SELECTION, sel)
    print(json.dumps({k: sel[k] for k in ("selected_fine_tuned_run", "zero_shot_baseline_run")}))


def stage_test() -> None:
    if not SELECTION.exists():
        raise SystemExit("selection.json missing: run --stage select first")
    evals_all = _load(RESULTS_DIR / "evaluations.json", [])
    if any(r["split"] == "test" for r in evals_all):
        raise SystemExit("test already scored once; refusing to re-run")
    sel = json.loads(SELECTION.read_text())
    winner = sel["selected_fine_tuned_run"]
    configure_torch_threads(1)
    records = load_records()
    texts, labels = split_texts(records, "test")
    cache: dict = {}
    probs = {winner: _score(winner, "test", texts, labels, cache),
             ZS_RUN: _score(ZS_RUN, "test", texts, labels, cache)}
    probs[ZS_TUNED_RUN] = probs[ZS_RUN]

    # latency: single-example, 1 thread, on VALIDATION texts (timing only, no labels used)
    val_texts, _ = split_texts(records, "validation")
    lat = {winner: _latency(cache[winner], val_texts), ZS_RUN: _latency(cache[ZS_RUN], val_texts)}
    lat[ZS_TUNED_RUN] = lat[ZS_RUN]

    evals = [_eval_record(r, "test", labels, p, _threshold(r), lat[r]) for r, p in probs.items()]
    # add latency to the validation rows of the same runs (same models)
    val_rows = []
    for r in evals_all:
        if r["split"] == "validation" and r["run_name"] in lat:
            r = dict(r, latency_ms_p50=lat[r["run_name"]][0], latency_ms_p95=lat[r["run_name"]][1])
            val_rows.append(r)
    _upsert(RESULTS_DIR / "evaluations.json",
            val_rows + [e.model_dump(mode="json") for e in evals],
            key=lambda r: (r["run_name"], r["split"]))
    preds = {r: threshold_labels(p, _threshold(r)) for r, p in probs.items()}
    comps = [_comparison("test", winner, ZS_RUN, labels, preds[winner], preds[ZS_RUN]),
             _comparison("test", winner, ZS_TUNED_RUN, labels, preds[winner], preds[ZS_TUNED_RUN])]
    _upsert(RESULTS_DIR / "comparisons.json", [c.model_dump(mode="json") for c in comps],
            key=lambda r: (r["split"], r["run_a"], r["run_b"], r["metric"]))
    d = _load(RESULTS_DIR / "diagnostics.json", {})
    d["test"] = {r: {"split": "test", "threshold": _threshold(r), "auroc": auroc(labels, p),
                     "pr_auc_average_precision": average_precision(labels, p)}
                 for r, p in probs.items()}
    d["latency_note"] = (f"single-example p50/p95 over {LATENCY_N} validation texts after "
                         f"{LATENCY_WARMUP} warm-ups, {EVAL_DEVICE}. macOS numbers; Render "
                         "0.1 CPU will be much slower.")
    write_json(RESULTS_DIR / "diagnostics.json", d)
    for e in evals:
        print(f"{e.run_name:40s} test F1 {e.f1_spam.value:.4f} "
              f"[{e.f1_spam.ci_low:.4f}, {e.f1_spam.ci_high:.4f}] {e.confusion} lat {lat[e.run_name]}")
    write_experiments()


def write_experiments() -> None:
    sel = _load(SELECTION, {})
    dv = dataset_version_info()
    rows = []
    for r in _ft_runs():
        m = load_manifest(_manifest_path(r))
        rc = _load(TRAINER_LOG_DIR / r / "run_config.json", {})
        rows.append(ExperimentRecord(
            run_name=r, kind="fine_tuned", dataset_version=m.dataset_version,
            base_model=m.base_model, base_model_revision=m.base_model_revision, seed=m.seed,
            hyperparams=m.hyperparams, best_checkpoint_step=m.best_checkpoint_step,
            train_examples=rc.get("train_examples"), train_duration_s=rc.get("train_duration_s"),
            train_device=f"cpu ({rc.get('train_threads')} threads, "
                         f"{rc.get('platform', {}).get('system')} "
                         f"{rc.get('platform', {}).get('machine')})",
            is_selected=(r == sel.get("selected_fine_tuned_run")), is_deployed=False,
            artifact_sha256=weights_sha256(m.files), git_sha=m.git_sha,
            notes=f"changed factor vs baseline: {m.hyperparams.get('changed_factor')}"))
    for r, note in [(ZS_RUN, "PRIMARY zero-shot baseline; method and threshold 0.5 frozen a "
                             "priori (docs/ZERO_SHOT_PROVENANCE.md)"),
                    (ZS_TUNED_RUN, "DIAGNOSTIC only: same model/probabilities, threshold tuned "
                                   "on validation spam F1; not the baseline, not deployed")]:
        m: ModelManifest = load_manifest(_manifest_path(r))
        rows.append(ExperimentRecord(
            run_name=r, kind="zero_shot", dataset_version=dv.dataset_version,
            base_model=m.base_model, base_model_revision=m.base_model_revision,
            hyperparams={"zero_shot_method": m.zero_shot_method,
                         "prompt_template": m.prompt_template, "verbalizers": m.verbalizers,
                         "decision_threshold": m.decision_threshold,
                         "max_length": m.max_length, **m.hyperparams},
            train_examples=0, is_selected=False, is_deployed=False, git_sha=m.git_sha,
            notes=note))
    write_json(RESULTS_DIR / "experiments.json", [x.model_dump(mode="json") for x in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["validation", "select", "test", "experiments"])
    a = ap.parse_args()
    {"validation": stage_validation, "select": stage_select, "test": stage_test,
     "experiments": write_experiments}[a.stage]()


if __name__ == "__main__":
    main()
