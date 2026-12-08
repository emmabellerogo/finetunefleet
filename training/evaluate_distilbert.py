"""DistilBERT sweep: validation scoring and selection, kept apart from the BERT-Mini records.

    .venv/bin/python -m training.evaluate_distilbert --stage validation   # score saved weights
    .venv/bin/python -m training.evaluate_distilbert --stage select       # apply the rule

VALIDATION ONLY. This module has no test stage, and it never loads the test split.

What it reads (never writes):
  * artifacts/ft_distilbert_<key>_s42/   weights + manifest.json (hash-checked on load)
  * logs/trainer/ft_distilbert_<key>_s42/run_config.json   (Trainer's best F1, for a check)
  * results/experiments/evaluations.json + scores/zero_shot_mobilebert_mnli__validation.json
    (the published zero-shot validation result, only to compute the validation Δ)
  * results/experiments/selection.json is never opened for writing; it stays the BERT-Mini
    selection as frozen on 2026-12-08T02:51:27Z.

What it writes (new files only, under results/experiments/distilbert/):
  * scores/<run>__validation.json   per-example P(spam) at FULL float precision + gold label
  * evaluations_validation.json     one EvaluationRecord per DistilBERT run (bootstrap CIs)
  * comparisons_validation.json     paired bootstrap Δ: winner vs runner-up, winner vs zero-shot
  * selection_distilbert.json       written once by --stage select; refuses to overwrite

Selection rule: training.configs.DISTILBERT_SELECTION_RULE, committed in 5387988 before
any DistilBERT run. Highest validation spam F1 computed here through shared.inference at
threshold 0.5; runs within 1e-12 of the best are an exact tie, resolved by the earlier
position in DISTILBERT_ORDER. Nothing else (loss, precision, training time, epochs) is used.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from shared.contracts import EvaluationRecord  # noqa: E402
from training.common import ARTIFACTS_DIR, FT_BASES, RESULTS_DIR, TRAINER_LOG_DIR, git_sha, now_utc, write_json  # noqa: E402,E501
from training.configs import (DISTILBERT_BASE_KEY, DISTILBERT_ORDER,  # noqa: E402
                              DISTILBERT_SELECTION_RULE, get_config, run_name)

TIE_TOLERANCE = 1e-12          # "Exact ties (1e-12)" in DISTILBERT_SELECTION_RULE
PREREGISTRATION_COMMIT = "5387988"  # commit that added the configs and the rule (before training)
ZS_RUN = "zero_shot_mobilebert_mnli"
OUT_DIR = RESULTS_DIR / "distilbert"
SCORES = OUT_DIR / "scores"
EVALS = OUT_DIR / "evaluations_validation.json"
COMPS = OUT_DIR / "comparisons_validation.json"
SELECTION_DB = OUT_DIR / "selection_distilbert.json"
BERTMINI_SELECTION = RESULTS_DIR / "selection.json"
EVAL_DEVICE = f"cpu ({platform.system()} {platform.machine()}, 1 torch thread)"

TEST_DISCLOSURE = (
    "The test split was already scored once, on 2026-12-07, after the BERT-Mini selection "
    "(results/experiments/selection.json) was frozen: for ft_bertmini_lr3e-4_s42, the zero-shot "
    "baseline zero_shot_mobilebert_mnli and the diagnostic zero_shot_mobilebert_mnli_valtuned "
    "(commit 5265838). The DistilBERT configurations and this rule were committed afterwards "
    "(5387988) and before any DistilBERT run. Any DistilBERT test score is therefore a second, "
    "pre-registered use of the previously used test split, not a first untouched evaluation."
)


class EvalError(SystemExit):
    pass


# --------------------------------------------------------------------------- helpers
def _load(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def manifest_path(run: str) -> Path:
    return ARTIFACTS_DIR / run / "manifest.json"


def check_run(key: str) -> dict:
    """Manifest must match the pre-registered config exactly; returns the manifest dict."""
    run = run_name(key)
    m = _load(manifest_path(run), None)
    if m is None:
        raise EvalError(f"{run}: artifacts/{run}/manifest.json missing (run not trained?)")
    cfg = get_config(key)
    repo, rev = FT_BASES[DISTILBERT_BASE_KEY]
    hp = m.get("hyperparams", {})
    problems = []
    if (m.get("run_name"), m.get("kind")) != (run, "fine_tuned"):
        problems.append("run_name/kind")
    if (m.get("base_model"), m.get("base_model_revision")) != (repo, rev):
        problems.append("base model or revision")
    for f in ("learning_rate", "per_device_train_batch_size", "num_train_epochs", "max_length",
              "weight_decay", "warmup_ratio", "class_weighting"):
        if hp.get(f) != cfg[f]:
            problems.append(f)
    if m.get("seed") != cfg["seed"]:
        problems.append("seed")
    if hp.get("data_pipeline") != "hf_datasets":
        problems.append("data_pipeline")
    if problems:
        raise EvalError(f"{run}: manifest differs from the pre-registered config: {problems}")
    return m


def rank(f1: Dict[str, float]) -> List[List[str]]:
    """Groups of runs, best first. Runs within TIE_TOLERANCE of a group's best value share the
    group; inside a group the order is DISTILBERT_ORDER (the pre-registered tie rule)."""
    order = {run_name(k): i for i, k in enumerate(DISTILBERT_ORDER)}
    remaining = sorted(f1, key=lambda r: (-f1[r], order[r]))
    groups: List[List[str]] = []
    while remaining:
        top = f1[remaining[0]]
        group = [r for r in remaining if top - f1[r] <= TIE_TOLERANCE]
        groups.append(sorted(group, key=lambda r: order[r]))
        remaining = [r for r in remaining if r not in group]
    return groups


def _no_distilbert_test_rows() -> None:
    for path in (RESULTS_DIR / "evaluations.json", EVALS):
        for r in _load(path, []):
            if r.get("split") == "test" and str(r.get("run_name", "")).startswith("ft_distilbert_"):
                raise EvalError("a DistilBERT test result already exists; validation is frozen")


# --------------------------------------------------------------------------- stages
def stage_validation() -> None:
    from shared.inference import configure_torch_threads, load_scorer
    from shared.sms_data import load_records, split_texts
    from training.metrics import (auroc, average_precision, bootstrap_metrics, confusion,
                                  paired_bootstrap_delta, threshold_labels)

    _no_distilbert_test_rows()
    if SELECTION_DB.exists():
        raise EvalError(f"{SELECTION_DB.relative_to(RESULTS_DIR.parent.parent)} exists; "
                        "the DistilBERT validation results are frozen")
    manifests = {run_name(k): check_run(k) for k in DISTILBERT_ORDER}

    configure_torch_threads(1)
    records = load_records()
    texts, labels = split_texts(records, "validation")
    probs: Dict[str, List[float]] = {}
    for run in manifests:
        t0 = time.time()
        scorer = load_scorer(manifest_path(run))  # verifies every weight file's sha256
        p = [float(x) for x in scorer.spam_probabilities(texts)]
        del scorer
        probs[run] = p
        write_json(SCORES / f"{run}__validation.json",
                   {"run_name": run, "split": "validation", "n": len(labels),
                    "scored_s": round(time.time() - t0, 2), "precision": "full float64",
                    "labels": list(labels), "p_spam": p})
        print(f"scored {run} on validation ({len(labels)} examples, {time.time() - t0:.0f}s)")

    evals = []
    for run, p in probs.items():
        thr = float(manifests[run]["decision_threshold"])
        preds = threshold_labels(p, thr)
        bm = bootstrap_metrics(labels, preds)
        evals.append(EvaluationRecord(
            run_name=run, split="validation", n_examples=len(labels), n_spam=int(sum(labels)),
            f1_spam=bm["f1_spam"], precision_spam=bm["precision_spam"],
            recall_spam=bm["recall_spam"], accuracy=bm["accuracy"],
            confusion=confusion(labels, preds), eval_device=EVAL_DEVICE))
    write_json(EVALS, [e.model_dump(mode="json") for e in evals])

    # Zero-shot baseline on validation: reuse the published scores, and refuse if they no
    # longer reproduce the published validation confusion (so the Δ uses the same baseline).
    zs_cache = _load(RESULTS_DIR / "scores" / f"{ZS_RUN}__validation.json", None)
    zs_pub = next((r for r in _load(RESULTS_DIR / "evaluations.json", [])
                   if r["run_name"] == ZS_RUN and r["split"] == "validation"), None)
    comps = []
    f1 = {e.run_name: e.f1_spam.value for e in evals}
    groups = rank(f1)
    flat = [r for g in groups for r in g]
    winner = flat[0]
    preds = {r: threshold_labels(probs[r], float(manifests[r]["decision_threshold"])) for r in probs}
    if len(flat) > 1:
        d = paired_bootstrap_delta(labels, preds[winner], preds[flat[1]])
        comps.append({"split": "validation", "run_a": winner, "run_b": flat[1], "metric": "f1_spam",
                      **d, "method": "paired_bootstrap"})
    if zs_cache and zs_pub and zs_cache["labels"] == list(labels):
        zs_preds = threshold_labels(zs_cache["p_spam"], 0.5)
        if confusion(labels, zs_preds) != zs_pub["confusion"]:
            raise EvalError("cached zero-shot validation scores do not reproduce the published "
                            "confusion; not computing the validation Δ")
        d = paired_bootstrap_delta(labels, preds[winner], zs_preds)
        comps.append({"split": "validation", "run_a": winner, "run_b": ZS_RUN, "metric": "f1_spam",
                      **d, "method": "paired_bootstrap",
                      "note": "zero-shot scores reused from results/experiments/scores (7 d.p.); "
                              "they reproduce the published validation confusion exactly"})
    write_json(COMPS, comps)
    diags = {r: {"auroc": auroc(labels, p), "pr_auc_average_precision": average_precision(labels, p)}
             for r, p in probs.items()}
    write_json(OUT_DIR / "diagnostics_validation.json", diags)

    for e in evals:
        print(f"{e.run_name:36s} val F1 {e.f1_spam.value!r} "
              f"[{e.f1_spam.ci_low:.4f}, {e.f1_spam.ci_high:.4f}] {e.confusion}")
    _print_ranking(groups, f1)
    for c in comps:
        print(f"Δ F1 {c['run_a']} - {c['run_b']}: {c['delta']:+.4f} "
              f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]")
    print(f"wrote {OUT_DIR.relative_to(RESULTS_DIR.parent.parent)}/ (selection not written; "
          "run --stage select)")


def _print_ranking(groups, f1) -> None:
    for i, g in enumerate(groups, 1):
        tag = f"  EXACT TIE (|Δ| <= {TIE_TOLERANCE}); pre-registered order decides" if len(g) > 1 else ""
        print(f"rank {i}: " + ", ".join(f"{r} ({f1[r]!r})" for r in g) + tag)


def stage_select() -> None:
    _no_distilbert_test_rows()
    if SELECTION_DB.exists():
        raise EvalError("selection_distilbert.json already exists; refusing to overwrite")
    rows = _load(EVALS, None)
    if not rows:
        raise EvalError("no DistilBERT validation results: run --stage validation first")
    evals = {r["run_name"]: EvaluationRecord(**r) for r in rows}
    expected = [run_name(k) for k in DISTILBERT_ORDER]
    if sorted(evals) != sorted(expected) or any(e.split != "validation" for e in evals.values()):
        raise EvalError("validation results do not cover exactly the pre-registered runs")
    for k in DISTILBERT_ORDER:
        check_run(k)
    f1 = {r: e.f1_spam.value for r, e in evals.items()}
    groups = rank(f1)
    winner = groups[0][0]
    tied = groups[0][1:]
    trainer = {r: _load(TRAINER_LOG_DIR / r / "run_config.json", {}).get(
        "best_validation_f1_spam_trainer") for r in expected}
    comps = _load(COMPS, [])
    sel = {
        "frozen_at": now_utc().isoformat(),
        "family": "distilbert",
        "selection_split": "validation",
        "selection_metric": "f1_spam",
        "rule": DISTILBERT_SELECTION_RULE,
        "rule_preregistered_in_commit": PREREGISTRATION_COMMIT,
        "tie_tolerance": TIE_TOLERANCE,
        "tie_order": expected,
        "leaderboard_validation": [
            {"rank": i, "run_name": r, "f1_spam": f1[r],
             "ci": [evals[r].f1_spam.ci_low, evals[r].f1_spam.ci_high],
             "confusion": evals[r].confusion,
             "trainer_best_checkpoint_f1_spam": trainer[r],
             "matches_trainer": (trainer[r] is not None and abs(trainer[r] - f1[r]) <= TIE_TOLERANCE)}
            for i, g in enumerate(groups, 1) for r in g],
        "exact_tie_at_top": ([groups[0][0], *tied] if tied else []),
        "tie_resolution": (f"{winner} is earlier than {', '.join(tied)} in DISTILBERT_ORDER "
                           "(pre-registered); no other criterion used" if tied else None),
        "selected_fine_tuned_run": winner,
        "zero_shot_baseline_run": ZS_RUN,
        "validation_comparisons": comps,
        "deployment_intent": {"predict": winner, "predict_zero_shot": ZS_RUN},
        "supersedes_for_deployment": "results/experiments/selection.json",
        "supersede_reason": "brief variant (A) requires a model fine-tuned from "
                            "distilbert-base-uncased; selection.json (BERT-Mini) is kept unchanged "
                            "as supplementary evidence",
        "bertmini_selection_unchanged": _load(BERTMINI_SELECTION, {}).get("selected_fine_tuned_run"),
        "test_split_disclosure": TEST_DISCLOSURE,
        "test_plan": "not run by this module; a separate, explicitly approved step scores "
                     f"{winner} once on test (second use of the split, disclosed above)",
        "git_sha": git_sha(),
    }
    write_json(SELECTION_DB, sel)
    _print_ranking(groups, f1)
    print(json.dumps({"selected_fine_tuned_run": winner, "exact_tie_at_top": sel["exact_tie_at_top"]}))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=["validation", "select"])
    a = ap.parse_args(argv)
    {"validation": stage_validation, "select": stage_select}[a.stage]()


if __name__ == "__main__":
    main()
