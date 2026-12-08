"""DistilBERT final evaluation: score the SELECTED DistilBERT run on the test split, once.

    .venv/bin/python -m training.final_eval_distilbert --confirm-second-test-use

This is a SECOND, pre-registered use of the test split. The split was already scored on
2026-12-07 for the BERT-Mini selection and the zero-shot baseline (commit 5265838). Every
output records that disclosure; nothing here may be described as a first, untouched test.

Preconditions (any failure stops before the test split is loaded):
  * results/experiments/distilbert/selection_distilbert.json is COMMITTED to Git and
    unmodified, so the choice is provably fixed before any DistilBERT test number exists.
  * The selected run's manifest still matches the pre-registered config and its weights
    hash-check (shared.inference.load_scorer).
  * No DistilBERT test output exists yet (one use only; no re-runs, no re-selection).
  * The published zero-shot test scores reproduce the published zero-shot test confusion.
  * --confirm-second-test-use is given (an explicit acknowledgement of the disclosure).

What is scored: only the selected DistilBERT run, on the 774 test examples, threshold 0.5,
1 torch thread, full float64 probabilities. The zero-shot test scores are REUSED from
results/experiments/scores/ (not re-run).

Comparisons (paired bootstrap Δ spam F1 on the same 774 examples), all fixed here in advance:
  1. selected DistilBERT - zero_shot_mobilebert_mnli            PRIMARY (the brief's Δ)
  2. selected DistilBERT - zero_shot_mobilebert_mnli_valtuned   diagnostic baseline
  3. selected DistilBERT - ft_bertmini_lr3e-4_s42               DESCRIPTIVE ONLY: the
     earlier BERT-Mini selection; nothing is chosen from it, and the deployment rule was
     fixed before this comparison existed.

Writes new files only, under results/experiments/distilbert/: scores/<run>__test.json,
evaluations_test.json, comparisons_test.json, diagnostics_test.json, final_test_record.json.
Never writes results/experiments/{evaluations,comparisons,selection,experiments}.json.
No network, no Supabase.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from shared.contracts import EvaluationRecord  # noqa: E402
from training.common import REPO_ROOT, RESULTS_DIR, git_sha, now_utc, write_json  # noqa: E402
from training.configs import DISTILBERT_ORDER, run_name  # noqa: E402
from training.evaluate_distilbert import (OUT_DIR, SCORES, SELECTION_DB, TEST_DISCLOSURE,  # noqa: E402
                                          check_run, manifest_path)

ZS_RUN = "zero_shot_mobilebert_mnli"
ZS_TUNED_RUN = "zero_shot_mobilebert_mnli_valtuned"
BERTMINI_RUN = "ft_bertmini_lr3e-4_s42"
EVALS_TEST = OUT_DIR / "evaluations_test.json"
COMPS_TEST = OUT_DIR / "comparisons_test.json"
DIAGS_TEST = OUT_DIR / "diagnostics_test.json"
RECORD = OUT_DIR / "final_test_record.json"
EVAL_DEVICE = f"cpu ({platform.system()} {platform.machine()}, 1 torch thread)"
LATENCY_N, LATENCY_WARMUP = 100, 5


class FinalEvalError(SystemExit):
    pass


def _load(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _rel(p: Path) -> str:
    return str(p.relative_to(REPO_ROOT))


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)


def selection_is_committed(path: Path = SELECTION_DB) -> str:
    """Return the commit that last touched the selection file; raise unless it is tracked
    and identical to that commit."""
    rel = _rel(path)
    if _git("ls-files", "--error-unmatch", rel).returncode != 0:
        raise FinalEvalError(f"{rel} is not committed; commit it before any test scoring")
    if _git("diff", "--quiet", "HEAD", "--", rel).returncode != 0:
        raise FinalEvalError(f"{rel} differs from the committed version; refusing")
    commit = _git("log", "-1", "--format=%H", "--", rel).stdout.strip()
    if not commit:
        raise FinalEvalError(f"cannot find the commit of {rel}")
    return commit


def outputs_exist() -> List[str]:
    found = [p for p in (EVALS_TEST, COMPS_TEST, DIAGS_TEST, RECORD) if p.exists()]
    found += sorted(SCORES.glob("*__test.json")) if SCORES.exists() else []
    return [_rel(p) for p in found]


def published_rows(split: str) -> Dict[str, dict]:
    return {r["run_name"]: r for r in _load(RESULTS_DIR / "evaluations.json", [])
            if r["split"] == split}


def reuse_published_scores(score_run: str, labels, threshold: float,
                           expected_confusion: dict) -> List[float]:
    """Published per-example test scores of ``score_run``, only if thresholding them at
    ``threshold`` reproduces ``expected_confusion`` exactly (the published test row), so every
    Δ uses exactly the published comparator. The diagnostic run shares the zero-shot scores
    and differs only in its threshold."""
    from training.metrics import confusion, threshold_labels

    cached = _load(RESULTS_DIR / "scores" / f"{score_run}__test.json", None)
    if cached is None or cached["labels"] != list(labels):
        raise FinalEvalError(f"published test scores for {score_run} missing or on different labels")
    if confusion(labels, threshold_labels(cached["p_spam"], threshold)) != expected_confusion:
        raise FinalEvalError(f"published {score_run} test scores do not reproduce the published "
                             "confusion at the recorded threshold")
    return cached["p_spam"]


def preflight(selection: dict) -> str:
    """All checks that must pass before the test split is loaded. Returns the selected run."""
    commit = selection_is_committed()
    existing = outputs_exist()
    if existing:
        raise FinalEvalError("DistilBERT test outputs already exist (one use only): "
                             + ", ".join(existing))
    winner = selection["selected_fine_tuned_run"]
    keys = {run_name(k): k for k in DISTILBERT_ORDER}
    if winner not in keys:
        raise FinalEvalError(f"selected run {winner!r} is not a pre-registered DistilBERT run")
    check_run(keys[winner])
    if selection.get("deployment_intent", {}).get("predict") != winner:
        raise FinalEvalError("selection_distilbert.json deployment_intent does not match its winner")
    pub = published_rows("test")
    for r in (ZS_RUN, ZS_TUNED_RUN, BERTMINI_RUN):
        if r not in pub:
            raise FinalEvalError(f"published BERT-Mini-era test row for {r} is missing")
    return commit


def run(confirm: bool) -> None:
    if not confirm:
        raise FinalEvalError("refusing: pass --confirm-second-test-use to acknowledge that this "
                             "is a second, disclosed use of the previously used test split")
    selection = _load(SELECTION_DB, None)
    if selection is None:
        raise FinalEvalError("selection_distilbert.json missing: run evaluate_distilbert first")
    sel_commit = preflight(selection)
    winner = selection["selected_fine_tuned_run"]

    from shared.inference import configure_torch_threads, load_manifest, load_scorer
    from shared.sms_data import load_records, split_texts
    from training.metrics import (auroc, average_precision, bootstrap_metrics, confusion,
                                  latency_percentiles, paired_bootstrap_delta, threshold_labels)

    configure_torch_threads(1)
    records = load_records()
    texts, labels = split_texts(records, "test")
    pub = published_rows("test")
    thr = {winner: float(load_manifest(manifest_path(winner)).decision_threshold),
           ZS_RUN: float(load_manifest(manifest_path(ZS_RUN)).decision_threshold),
           ZS_TUNED_RUN: float(load_manifest(manifest_path(ZS_TUNED_RUN)).decision_threshold),
           BERTMINI_RUN: float(load_manifest(manifest_path(BERTMINI_RUN)).decision_threshold)}
    score_source = {ZS_RUN: ZS_RUN, ZS_TUNED_RUN: ZS_RUN, BERTMINI_RUN: BERTMINI_RUN}
    comparators = {r: reuse_published_scores(score_source[r], labels, thr[r], pub[r]["confusion"])
                   for r in (ZS_RUN, ZS_TUNED_RUN, BERTMINI_RUN)}

    scorer = load_scorer(manifest_path(winner))  # hash-checks every weight file
    t0 = time.time()
    p = [float(x) for x in scorer.spam_probabilities(texts)]
    scored_s = round(time.time() - t0, 2)
    write_json(SCORES / f"{winner}__test.json",
               {"run_name": winner, "split": "test", "n": len(labels), "scored_s": scored_s,
                "precision": "full float64", "labels": list(labels), "p_spam": p})

    val_texts, _ = split_texts(records, "validation")  # timing only; labels unused
    for t in val_texts[:LATENCY_WARMUP]:
        scorer.spam_probabilities([t])
    ms = []
    for t in val_texts[:LATENCY_N]:
        s0 = time.perf_counter()
        scorer.spam_probabilities([t])
        ms.append((time.perf_counter() - s0) * 1000)
    p50, p95 = latency_percentiles(ms)

    preds = threshold_labels(p, thr[winner])
    bm = bootstrap_metrics(labels, preds)
    ev = EvaluationRecord(run_name=winner, split="test", n_examples=len(labels),
                          n_spam=int(sum(labels)), f1_spam=bm["f1_spam"],
                          precision_spam=bm["precision_spam"], recall_spam=bm["recall_spam"],
                          accuracy=bm["accuracy"], confusion=confusion(labels, preds),
                          latency_ms_p50=round(p50, 2), latency_ms_p95=round(p95, 2),
                          eval_device=EVAL_DEVICE)
    write_json(EVALS_TEST, [ev.model_dump(mode="json")])

    roles = {ZS_RUN: "primary baseline", ZS_TUNED_RUN: "diagnostic baseline",
             BERTMINI_RUN: "descriptive only (earlier BERT-Mini selection; no choice depends on it)"}
    comps = []
    for r, role in roles.items():
        d = paired_bootstrap_delta(labels, preds, threshold_labels(comparators[r], thr[r]))
        comps.append({"split": "test", "run_a": winner, "run_b": r, "metric": "f1_spam",
                      "method": "paired_bootstrap", "role": role, **d})
    write_json(COMPS_TEST, comps)
    write_json(DIAGS_TEST, {winner: {"threshold": thr[winner], "auroc": auroc(labels, p),
                                     "pr_auc_average_precision": average_precision(labels, p)},
                            "latency_note": f"single-example p50/p95 over {LATENCY_N} validation "
                                            f"texts after {LATENCY_WARMUP} warm-ups, {EVAL_DEVICE}; "
                                            "not a Render measurement"})
    write_json(RECORD, {
        "scored_at": now_utc().isoformat(),
        "selected_run": winner,
        "selection_file": _rel(SELECTION_DB),
        "selection_commit": sel_commit,
        "selection_sha256": hashlib.sha256(SELECTION_DB.read_bytes()).hexdigest(),
        "test_split_use": "second, pre-registered use of the previously used test split",
        "test_split_disclosure": TEST_DISCLOSURE,
        "comparators_reused_from": "results/experiments/scores/*__test.json (published 2026-12-07)",
        "bertmini_records_unchanged": True,
        "git_sha": git_sha(),
    })
    print(f"{winner} test F1 {ev.f1_spam.value!r} [{ev.f1_spam.ci_low:.4f}, "
          f"{ev.f1_spam.ci_high:.4f}] {ev.confusion} latency p50/p95 {p50:.1f}/{p95:.1f} ms (Mac)")
    for c in comps:
        print(f"Δ F1 {c['run_a']} - {c['run_b']} ({c['role']}): {c['delta']:+.4f} "
              f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]")
    print("This is a second, disclosed use of the test split (see final_test_record.json).")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--confirm-second-test-use", action="store_true",
                    help="acknowledge that the test split was already used once (required)")
    a = ap.parse_args(argv)
    run(a.confirm_second_test_use)


if __name__ == "__main__":
    main()
