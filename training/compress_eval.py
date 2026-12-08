"""Validation-only fidelity check and choice of the int8-weight serving variant.

    .venv/bin/python -m training.compress_eval

Pre-registered here, BEFORE any compressed output exists (the script refuses to run unless
this file and shared/compression.py are committed and unmodified):

  * Models: the selected DistilBERT run (selection_distilbert.json) and the primary zero-shot
    baseline zero_shot_mobilebert_mnli. Their evaluated files and results are never changed.
  * Method: shared.compression.METHOD (int8 weights, per-row scales, float32 arithmetic).
  * Candidates, in this order (most compressed first): SCOPES = ("linear+embedding", "linear").
  * Fidelity gate, on the 774 VALIDATION examples, compressed vs the original fp32 model
    scored in the same process (threshold from the manifest, 0.5):
      - label disagreements <= MAX_DISAGREEMENTS (3, i.e. >= 99.6% agreement);
      - |spam F1(compressed) - spam F1(original)| <= MAX_ABS_DELTA_F1 (0.01);
      - the paired-bootstrap 95% CI of that delta contains 0.
  * Rule: for each model, serve the FIRST candidate in the order above that passes the gate.
    If none passes, that model is not compressed (and the plan is reported infeasible).
  * The test split is NOT scored here. Scoring a compressed model on test would be a further
    (third) use of the split and needs a separate, explicit decision.

Also checked: the fresh fp32 scores reproduce the published validation confusion of each
original model, so the comparison is against the evaluated model.

Writes (new files only; refuses if any exists):
  results/experiments/compression/candidates_validation.json   every candidate's fidelity
  results/experiments/compression/selection_compression.json   the choice + fingerprints
  results/experiments/compression/evaluations_validation.json  EvaluationRecord per served variant
  results/experiments/compression/comparisons_validation.json  variant - original (paired)
  results/experiments/compression/scores/<run>__validation.json
  artifacts/<run>__int8/manifest.json                          derived manifest (no weights)
No network, no Supabase, no test data.
"""
from __future__ import annotations

import gc
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from shared.compression import METHOD, SCOPES, compressed_bytes, describe, state_fingerprint  # noqa: E402
from shared.contracts import EvaluationRecord  # noqa: E402
from training.common import ARTIFACTS_DIR, REPO_ROOT, RESULTS_DIR, git_sha, now_utc, write_json  # noqa: E402

MAX_DISAGREEMENTS = 3
MAX_ABS_DELTA_F1 = 0.01
DERIVED_SUFFIX = "__int8"
ZS_RUN = "zero_shot_mobilebert_mnli"
OUT_DIR = RESULTS_DIR / "compression"
SCORES = OUT_DIR / "scores"
SELECTION_DB = RESULTS_DIR / "distilbert" / "selection_distilbert.json"
PREREGISTERED_FILES = ("training/compress_eval.py", "shared/compression.py")
EVAL_DEVICE = f"cpu ({platform.system()} {platform.machine()}, 1 torch thread)"
RULE = (f"{METHOD}. Candidates in order {list(SCOPES)}. For each model, serve the first "
        f"candidate whose VALIDATION fidelity vs the original fp32 model passes: label "
        f"disagreements <= {MAX_DISAGREEMENTS}, |delta spam F1| <= {MAX_ABS_DELTA_F1}, and the "
        "paired-bootstrap 95% CI of the delta contains 0. None passing -> not compressed. "
        "Test split not used.")


class CompressEvalError(SystemExit):
    pass


def derived_name(run: str) -> str:
    return run + DERIVED_SUFFIX


def _rel(p: Path) -> str:
    return str(p.relative_to(REPO_ROOT))


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)


def preregistration_commit() -> str:
    """The commit that last touched the pre-registered files; raise unless committed as-is."""
    for rel in PREREGISTERED_FILES:
        if _git("ls-files", "--error-unmatch", rel).returncode != 0:
            raise CompressEvalError(f"{rel} is not committed; commit it before scoring (pre-registration)")
        if _git("diff", "--quiet", "HEAD", "--", rel).returncode != 0:
            raise CompressEvalError(f"{rel} differs from the committed version; refusing")
    commit = _git("log", "-1", "--format=%H", "--", *PREREGISTERED_FILES).stdout.strip()
    if not commit:
        raise CompressEvalError("cannot find the pre-registration commit")
    return commit


def outputs_exist() -> List[str]:
    found = [p for p in OUT_DIR.rglob("*") if p.is_file()] if OUT_DIR.exists() else []
    found += [p for p in ARTIFACTS_DIR.glob(f"*{DERIVED_SUFFIX}/manifest.json")]
    return [_rel(p) for p in found]


def fidelity(labels: List[int], p_orig: List[float], p_comp: List[float], threshold: float) -> Dict:
    """Pure: compare a compressed model's validation scores with the original's."""
    from training.metrics import compute_metrics, paired_bootstrap_delta, threshold_labels

    po, pc = threshold_labels(p_orig, threshold), threshold_labels(p_comp, threshold)
    diffs = [abs(a - b) for a, b in zip(p_orig, p_comp)]
    d = paired_bootstrap_delta(labels, pc, po)
    f1_o, f1_c = compute_metrics(labels, po)["f1_spam"], compute_metrics(labels, pc)["f1_spam"]
    return {
        "n_examples": len(labels),
        "label_disagreements": int(sum(int(a != b) for a, b in zip(po, pc))),
        "max_abs_prob_diff": max(diffs) if diffs else 0.0,
        "mean_abs_prob_diff": sum(diffs) / len(diffs) if diffs else 0.0,
        "f1_spam_original": f1_o, "f1_spam_compressed": f1_c,
        "delta_f1_compressed_minus_original": d["delta"],
        "delta_ci": [d["ci_low"], d["ci_high"]],
    }


def passes(f: Dict) -> bool:
    lo, hi = f["delta_ci"]
    return (f["label_disagreements"] <= MAX_DISAGREEMENTS
            and abs(f["delta_f1_compressed_minus_original"]) <= MAX_ABS_DELTA_F1
            and lo <= 0.0 <= hi)


def choose(results: Dict[str, Dict]) -> Optional[str]:
    """First scope in the pre-registered order whose fidelity passes the gate."""
    return next((s for s in SCOPES if s in results and passes(results[s])), None)


def derived_manifest(parent_path: Path, scope: str, fingerprint: str, commit: str) -> Dict:
    import hashlib

    m = json.loads(parent_path.read_text(encoding="utf-8"))
    parent_run = m["run_name"]
    m["run_name"] = derived_name(parent_run)
    m["hyperparams"] = {**m.get("hyperparams", {}), "runtime_compression": {
        **describe(scope), "parent_run": parent_run,
        "parent_manifest_sha256": hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        "state_fingerprint_sha256": fingerprint,
        "selected_by": _rel(OUT_DIR / "selection_compression.json"),
        "preregistration_commit": commit}}
    m["artifact_uri"] = None
    m["git_sha"] = git_sha()
    m["created_at"] = now_utc().isoformat()
    return m


def _published_val_confusion(run: str) -> Dict[str, int]:
    for path in (RESULTS_DIR / "distilbert" / "evaluations_validation.json",
                 RESULTS_DIR / "evaluations.json"):
        if path.exists():
            for r in json.loads(path.read_text(encoding="utf-8")):
                if r["run_name"] == run and r["split"] == "validation":
                    return r["confusion"]
    raise CompressEvalError(f"no published validation result for {run}")


def main(argv=None) -> None:
    import argparse

    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    existing = outputs_exist()
    if existing:
        raise CompressEvalError(f"compression outputs already exist ({existing[0]} ...); refusing")
    commit = preregistration_commit()
    sel = json.loads(SELECTION_DB.read_text(encoding="utf-8"))
    parents = {"fine_tuned": sel["selected_fine_tuned_run"], "zero_shot": ZS_RUN}

    from shared.inference import configure_torch_threads, load_scorer
    from shared.sms_data import load_records, split_texts
    from training.metrics import bootstrap_metrics, confusion, paired_bootstrap_delta, threshold_labels

    configure_torch_threads(1)
    texts, labels = split_texts(load_records(), "validation")
    candidates: Dict[str, Dict] = {}
    chosen: Dict[str, Dict] = {}
    evals, comps = [], []
    for kind, run in parents.items():
        mpath = ARTIFACTS_DIR / run / "manifest.json"
        scorer = load_scorer(mpath)
        thr = float(scorer.decision_threshold)
        p_orig = [float(x) for x in scorer.spam_probabilities(texts)]
        del scorer
        gc.collect()
        if confusion(labels, threshold_labels(p_orig, thr)) != _published_val_confusion(run):
            raise CompressEvalError(f"{run}: fresh fp32 scores do not reproduce the published "
                                    "validation confusion; refusing to compare")
        per_scope: Dict[str, Dict] = {}
        probs: Dict[str, List[float]] = {}
        for scope in SCOPES:
            t0 = time.time()
            scorer = load_scorer(mpath, compression=scope)
            load_s = time.time() - t0
            fp = state_fingerprint(scorer.model)
            sizes = compressed_bytes(scorer.model)
            p = [float(x) for x in scorer.spam_probabilities(texts)]
            del scorer
            gc.collect()
            f = fidelity(labels, p_orig, p, thr)
            f.update({"scope": scope, "passes_gate": passes(f), "state_fingerprint_sha256": fp,
                      "tensor_bytes_by_dtype": sizes, "load_s": round(load_s, 2)})
            per_scope[scope] = f
            probs[scope] = p
            print(f"{run} [{scope}] disagreements {f['label_disagreements']}, "
                  f"ΔF1 {f['delta_f1_compressed_minus_original']:+.4f} "
                  f"[{f['delta_ci'][0]:+.4f}, {f['delta_ci'][1]:+.4f}], "
                  f"max|Δp| {f['max_abs_prob_diff']:.2e}, gate {'PASS' if f['passes_gate'] else 'FAIL'}")
        candidates[run] = per_scope
        scope = choose(per_scope)
        if scope is None:
            chosen[kind] = {"parent_run": run, "scope": None, "served_run": None}
            print(f"{run}: no candidate passes the gate; it is NOT compressed")
            continue
        name = derived_name(run)
        p = probs[scope]
        preds = threshold_labels(p, thr)
        write_json(SCORES / f"{name}__validation.json",
                   {"run_name": name, "split": "validation", "n": len(labels),
                    "precision": "full float64", "labels": list(labels), "p_spam": p})
        bm = bootstrap_metrics(labels, preds)
        evals.append(EvaluationRecord(
            run_name=name, split="validation", n_examples=len(labels), n_spam=int(sum(labels)),
            f1_spam=bm["f1_spam"], precision_spam=bm["precision_spam"],
            recall_spam=bm["recall_spam"], accuracy=bm["accuracy"],
            confusion=confusion(labels, preds), eval_device=EVAL_DEVICE))
        d = paired_bootstrap_delta(labels, preds, threshold_labels(p_orig, thr))
        comps.append({"split": "validation", "run_a": name, "run_b": run, "metric": "f1_spam",
                      **d, "method": "paired_bootstrap"})
        man = derived_manifest(mpath, scope, per_scope[scope]["state_fingerprint_sha256"], commit)
        write_json(ARTIFACTS_DIR / name / "manifest.json", man)
        chosen[kind] = {"parent_run": run, "scope": scope, "served_run": name,
                        "state_fingerprint_sha256": per_scope[scope]["state_fingerprint_sha256"]}

    write_json(OUT_DIR / "candidates_validation.json", candidates)
    write_json(OUT_DIR / "evaluations_validation.json", [e.model_dump(mode="json") for e in evals])
    write_json(OUT_DIR / "comparisons_validation.json", comps)
    write_json(OUT_DIR / "selection_compression.json", {
        "frozen_at": now_utc().isoformat(), "method": METHOD, "rule": RULE,
        "candidates_order": list(SCOPES), "max_label_disagreements": MAX_DISAGREEMENTS,
        "max_abs_delta_f1": MAX_ABS_DELTA_F1, "preregistration_commit": commit,
        "selection_split": "validation", "chosen": chosen, "eval_device": EVAL_DEVICE,
        "test_split": "not scored for any compressed model",
        "git_sha": git_sha()})
    print(f"wrote {_rel(OUT_DIR)}/ and derived manifests for "
          f"{[c['served_run'] for c in chosen.values() if c['served_run']]}")


if __name__ == "__main__":
    main()
