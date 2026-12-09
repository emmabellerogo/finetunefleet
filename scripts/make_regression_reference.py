"""Record the SERVED /predict model's outputs on the frozen regression inputs.

    .venv/bin/python -m scripts.make_regression_reference            # refuses to overwrite
    .venv/bin/python -m scripts.make_regression_reference --replace  # deliberate re-record

Writes tests/fixtures/regression_reference.json, which tests/test_regression_frozen_input.py
compares /predict against. The values come only from a real run of the real model; never
edit them by hand.

* Model: the manifest /predict serves (scripts.deploy_artifacts.served_manifest_paths):
  today artifacts/ft_distilbert_lr5e-5_bs32_ep3_s42__int8/manifest.json, the int8-weight
  variant of the evaluated DistilBERT winner. Loaded with shared.inference.load_scorer: the
  parent's weight files are hash-checked and the compressed state must match the validated
  fingerprint. Evaluation results are only read, never changed.
* Inputs: tests/fixtures/regression_inputs.json (synthetic, no corpus or user text).
* The reference records the manifest's sha256 and the inputs file's sha256, so the test
  can tell "the model changed" apart from "the output drifted".

Re-recording is only legitimate when the served model changes on purpose (for example a
new selected run); say so in the commit message. Offline: no network, no database.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
INPUTS = FIXTURES / "regression_inputs.json"
REFERENCE = FIXTURES / "regression_reference.json"
TOLERANCE = 1e-4  # absolute, on spam probability; labels must match exactly


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def served_manifest_path() -> Path:
    from scripts.deploy_artifacts import served_manifest_paths

    return served_manifest_paths()["fine_tuned"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replace", action="store_true", help="overwrite an existing reference")
    a = ap.parse_args(argv)
    if REFERENCE.exists() and not a.replace:
        print(f"ERROR: {REFERENCE.relative_to(REPO_ROOT)} exists; pass --replace only if the "
              "served model changed on purpose", file=sys.stderr)
        return 1

    import torch
    import transformers

    from shared.inference import load_scorer

    torch.set_num_threads(1)  # same as the API on Render
    manifest_path = served_manifest_path()
    scorer = load_scorer(manifest_path)  # verifies every weight file's sha256
    threshold = float(scorer.decision_threshold)
    inputs_bytes = INPUTS.read_bytes()
    items = json.loads(inputs_bytes)["inputs"]
    probs = scorer.spam_probabilities([i["text"] for i in items])
    ref = {
        "note": "Recorded by scripts/make_regression_reference.py from a real run. Do not edit.",
        "run_name": scorer.run_name,
        "manifest_path": str(manifest_path.relative_to(REPO_ROOT)),
        "manifest_sha256": sha256_bytes(manifest_path.read_bytes()),
        "inputs_sha256": sha256_bytes(inputs_bytes),
        "decision_threshold": threshold,
        "tolerance_abs": TOLERANCE,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "torch_threads": 1,
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "outputs": [
            {"id": i["id"], "spam_probability": float(p),
             "label": "spam" if float(p) >= threshold else "ham"}
            for i, p in zip(items, probs)
        ],
    }
    REFERENCE.write_text(json.dumps(ref, indent=2) + "\n", encoding="utf-8")
    n_spam = sum(o["label"] == "spam" for o in ref["outputs"])
    print(f"wrote {REFERENCE.relative_to(REPO_ROOT)}: {len(items)} inputs, {n_spam} labelled spam, "
          f"run {scorer.run_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
