"""Small helpers shared by the training / evaluation scripts (workstream B)."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
RESULTS_DIR = REPO_ROOT / "results" / "experiments"
TRAINER_LOG_DIR = REPO_ROOT / "logs" / "trainer"

# Pinned Hugging Face commits (verified via the Hub API on 2026-12-07).
ZERO_SHOT_MODEL = "typeform/mobilebert-uncased-mnli"
ZERO_SHOT_REVISION = "7bde1575aeaec3819a2ed901a35f114faf4a5318"
FT_BASES = {
    "bert-mini": ("google/bert_uncased_L-4_H-256_A-4", "387825ce42dbb39b87911cdf8e383ee3b25184f8"),
    "bert-small": ("google/bert_uncased_L-4_H-512_A-8", "606e4d55252882ac25ba1f1d1a182075830f5a90"),
    # Brief variant (A): "fine-tuned from distilbert-base-uncased" (canonical Hub id
    # distilbert/distilbert-base-uncased). Revision = refs/main of the complete copy in the
    # local HF cache (downloaded 2026-11-08); not re-checked against the Hub on 2026-12-07.
    # The manifest records the revision and every saved file's sha256 either way.
    "distilbert": ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"),
}


def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False, default=str)
        fh.write("\n")


def versions() -> dict:
    import torch
    import transformers

    return {"torch_version": torch.__version__, "transformers_version": transformers.__version__}
