"""Pre-registered fine-tuning configurations (fixed before any training run).

Base model: google/bert_uncased_L-4_H-256_A-4 ("BERT-Mini", 11M params). It is the
only swept base because it is the only candidate whose pair with the zero-shot model
stayed under 512 MB peak RSS in the (provisional, macOS) feasibility probe;
bert-small + mobilebert-mnli peaked at ~529 MB, so it would not be deployable.

Design: one BASELINE and three variants, each changing exactly ONE factor:

* ``lr3e-4``      learning rate 1e-4 -> 3e-4. Turc et al. (2019) found compact BERTs
                  often need larger LRs (their grid went up to 3e-4).
* ``ep8``         epochs 4 -> 8. More passes for a small model; per-epoch validation
                  checkpoint selection guards against over-fitting.
* ``clsweight``   unweighted CE -> class-weighted CE (inverse class frequency on the
                  train split, ~12% spam). Trades precision for recall on the minority
                  class, which directly targets spam F1.

Checkpoint selection (within a run): evaluate on VALIDATION after every epoch,
``metric_for_best_model = f1_spam`` (validation spam F1), ``load_best_model_at_end``.
Trainer keeps the EARLIEST epoch on an exact tie (it updates only on strict improvement).

Configuration selection (across runs): highest VALIDATION spam F1 as computed by
``training/evaluate.py`` through ``shared.inference`` (the code path the API serves).
Tie rule (a priori): if two runs have exactly equal validation spam F1 (to 1e-12), pick
the one listed EARLIER in ``CONFIG_ORDER`` (baseline first, then the cheapest change).
"""
from __future__ import annotations

from copy import deepcopy

BASE_KEY = "bert-mini"
SEED = 42

BASELINE = {
    "base_key": BASE_KEY,
    "learning_rate": 1e-4,
    "num_train_epochs": 4,
    "per_device_train_batch_size": 32,
    "per_device_eval_batch_size": 64,
    "max_length": 128,
    "weight_decay": 0.01,
    "warmup_ratio": 0.06,
    "lr_scheduler_type": "linear",
    "class_weighting": "none",
    "seed": SEED,
}

VARIANTS = {
    "baseline": {},
    "lr3e-4": {"learning_rate": 3e-4},
    "ep8": {"num_train_epochs": 8},
    "clsweight": {"class_weighting": "inverse_frequency"},
}
CONFIG_ORDER = list(VARIANTS)


# ---------------------------------------------------------------------------
# DistilBERT sweep (brief variant A). PRE-REGISTERED 2026-12-07, before any DistilBERT run,
# after the BERT-Mini sweep above had been selected AND scored on the test split.
# Kept in its own registry so training/evaluate.py's BERT-Mini stages (CONFIG_ORDER,
# selection.json) never include these runs. See docs/DISTILBERT_PLAN.md.
#
# The brief asks for configurations over learning rate, batch size and epochs. With the
# minimum of three runs, all three factors vary across the set, but not one-at-a-time:
#   lr5e-5_bs32_ep3  anchor (common DistilBERT fine-tuning defaults)
#   lr2e-5_bs32_ep3  learning rate only           -> attributable to learning rate
#   lr5e-5_bs16_ep4  batch size AND epochs        -> CONFOUNDED: the two effects cannot
#                                                    be separated from this run alone
# Values are standard DistilBERT fine-tuning settings, not tuned to any result.
# ---------------------------------------------------------------------------
DISTILBERT_BASE_KEY = "distilbert"

DISTILBERT_BASELINE = {
    "base_key": DISTILBERT_BASE_KEY,
    "learning_rate": 5e-5,
    "num_train_epochs": 3,
    "per_device_train_batch_size": 32,
    "per_device_eval_batch_size": 64,
    "max_length": 128,
    "weight_decay": 0.01,
    "warmup_ratio": 0.06,
    "lr_scheduler_type": "linear",
    "class_weighting": "none",
    "seed": SEED,
}

DISTILBERT_VARIANTS = {
    "lr5e-5_bs32_ep3": {},
    "lr2e-5_bs32_ep3": {"learning_rate": 2e-5},
    "lr5e-5_bs16_ep4": {"per_device_train_batch_size": 16, "num_train_epochs": 4},
}
DISTILBERT_ORDER = list(DISTILBERT_VARIANTS)

DISTILBERT_SELECTION_RULE = (
    "DistilBERT configuration with the highest VALIDATION spam F1 (training/evaluate.py, via "
    "shared.inference, threshold 0.5). Exact ties (1e-12) -> earlier in DISTILBERT_ORDER "
    f"{DISTILBERT_ORDER}. Checkpoint within a run: best per-epoch VALIDATION spam F1, earliest "
    "epoch on ties. Test is never used for any choice. Deployment rule fixed in advance: the "
    "DistilBERT validation winner is served (brief requires distilbert-base-uncased); the "
    "BERT-Mini runs are supplementary and are not compared against it for selection. The test "
    "split was already scored once (2026-12-07) for the BERT-Mini selection and the zero-shot "
    "baseline; a DistilBERT test score is a second, disclosed use of that split."
)

ALL_CONFIG_KEYS = CONFIG_ORDER + DISTILBERT_ORDER


def run_name(key: str) -> str:
    if key in DISTILBERT_VARIANTS:
        return f"ft_distilbert_{key}_s{SEED}"
    return f"ft_bertmini_{key}_s{SEED}"


def get_config(key: str) -> dict:
    if key in DISTILBERT_VARIANTS:
        cfg = deepcopy(DISTILBERT_BASELINE)
        cfg.update(DISTILBERT_VARIANTS[key])
        cfg["config_key"] = key
        cfg["changed_factor"] = ",".join(DISTILBERT_VARIANTS[key]) or None
        return cfg
    cfg = deepcopy(BASELINE)
    cfg.update(VARIANTS[key])
    cfg["config_key"] = key
    cfg["changed_factor"] = next(iter(VARIANTS[key]), None)
    return cfg


SELECTION_RULE = (
    "Configuration with the highest VALIDATION spam F1 (training/evaluate.py, via "
    "shared.inference, threshold 0.5). Exact ties (1e-12) -> earlier in CONFIG_ORDER "
    f"{CONFIG_ORDER}. Checkpoint within a run: best per-epoch VALIDATION spam F1, "
    "earliest epoch on ties. Test is never used for any choice."
)
