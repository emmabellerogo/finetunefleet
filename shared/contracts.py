"""FineTuneFleet shared contracts (owned by the integrator).

Single source of truth for constants, enums, hashing rules, and the record
shapes that move between the four workstreams:

    A (data)  --> dataset records + split assignment  --> B (training/eval)
    B         --> manifests + result records          --> C (API) / publisher
    C (API)   --> HTTP responses (shared/schemas.py)   --> D (Streamlit UI)

Workstreams import from here; they never edit this file. Ask the integrator
for a change instead. This module must stay import-light (stdlib + pydantic
only) so every tier can import it without torch.

Customer scenario: a small communications team runs a public inbound-SMS form
and needs incoming messages triaged as ``spam`` or ``ham`` before a person reads
them. Primary metric: F1 on the ``spam`` class.
"""
from __future__ import annotations

import hashlib
import hmac
from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Task constants
# ---------------------------------------------------------------------------
TASK = "sms_spam_binary"
LABELS: List[str] = ["ham", "spam"]          # index == label id
LABEL_TO_ID: Dict[str, int] = {n: i for i, n in enumerate(LABELS)}
POSITIVE_LABEL = "spam"
POSITIVE_ID = LABEL_TO_ID[POSITIVE_LABEL]

PRIMARY_METRIC = "f1_spam"
REPORTED_METRICS = ["f1_spam", "precision_spam", "recall_spam", "accuracy"]

# Model selection (checkpoint AND configuration) uses VALIDATION spam F1 only.
SELECTION_SPLIT = "validation"
SELECTION_METRIC = "f1_spam"

# Final held-out evaluation. Run only after selection is frozen.
FINAL_SPLIT = "test"

Split = Literal["train", "validation", "test", "adversarial_local", "excluded"]
EvalSplit = Literal["validation", "test", "adversarial_local"]
ExperimentKind = Literal["fine_tuned", "zero_shot"]
Endpoint = Literal["predict", "predict_zero_shot"]
RequestSource = Literal["api", "ui_try_it", "ui_cost_batch", "test"]

# Bootstrap defaults (95% percentile intervals).
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261207
CI_LEVEL = 0.95

# Input limits for live prediction.
MAX_INPUT_CHARS = 1000

# Dataset identity.
DATASET_NAME = "uci_sms_spam_collection"
DATASET_SOURCE_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATASET_LICENSE = "CC BY 4.0"


# ---------------------------------------------------------------------------
# Hashing rules (three DIFFERENT hashes; never mix them up)
# ---------------------------------------------------------------------------
def source_sha256(raw_text: str) -> str:
    """Hash of a corpus message EXACTLY as it appears in the source file.

    Identifies one source row. Stored in documents.source_sha256.
    """
    return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()


def group_sha256(normalized_text: str) -> str:
    """Hash of the NORMALIZED text, used as the duplicate-group key.

    The normalization function is owned by workstream A
    (``shared.sms_data.normalize_for_grouping``); this function only hashes its
    output. Stored in documents.group_sha256. All rows sharing a group hash are
    assigned to the same split.
    """
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


HASH_SCHEME = "hmac-sha256-v1"


def input_hash(text: str, key: bytes) -> str:
    """Keyed hash of a USER-SUBMITTED prediction input.

    Keyed (HMAC) rather than plain SHA-256 because short SMS texts are
    guessable: a plain hash of "Call me" can be reversed by dictionary attack.
    The key comes from the API env var PREDICTION_HASH_KEY and never leaves the
    API tier. Stored in predictions.input_hash with predictions.hash_scheme.
    The raw text itself is never stored or logged.
    """
    if not key:
        raise ValueError("PREDICTION_HASH_KEY is required to hash inputs")
    return hmac.new(key, text.encode("utf-8"), hashlib.sha256).hexdigest()


# ---------------------------------------------------------------------------
# Dataset records (workstream A produces; B consumes)
# ---------------------------------------------------------------------------
class DocumentRecord(BaseModel):
    """One corpus row. Mirrors the ``documents`` table (anon: NO access)."""

    dataset_version: str
    source_line: int = Field(..., ge=1, description="1-based line in SMSSpamCollection")
    text: str
    source_sha256: str
    group_sha256: str
    label: int = Field(..., ge=0, le=1)
    label_name: Literal["ham", "spam"]
    split: Split
    is_group_representative: bool = Field(
        ..., description="Exactly one row per (non-excluded) duplicate group is True; "
        "training and evaluation use representatives only."
    )
    exclusion_reason: Optional[str] = None
    char_len: int


class DatasetVersion(BaseModel):
    """Mirrors ``dataset_versions`` (anon: SELECT; no text)."""

    dataset_version: str
    dataset_name: str = DATASET_NAME
    source_url: str = DATASET_SOURCE_URL
    source_archive_sha256: str
    source_file_sha256: str
    split_seed: int
    split_ratios: Dict[str, float]
    normalization: str = Field(..., description="Human-readable normalization rule id")
    fingerprint: str = Field(
        ..., description="sha256 over sorted (source_line, group_sha256, label, split, "
        "is_group_representative) tuples; changes iff the split changes"
    )
    counts: Dict[str, Dict[str, int]] = Field(
        ..., description="split -> {'ham': n, 'spam': n, 'rows': n, 'groups': n}. "
        "ham/spam count GROUP REPRESENTATIVES (the examples models see); rows = all "
        "source rows in the split; groups = distinct duplicate groups. For 'excluded' "
        "(no representatives) ham/spam count excluded rows by label."
    )


# ---------------------------------------------------------------------------
# Model manifests (workstream B produces; C loads)
# ---------------------------------------------------------------------------
class ManifestFile(BaseModel):
    path: str
    sha256: str
    bytes: int


class ModelManifest(BaseModel):
    """``artifacts/<run_name>/manifest.json``. Committed; weights are not."""

    schema_version: Literal[1] = 1
    run_name: str
    kind: ExperimentKind
    task: str = TASK
    labels: List[str] = LABELS
    positive_label: str = POSITIVE_LABEL
    base_model: str
    base_model_revision: str = Field(..., description="Hugging Face commit hash")
    max_length: int
    decision_threshold: float = 0.5
    # zero-shot only
    prompt_template: Optional[str] = None
    verbalizers: Optional[Dict[str, str]] = None
    zero_shot_method: Optional[str] = None
    provenance_note: Optional[str] = Field(
        None, description="Evidence that the zero-shot model was not trained on this corpus"
    )
    # fine-tuned only
    dataset_version: Optional[str] = None
    dataset_fingerprint: Optional[str] = None
    hyperparams: Dict[str, object] = Field(default_factory=dict)
    seed: Optional[int] = None
    best_checkpoint_step: Optional[int] = None
    # provenance
    files: List[ManifestFile] = Field(default_factory=list)
    artifact_uri: Optional[str] = Field(None, description="Where weights are hosted for deploy")
    git_sha: Optional[str] = None
    torch_version: str
    transformers_version: str
    created_at: datetime


# ---------------------------------------------------------------------------
# Result records (workstream B produces as JSON under results/; the integrator
# publishes them to Supabase later). Keyed by run_name, not DB ids.
# ---------------------------------------------------------------------------
class ExperimentRecord(BaseModel):
    """Mirrors ``experiments`` (anon: SELECT). Safe summary fields only."""

    run_name: str
    kind: ExperimentKind
    dataset_version: str
    base_model: str
    base_model_revision: str
    seed: Optional[int] = None
    hyperparams: Dict[str, object] = Field(default_factory=dict)
    selection_metric: str = f"{SELECTION_SPLIT}_{SELECTION_METRIC}"
    best_checkpoint_step: Optional[int] = None
    train_examples: Optional[int] = None
    train_duration_s: Optional[float] = None
    train_device: Optional[str] = None
    status: Literal["completed", "failed"] = "completed"
    is_selected: bool = Field(False, description="Winner on VALIDATION spam F1 (fine-tuned only)")
    is_deployed: bool = Field(
        False,
        description="Always False when results are published. Set True only in a separate, "
                    "manual step after verifying that the live API serves this artifact "
                    "(GET /version and /healthz report this run_name and experiment_id, and "
                    "the served manifest's file sha256s match).",
    )
    artifact_sha256: Optional[str] = None
    git_sha: Optional[str] = None
    notes: Optional[str] = None


class MetricWithCI(BaseModel):
    value: float
    ci_low: float
    ci_high: float


class EvaluationRecord(BaseModel):
    """Mirrors ``evaluation_results`` (anon: SELECT). One row per (run, split).

    Validation rows form the leaderboard; test rows are the final held-out
    report and exist only for the selected fine-tuned run and the zero-shot
    baseline.
    """

    run_name: str
    split: EvalSplit
    n_examples: int
    n_spam: int
    f1_spam: MetricWithCI
    precision_spam: MetricWithCI
    recall_spam: MetricWithCI
    accuracy: MetricWithCI
    confusion: Dict[str, int] = Field(..., description="{'tp','fp','fn','tn'}; positive = spam")
    bootstrap_samples: int = BOOTSTRAP_SAMPLES
    bootstrap_seed: int = BOOTSTRAP_SEED
    latency_ms_p50: Optional[float] = None
    latency_ms_p95: Optional[float] = None
    eval_device: Optional[str] = None


class ComparisonRecord(BaseModel):
    """Mirrors ``model_comparisons`` (anon: SELECT).

    delta = metric(run_a) - metric(run_b), CI from a PAIRED bootstrap (the same
    resampled example indices scored for both models in every draw). A CI that
    contains 0 means "no detectable difference at this sample size", not
    "equivalent".
    """

    split: EvalSplit
    run_a: str
    run_b: str
    metric: str = PRIMARY_METRIC
    delta: float
    ci_low: float
    ci_high: float
    method: Literal["paired_bootstrap"] = "paired_bootstrap"
    bootstrap_samples: int = BOOTSTRAP_SAMPLES
    bootstrap_seed: int = BOOTSTRAP_SEED
    n_examples: int


# ---------------------------------------------------------------------------
# Inference interface (workstream B implements in shared/inference.py; the API
# wraps it). Both endpoints classify NEW input live through these.
# ---------------------------------------------------------------------------
# class SpamScorer(Protocol):
#     run_name: str
#     model_id: str
#     kind: ExperimentKind
#     def spam_probabilities(self, texts: list[str]) -> list[float]: ...
#
# shared.inference.load_scorer(manifest_path: str | Path) -> SpamScorer
# Label = "spam" iff probability >= manifest.decision_threshold.
