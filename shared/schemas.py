"""HTTP contract between the FastAPI tier and the Streamlit tier (FineTuneFleet).

Owned by the integrator. The API (workstream C) implements these shapes; the UI
(workstream D) consumes them as JSON and must not import torch. Constants and
record shapes live in ``shared.contracts``.

Error policy (all endpoints): failures return a non-2xx status with
``ErrorResponse``. In particular a prediction whose log row could not be written
is NOT returned: the API answers 503 ``logging_unavailable`` instead.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from shared.contracts import (
    MAX_INPUT_CHARS,
    EvalSplit,
    ExperimentKind,
    MetricWithCI,
    RequestSource,
)


# ---------------------------------------------------------------------------
# Prediction: POST /predict (fine-tuned) and POST /predict_zero_shot (baseline)
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    text: str = Field(..., description="Inbound SMS to classify. Never stored or logged.")
    request_id: Optional[UUID] = Field(
        None, description="Client-supplied id; reuse it for the two side-by-side calls."
    )
    source: RequestSource = "api"

    @field_validator("text")
    @classmethod
    def _non_blank_and_bounded(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        if len(v) > MAX_INPUT_CHARS:
            raise ValueError(f"text must be at most {MAX_INPUT_CHARS} characters")
        return v


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    request_id: UUID
    endpoint: Literal["predict", "predict_zero_shot"]
    experiment_id: int = Field(..., description="experiments.id of the serving model")
    run_name: str
    model_id: str = Field(..., description="Base model id (Hugging Face)")
    label: Literal["ham", "spam"]
    label_id: int
    spam_probability: float
    latency_ms: float = Field(..., description="Server-side model inference time")
    input_hash: str = Field(..., description="Keyed hash of the input (hmac-sha256-v1)")
    logged: Literal[True] = Field(True, description="Always true: unlogged predictions are never returned")
    prediction_id: int = Field(..., description="predictions.id of the log row")
    served_at: datetime


class PredictBatchRequest(BaseModel):
    """POST /predict_batch: the Cost & Latency tab's fixed batch."""

    texts: List[str] = Field(..., min_length=1, max_length=50)
    models: Literal["fine_tuned", "zero_shot", "both"] = "both"
    source: RequestSource = "ui_cost_batch"

    @field_validator("texts")
    @classmethod
    def _each_valid(cls, v: List[str]) -> List[str]:
        for t in v:
            if not t.strip() or len(t) > MAX_INPUT_CHARS:
                raise ValueError("each text must be non-blank and at most "
                                 f"{MAX_INPUT_CHARS} characters")
        return v


class BatchModelSummary(BaseModel):
    run_name: str
    n: int
    total_latency_ms: float
    mean_latency_ms: float
    p95_latency_ms: float
    n_spam: int


class PredictBatchResponse(BaseModel):
    request_id: UUID
    fine_tuned: Optional[BatchModelSummary] = None
    zero_shot: Optional[BatchModelSummary] = None
    predictions: List[PredictResponse]


# ---------------------------------------------------------------------------
# Leaderboard: GET /experiments?split=validation|test
# ---------------------------------------------------------------------------
class ExperimentSummary(BaseModel):
    experiment_id: int
    run_name: str
    kind: ExperimentKind
    base_model: str
    seed: Optional[int] = None
    hyperparams: Dict[str, object] = Field(default_factory=dict)
    is_selected: bool
    is_deployed: bool
    split: EvalSplit
    n_examples: int
    f1_spam: MetricWithCI
    precision_spam: MetricWithCI
    recall_spam: MetricWithCI
    accuracy: MetricWithCI
    created_at: datetime


class ComparisonSummary(BaseModel):
    split: EvalSplit
    run_a: str
    run_b: str
    metric: str
    delta: float
    ci_low: float
    ci_high: float
    method: str
    n_examples: int


class ExperimentsResponse(BaseModel):
    split: EvalSplit
    sort_by: str = "f1_spam"
    experiments: List[ExperimentSummary]
    comparisons: List[ComparisonSummary] = Field(default_factory=list)
    note: str = Field(
        "Model selection used validation spam F1 only. Test rows are the final "
        "held-out evaluation. Overlapping intervals do not prove equivalence; "
        "see paired-bootstrap comparisons.",
    )


# ---------------------------------------------------------------------------
# Ops
# ---------------------------------------------------------------------------
class ModelStatus(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    loaded: bool
    run_name: Optional[str] = None
    experiment_id: Optional[int] = None
    model_id: Optional[str] = None
    load_seconds: Optional[float] = None
    error: Optional[str] = None


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    fine_tuned: ModelStatus
    zero_shot: ModelStatus
    supabase: bool


class Version(BaseModel):
    git_sha: str
    torch_version: str
    transformers_version: str
    fine_tuned_run: Optional[str] = None
    zero_shot_run: Optional[str] = None
    supabase_project_ref: Optional[str] = None


class EndpointMetrics(BaseModel):
    endpoint: Literal["predict", "predict_zero_shot"]
    run_name: Optional[str] = None
    n_predictions: int
    latency_ms_p50: Optional[float] = None
    latency_ms_p95: Optional[float] = None
    spam_rate: Optional[float] = None


class MetricsResponse(BaseModel):
    """GET /metrics: aggregated from the predictions table (no text)."""

    window: str = Field(..., description="e.g. 'last 1000 predictions'")
    endpoints: List[EndpointMetrics]
    uptime_s: float
    process_rss_mb: Optional[float] = None


class ErrorResponse(BaseModel):
    error_code: Literal[
        "logging_unavailable",   # 503: prediction computed but log write failed -> not returned
        "model_unavailable",     # 503: model not loaded / failed to load
        "database_unavailable",  # 503: read endpoint could not reach Supabase
        "invalid_input",         # 422
        "not_found",             # 404
    ]
    detail: str
    retryable: bool
