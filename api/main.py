"""FineTuneFleet API: live SMS spam triage (fine-tuned vs zero-shot baseline).

Deployed on Render (``uvicorn api.main:app``). HTTP shapes: ``shared/schemas.py``.

Endpoints
    POST /predict            fine-tuned model, live inference, logged
    POST /predict_zero_shot  zero-shot baseline, live inference, logged
    POST /predict_batch      fixed batch for the Cost & Latency tab
    GET  /experiments        leaderboard for ?split=validation|test + paired comparisons
    GET  /metrics            aggregates over recent ``predictions`` rows
    GET  /healthz            always 200; ``status`` is ``ok`` or ``degraded``
    GET  /version            git sha, library versions, serving runs, project ref

Logging contract
    A prediction is returned only after its ``predictions`` row is written.
    If the write fails or times out the client gets 503 ``logging_unavailable``
    and no prediction. ``/predict_batch`` writes all rows in ONE insert
    (a single SQL statement, so atomic): either every prediction in the batch
    is logged and returned, or none is returned (503).

Privacy
    Submitted text is used only in memory for inference and HMAC hashing. It is
    never written to the DB, logs, exception messages or error bodies (the
    422 handler below drops pydantic's ``input`` echo). Log lines carry only
    endpoint, request id, hash prefix, length, latency and ids.

Dependency injection
    ``create_app(registry=None, store=None, settings=None)``. Tests pass a
    pre-loaded :class:`api.models.ModelRegistry` with fake scorers and an
    :class:`api.db.InMemoryStore`. In production all three come from env.

Fake mode (TEST/DEMO ONLY)
    ``FTF_FAKE_MODELS=1`` swaps in keyword-heuristic scorers and an in-memory
    store, stamps run names ``FAKE-...`` and never touches Supabase. It is off
    by default and the app refuses to start with it on Render (``RENDER`` set).
"""
from __future__ import annotations

import logging
import os
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from importlib import metadata
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.db import InMemoryStore, Store, build_store
from api.models import FakeScorer, ModelRegistry, ModelSlot, ModelUnavailable
from api.settings import Settings
from shared.contracts import HASH_SCHEME, MetricWithCI, input_hash
from shared.schemas import (
    BatchModelSummary,
    ComparisonSummary,
    EndpointMetrics,
    ErrorResponse,
    ExperimentsResponse,
    ExperimentSummary,
    Health,
    MetricsResponse,
    ModelStatus,
    PredictBatchRequest,
    PredictBatchResponse,
    PredictRequest,
    PredictResponse,
    Version,
)

log = logging.getLogger("ftf.api")

ENDPOINTS = ("predict", "predict_zero_shot")
_ERR = {503: {"model": ErrorResponse}, 422: {"model": ErrorResponse}}


class ApiError(Exception):
    def __init__(self, status: int, code: str, detail: str, retryable: bool):
        super().__init__(code)  # never carries user text
        self.status, self.code, self.detail, self.retryable = status, code, detail, retryable


def _error_json(status: int, code: str, detail: str, retryable: bool) -> JSONResponse:
    body = ErrorResponse(error_code=code, detail=detail, retryable=retryable)
    return JSONResponse(status_code=status, content=body.model_dump())


def _percentile(values: List[float], q: float) -> Optional[float]:
    """Linear-interpolated percentile (same as numpy's default)."""
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def _pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def _git_sha() -> str:
    env_sha = os.environ.get("RENDER_GIT_COMMIT")
    if env_sha:
        return env_sha[:7]
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, timeout=2
            ).decode().strip()
            or "unknown"
        )
    except Exception:
        return "unknown"


def _rss_mb() -> Optional[float]:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 1e6, 1)
    except Exception:
        pass
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1e3, 1)
    except Exception:
        pass
    return None


def _fake_components() -> tuple[ModelRegistry, InMemoryStore]:
    """TEST/DEMO ONLY: heuristic scorers + an in-memory store with FAKE rows."""
    registry = ModelRegistry.from_scorers(FakeScorer("fine_tuned"), FakeScorer("zero_shot"))
    store = InMemoryStore()
    ft = store.add_experiment("FAKE-fine_tuned", "fine_tuned", is_selected=True, is_deployed=True,
                              base_model="FAKE-keyword-heuristic")
    zs = store.add_experiment("FAKE-zero_shot", "zero_shot", is_deployed=True,
                              base_model="FAKE-keyword-heuristic")
    for split, (f_ft, f_zs) in {"validation": (0.9, 0.5), "test": (0.88, 0.48)}.items():
        store.add_evaluation(ft, split, f_ft)
        store.add_evaluation(zs, split, f_zs)
        store.add_comparison(split, ft, zs, f_ft - f_zs, f_ft - f_zs - 0.1, f_ft - f_zs + 0.1)
    return registry, store


def create_app(
    registry: Optional[ModelRegistry] = None,
    store: Optional[Store] = None,
    settings: Optional[Settings] = None,
) -> FastAPI:
    settings = settings or Settings.from_env()

    if settings.fake_mode:
        if os.environ.get("RENDER"):
            raise RuntimeError("FTF_FAKE_MODELS is test-only and refused on Render")
        fake_registry, fake_store = _fake_components()
        registry = registry or fake_registry
        store = store or fake_store  # never the real Supabase in fake mode

    injected_registry = registry is not None
    registry = registry or ModelRegistry.from_manifests(
        settings.fine_tuned_manifest, settings.zero_shot_manifest
    )
    store = store if store is not None else build_store(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
        if settings.fake_mode:
            log.warning("FTF_FAKE_MODELS=1: serving FAKE heuristic models and an in-memory store (test only)")
        if injected_registry:
            registry.resolve_experiments(store)
        else:
            registry.start_background_load(on_done=lambda: registry.resolve_experiments(store))
        yield

    app = FastAPI(
        title="FineTuneFleet API",
        description="Inbound-SMS spam triage: fine-tuned model vs zero-shot baseline.",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.registry = registry
    app.state.store = store
    app.state.settings = settings
    app.state.started_at = time.monotonic()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------ errors
    @app.exception_handler(ApiError)
    async def _api_error(_request: Request, exc: ApiError):
        return _error_json(exc.status, exc.code, exc.detail, exc.retryable)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, exc: RequestValidationError):
        # Rebuild from loc/msg only: pydantic's 'input' and 'ctx' would echo
        # the submitted text back to the caller.
        parts = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", ()))
            msg = str(err.get("msg", "invalid"))
            raw = err.get("input")
            if isinstance(raw, str) and raw and raw in msg:
                msg = str(err.get("type", "invalid"))
            parts.append(f"{loc}: {msg}")
        return _error_json(422, "invalid_input", "; ".join(parts) or "invalid input", False)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_request: Request, exc: StarletteHTTPException):
        if exc.status_code == 404:
            return _error_json(404, "not_found", "not found", False)
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail},
                            headers=getattr(exc, "headers", None))

    # ------------------------------------------------------------ helpers
    def _require_slot(endpoint: str) -> ModelSlot:
        try:
            return registry.require(endpoint, store)
        except ModelUnavailable as exc:
            raise ApiError(503, "model_unavailable", f"{endpoint}: {exc}", True) from None

    def _require_hash_key() -> bytes:
        if not settings.prediction_hash_key:
            raise ApiError(503, "logging_unavailable",
                           "PREDICTION_HASH_KEY is not configured; predictions cannot be logged",
                           False)
        return settings.prediction_hash_key

    def _infer(slot: ModelSlot, text: str, request_id: uuid.UUID, source: str, key: bytes):
        try:
            prob, latency_ms = registry.score_one(slot, text)
        except Exception as exc:
            log.error("inference failed endpoint=%s request_id=%s error_type=%s",
                      slot.endpoint, request_id, type(exc).__name__)
            raise ApiError(503, "model_unavailable", f"{slot.endpoint}: inference failed", True) from None
        label_name, label_id = slot.label_for(prob)
        row = {
            "experiment_id": slot.experiment_id,
            "endpoint": slot.endpoint,
            "request_id": request_id,
            "input_hash": input_hash(text, key),
            "hash_scheme": HASH_SCHEME,
            "input_char_len": len(text),
            "label": label_id,
            "label_name": label_name,
            "spam_probability": prob,
            "latency_ms": latency_ms,
            "source": source,
        }
        return row

    def _log_rows(rows: List[Dict]) -> List[int]:
        try:
            return store.insert_predictions(rows)
        except Exception as exc:
            log.error("prediction log write failed n=%d error_type=%s", len(rows), type(exc).__name__)
            raise ApiError(503, "logging_unavailable",
                           "prediction could not be logged, so it is not returned", True) from None

    def _response(slot: ModelSlot, row: Dict, prediction_id: int, served_at: datetime) -> PredictResponse:
        log.info("prediction endpoint=%s request_id=%s prediction_id=%s experiment_id=%s "
                 "hash=%s len=%d label=%s latency_ms=%.1f",
                 row["endpoint"], row["request_id"], prediction_id, row["experiment_id"],
                 row["input_hash"][:12], row["input_char_len"], row["label_name"], row["latency_ms"])
        return PredictResponse(
            request_id=row["request_id"],
            endpoint=row["endpoint"],
            experiment_id=row["experiment_id"],
            run_name=slot.run_name,
            model_id=slot.model_id,
            label=row["label_name"],
            label_id=row["label"],
            spam_probability=row["spam_probability"],
            latency_ms=row["latency_ms"],
            input_hash=row["input_hash"],
            logged=True,
            prediction_id=prediction_id,
            served_at=served_at,
        )

    def _predict(endpoint: str, req: PredictRequest) -> PredictResponse:
        slot = _require_slot(endpoint)
        key = _require_hash_key()
        request_id = req.request_id or uuid.uuid4()
        row = _infer(slot, req.text, request_id, req.source, key)
        (prediction_id,) = _log_rows([row])
        return _response(slot, row, prediction_id, datetime.now(timezone.utc))

    # ------------------------------------------------------------ prediction
    @app.post("/predict", response_model=PredictResponse, responses=_ERR, tags=["prediction"])
    def predict(req: PredictRequest) -> PredictResponse:
        """Fine-tuned model. Live inference; logged before it is returned."""
        return _predict("predict", req)

    @app.post("/predict_zero_shot", response_model=PredictResponse, responses=_ERR, tags=["prediction"])
    def predict_zero_shot(req: PredictRequest) -> PredictResponse:
        """Zero-shot baseline. Live inference; logged before it is returned."""
        return _predict("predict_zero_shot", req)

    @app.post("/predict_batch", response_model=PredictBatchResponse, responses=_ERR, tags=["prediction"])
    def predict_batch(req: PredictBatchRequest) -> PredictBatchResponse:
        """Score a fixed batch. All-or-nothing: one atomic insert for every row;
        if it fails, 503 and no predictions are returned. If a requested model is
        unavailable, 503 before any inference."""
        endpoints = {"fine_tuned": ["predict"], "zero_shot": ["predict_zero_shot"],
                     "both": ["predict", "predict_zero_shot"]}[req.models]
        slots = [_require_slot(e) for e in endpoints]
        key = _require_hash_key()
        request_id = uuid.uuid4()
        planned = [(slot, _infer(slot, t, request_id, req.source, key)) for slot in slots for t in req.texts]
        ids = _log_rows([row for _, row in planned])
        served_at = datetime.now(timezone.utc)
        preds = [_response(slot, row, pid, served_at) for (slot, row), pid in zip(planned, ids)]

        def summary(endpoint: str) -> Optional[BatchModelSummary]:
            items = [p for p in preds if p.endpoint == endpoint]
            if not items:
                return None
            lat = [p.latency_ms for p in items]
            return BatchModelSummary(
                run_name=items[0].run_name, n=len(items), total_latency_ms=sum(lat),
                mean_latency_ms=sum(lat) / len(lat), p95_latency_ms=_percentile(lat, 0.95),
                n_spam=sum(p.label == "spam" for p in items),
            )

        return PredictBatchResponse(request_id=request_id, fine_tuned=summary("predict"),
                                    zero_shot=summary("predict_zero_shot"), predictions=preds)

    # ------------------------------------------------------------ leaderboard
    @app.get("/experiments", response_model=ExperimentsResponse, responses=_ERR, tags=["experiments"])
    def experiments(split: Literal["validation", "test"] = Query("validation")) -> ExperimentsResponse:
        """Leaderboard for ONE split (never mixed), sorted by spam F1 desc."""
        try:
            exps = {int(e["id"]): e for e in store.list_experiments()}
            evals = store.list_evaluations(split)
            cmps = store.list_comparisons(split)
        except Exception as exc:
            log.error("experiments read failed error_type=%s", type(exc).__name__)
            raise ApiError(503, "database_unavailable", "experiment store unavailable", True) from None

        def mci(row: Dict, name: str) -> MetricWithCI:
            return MetricWithCI(value=row[name], ci_low=row[f"{name}_ci_low"], ci_high=row[f"{name}_ci_high"])

        summaries = []
        for ev in evals:
            if ev.get("split") != split:
                continue  # defensive: never let another split leak in
            e = exps.get(int(ev["experiment_id"]))
            if e is None:
                continue
            summaries.append(ExperimentSummary(
                experiment_id=e["id"], run_name=e["run_name"], kind=e["kind"], base_model=e["base_model"],
                seed=e.get("seed"), hyperparams=e.get("hyperparams") or {},
                is_selected=bool(e.get("is_selected")), is_deployed=bool(e.get("is_deployed")),
                split=split, n_examples=ev["n_examples"],
                f1_spam=mci(ev, "f1_spam"), precision_spam=mci(ev, "precision_spam"),
                recall_spam=mci(ev, "recall_spam"), accuracy=mci(ev, "accuracy"),
                created_at=e.get("created_at") or ev.get("created_at"),
            ))
        summaries.sort(key=lambda s: (-s.f1_spam.value, s.run_name))

        comparisons = []
        for c in cmps:
            a, b = exps.get(int(c["experiment_a_id"])), exps.get(int(c["experiment_b_id"]))
            if a is None or b is None or c.get("split") != split:
                continue
            comparisons.append(ComparisonSummary(
                split=split, run_a=a["run_name"], run_b=b["run_name"], metric=c["metric"],
                delta=c["delta"], ci_low=c["ci_low"], ci_high=c["ci_high"],
                method=c.get("method") or "paired_bootstrap", n_examples=c["n_examples"],
            ))
        return ExperimentsResponse(split=split, experiments=summaries, comparisons=comparisons)

    # ------------------------------------------------------------ ops
    @app.get("/metrics", response_model=MetricsResponse, responses=_ERR, tags=["ops"])
    def metrics() -> MetricsResponse:
        """Aggregates over the newest ``metrics_window`` prediction rows. When an
        endpoint's serving experiment is known, only its rows are counted."""
        try:
            rows = store.recent_predictions(settings.metrics_window)
        except Exception as exc:
            log.error("metrics read failed error_type=%s", type(exc).__name__)
            raise ApiError(503, "database_unavailable", "prediction log unavailable", True) from None
        out = []
        for endpoint in ENDPOINTS:
            slot = registry.slots[endpoint]
            sel = [r for r in rows if r["endpoint"] == endpoint
                   and (slot.experiment_id is None or r["experiment_id"] == slot.experiment_id)]
            lat = [float(r["latency_ms"]) for r in sel]
            out.append(EndpointMetrics(
                endpoint=endpoint,
                run_name=slot.run_name if slot.experiment_id is not None else None,
                n_predictions=len(sel),
                latency_ms_p50=_percentile(lat, 0.5),
                latency_ms_p95=_percentile(lat, 0.95),
                spam_rate=(sum(int(r["label"]) == 1 for r in sel) / len(sel)) if sel else None,
            ))
        return MetricsResponse(
            window=f"last {settings.metrics_window} predictions",
            endpoints=out,
            uptime_s=round(time.monotonic() - app.state.started_at, 1),
            process_rss_mb=_rss_mb(),
        )

    @app.get("/healthz", response_model=Health, tags=["ops"])
    def healthz() -> Health:
        """Always 200. 'degraded' if a model, its experiment row, or Supabase is down."""
        try:
            supabase_ok = bool(store.ping())
        except Exception:
            supabase_ok = False
        if supabase_ok:
            try:
                registry.resolve_experiments(store)
            except Exception:
                pass

        def status(slot: ModelSlot) -> ModelStatus:
            err = slot.error
            if slot.loaded and slot.experiment_id is None and not err:
                err = "experiment not resolved"
            return ModelStatus(loaded=slot.loaded, run_name=slot.run_name, experiment_id=slot.experiment_id,
                               model_id=slot.model_id, load_seconds=slot.load_seconds,
                               error=None if (slot.loaded and slot.experiment_id is not None) else err)

        ft, zs = status(registry.slots["predict"]), status(registry.slots["predict_zero_shot"])
        ok = supabase_ok and all(s.loaded and s.experiment_id is not None for s in (ft, zs))
        return Health(status="ok" if ok else "degraded", fine_tuned=ft, zero_shot=zs, supabase=supabase_ok)

    @app.get("/version", response_model=Version, tags=["ops"])
    def version() -> Version:
        return Version(
            git_sha=_git_sha(),
            torch_version=_pkg_version("torch"),
            transformers_version=_pkg_version("transformers"),
            fine_tuned_run=registry.slots["predict"].run_name,
            zero_shot_run=registry.slots["predict_zero_shot"].run_name,
            supabase_project_ref=settings.supabase_project_ref,
        )

    return app


app = create_app()
