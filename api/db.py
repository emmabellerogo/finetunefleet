"""Experiment-store / prediction-log repository for the API tier.

The FastAPI app only talks to storage through the :class:`Store` protocol.
Two implementations:

* :class:`SupabaseStore` -- the real one. Uses the SERVICE-ROLE key (env
  ``SUPABASE_URL`` / ``SUPABASE_SERVICE_KEY``) and the tables defined in
  ``db/migrations/002_finetunefleet.sql``. The key is never logged.
* :class:`InMemoryStore` -- an offline fake for tests (and the test-only
  ``FTF_FAKE_MODELS`` demo mode). It can be told to fail on reads or writes.

:class:`UnconfiguredStore` stands in when no credentials are set: every call
raises :class:`StoreError`, so read endpoints answer 503 and predictions are
refused (never served unlogged).

Every failure is surfaced as :class:`StoreError` whose message is a fixed,
generic string. Driver exception text is deliberately dropped because it can
echo row values.
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

# Columns of the ``predictions`` table this service writes. Text is never one.
PREDICTION_COLUMNS = (
    "experiment_id",
    "endpoint",
    "request_id",
    "input_hash",
    "hash_scheme",
    "input_char_len",
    "label",
    "label_name",
    "spam_probability",
    "latency_ms",
    "source",
)

_EXPERIMENT_COLS = "id,run_name,kind,base_model,seed,hyperparams,is_selected,is_deployed,status,created_at"
_EVAL_COLS = (
    "experiment_id,split,n_examples,n_spam,"
    "f1_spam,f1_spam_ci_low,f1_spam_ci_high,"
    "precision_spam,precision_spam_ci_low,precision_spam_ci_high,"
    "recall_spam,recall_spam_ci_low,recall_spam_ci_high,"
    "accuracy,accuracy_ci_low,accuracy_ci_high,created_at"
)
_CMP_COLS = (
    "split,experiment_a_id,experiment_b_id,metric,delta,ci_low,ci_high,method,n_examples"
)
_PRED_METRIC_COLS = "experiment_id,endpoint,latency_ms,label,created_at"


class StoreError(RuntimeError):
    """Storage unavailable or rejected the operation. Message is generic."""


@runtime_checkable
class Store(Protocol):
    """Everything the API needs from storage."""

    def ping(self) -> bool: ...

    def get_experiment(self, run_name: str) -> Optional[Dict[str, Any]]:
        """``{'id', 'run_name', 'kind'}`` for ``experiments.run_name`` or None."""

    def list_experiments(self) -> List[Dict[str, Any]]: ...

    def list_evaluations(self, split: str) -> List[Dict[str, Any]]:
        """Flat ``evaluation_results`` rows for exactly this split."""

    def list_comparisons(self, split: str) -> List[Dict[str, Any]]: ...

    def insert_predictions(self, rows: List[Dict[str, Any]]) -> List[int]:
        """Insert all rows atomically and return their ids in order.

        Either every row is written or none is (raises StoreError).
        """

    def recent_predictions(self, limit: int) -> List[Dict[str, Any]]:
        """Newest-first ``experiment_id, endpoint, latency_ms, label, created_at``."""


def _check_prediction_rows(rows: List[Dict[str, Any]]) -> None:
    for r in rows:
        if set(r) != set(PREDICTION_COLUMNS):
            # Programming error; message lists column names only, never values.
            raise ValueError(f"prediction row must have exactly columns {PREDICTION_COLUMNS}")


# ---------------------------------------------------------------------------
# Supabase
# ---------------------------------------------------------------------------
class SupabaseStore:
    def __init__(self, url: str, service_key: str, timeout_s: float = 5.0):
        if not url or not service_key:
            raise StoreError("supabase not configured")
        self._url = url
        self._key = service_key
        self._timeout_s = timeout_s
        self._client = None
        self._lock = threading.Lock()

    def __repr__(self) -> str:  # never show the key
        return "SupabaseStore(<configured>)"

    def _db(self):
        with self._lock:
            if self._client is None:
                try:
                    from supabase import ClientOptions, create_client

                    self._client = create_client(
                        self._url,
                        self._key,
                        options=ClientOptions(
                            postgrest_client_timeout=self._timeout_s,
                            auto_refresh_token=False,
                            persist_session=False,
                        ),
                    )
                except Exception:
                    raise StoreError("supabase client could not be created") from None
            return self._client

    def _run(self, fn, what: str):
        try:
            return fn(self._db())
        except StoreError:
            raise
        except Exception:
            # Drop driver text (may contain row values) and the chained traceback.
            raise StoreError(f"supabase {what} failed") from None

    def ping(self) -> bool:
        try:
            self._run(lambda c: c.table("experiments").select("id").limit(1).execute(), "ping")
            return True
        except StoreError:
            return False

    def get_experiment(self, run_name: str) -> Optional[Dict[str, Any]]:
        resp = self._run(
            lambda c: c.table("experiments")
            .select("id,run_name,kind")
            .eq("run_name", run_name)
            .limit(1)
            .execute(),
            "experiment lookup",
        )
        return resp.data[0] if resp.data else None

    def list_experiments(self) -> List[Dict[str, Any]]:
        return self._run(
            lambda c: c.table("experiments").select(_EXPERIMENT_COLS).execute(), "read"
        ).data

    def list_evaluations(self, split: str) -> List[Dict[str, Any]]:
        return self._run(
            lambda c: c.table("evaluation_results").select(_EVAL_COLS).eq("split", split).execute(),
            "read",
        ).data

    def list_comparisons(self, split: str) -> List[Dict[str, Any]]:
        return self._run(
            lambda c: c.table("model_comparisons").select(_CMP_COLS).eq("split", split).execute(),
            "read",
        ).data

    def insert_predictions(self, rows: List[Dict[str, Any]]) -> List[int]:
        _check_prediction_rows(rows)
        payload = [{**r, "request_id": str(r["request_id"])} for r in rows]
        # One PostgREST request == one INSERT statement == atomic for all rows.
        resp = self._run(lambda c: c.table("predictions").insert(payload).execute(), "insert")
        data = resp.data or []
        if len(data) != len(rows):
            raise StoreError("supabase insert returned an unexpected row count")
        return [int(d["id"]) for d in data]

    def recent_predictions(self, limit: int) -> List[Dict[str, Any]]:
        return self._run(
            lambda c: c.table("predictions")
            .select(_PRED_METRIC_COLS)
            .order("created_at", desc=True)
            .limit(limit)
            .execute(),
            "read",
        ).data


class UnconfiguredStore:
    """Used when SUPABASE_URL / SUPABASE_SERVICE_KEY are absent."""

    def ping(self) -> bool:
        return False

    def _fail(self, *_a, **_k):
        raise StoreError("database not configured")

    get_experiment = list_experiments = list_evaluations = list_comparisons = _fail
    insert_predictions = recent_predictions = _fail


# ---------------------------------------------------------------------------
# In-memory fake (tests / FTF_FAKE_MODELS demo)
# ---------------------------------------------------------------------------
class InMemoryStore:
    """Thread-safe fake mirroring the Supabase tables the API touches.

    ``fail_reads`` / ``fail_writes`` simulate an outage or insert timeout.
    """

    def __init__(self) -> None:
        self.experiments: List[Dict[str, Any]] = []
        self.evaluations: List[Dict[str, Any]] = []
        self.comparisons: List[Dict[str, Any]] = []
        self.predictions: List[Dict[str, Any]] = []
        self.fail_reads = False
        self.fail_writes = False
        self._lock = threading.Lock()
        self._next_pred_id = 1

    # --- seeding helpers (not part of the protocol) ---
    def add_experiment(self, run_name: str, kind: str, **extra: Any) -> int:
        with self._lock:
            eid = len(self.experiments) + 1
            row = {
                "id": eid,
                "run_name": run_name,
                "kind": kind,
                "base_model": extra.pop("base_model", "fake/base-model"),
                "seed": extra.pop("seed", None),
                "hyperparams": extra.pop("hyperparams", {}),
                "is_selected": extra.pop("is_selected", False),
                "is_deployed": extra.pop("is_deployed", False),
                "status": extra.pop("status", "completed"),
                "created_at": extra.pop("created_at", datetime(2026, 12, 1, tzinfo=timezone.utc).isoformat()),
                **extra,
            }
            self.experiments.append(row)
            return eid

    def add_evaluation(self, experiment_id: int, split: str, f1: float, n: int = 500, **extra: Any) -> None:
        def m(v: float, name: str) -> Dict[str, float]:
            return {name: v, f"{name}_ci_low": max(0.0, v - 0.05), f"{name}_ci_high": min(1.0, v + 0.05)}

        row: Dict[str, Any] = {"experiment_id": experiment_id, "split": split, "n_examples": n, "n_spam": n // 7}
        row.update(m(f1, "f1_spam"))
        row.update(m(extra.pop("precision", f1), "precision_spam"))
        row.update(m(extra.pop("recall", f1), "recall_spam"))
        row.update(m(extra.pop("accuracy", 0.95), "accuracy"))
        row["created_at"] = datetime(2026, 12, 2, tzinfo=timezone.utc).isoformat()
        row.update(extra)
        with self._lock:
            self.evaluations.append(row)

    def add_comparison(self, split: str, a: int, b: int, delta: float, lo: float, hi: float, n: int = 500) -> None:
        with self._lock:
            self.comparisons.append(
                {"split": split, "experiment_a_id": a, "experiment_b_id": b, "metric": "f1_spam",
                 "delta": delta, "ci_low": lo, "ci_high": hi, "method": "paired_bootstrap", "n_examples": n}
            )

    # --- protocol ---
    def _read(self) -> None:
        if self.fail_reads:
            raise StoreError("database unavailable (simulated)")

    def ping(self) -> bool:
        return not self.fail_reads

    def get_experiment(self, run_name: str) -> Optional[Dict[str, Any]]:
        self._read()
        for e in self.experiments:
            if e["run_name"] == run_name:
                return {"id": e["id"], "run_name": e["run_name"], "kind": e["kind"]}
        return None

    def list_experiments(self) -> List[Dict[str, Any]]:
        self._read()
        return [dict(e) for e in self.experiments]

    def list_evaluations(self, split: str) -> List[Dict[str, Any]]:
        self._read()
        return [dict(e) for e in self.evaluations if e["split"] == split]

    def list_comparisons(self, split: str) -> List[Dict[str, Any]]:
        self._read()
        return [dict(c) for c in self.comparisons if c["split"] == split]

    def insert_predictions(self, rows: List[Dict[str, Any]]) -> List[int]:
        _check_prediction_rows(rows)
        if self.fail_writes:
            raise StoreError("insert failed (simulated)")
        known = {e["id"] for e in self.experiments}
        with self._lock:
            if any(r["experiment_id"] not in known for r in rows):
                raise StoreError("foreign key violation (simulated)")
            ids = []
            for r in rows:
                pid = self._next_pred_id
                self._next_pred_id += 1
                self.predictions.append(
                    {"id": pid, **r, "created_at": datetime.now(timezone.utc).isoformat()}
                )
                ids.append(pid)
            return ids

    def recent_predictions(self, limit: int) -> List[Dict[str, Any]]:
        self._read()
        cols = ("experiment_id", "endpoint", "latency_ms", "label", "created_at")
        rows = sorted(self.predictions, key=lambda r: r["id"], reverse=True)[:limit]
        return [{k: r[k] for k in cols} for r in rows]


def build_store(settings) -> Store:
    """Real store when credentials exist, otherwise an always-failing stand-in."""
    if settings.supabase_configured:
        return SupabaseStore(settings.supabase_url, settings.supabase_service_key, settings.db_timeout_s)
    return UnconfiguredStore()
