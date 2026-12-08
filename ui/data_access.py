"""Read-only leaderboard data from Supabase (anon key) plus pure formatting helpers.

The UI may read only the four anon-readable tables (dataset_versions,
experiments, evaluation_results, model_comparisons). Queries use the
supabase-py query builder; no raw SQL lives in this tier.

Statistics wording rules (docs/CONTRACTS.md):
* Validation rows are the leaderboard used for selection (spam F1 only).
* Test rows are the final held-out report and are shown separately.
* Differences between two runs come from a PAIRED bootstrap. A CI that
  contains 0 means "no detectable difference at this sample size", never
  "equivalent". Overlapping per-run intervals are not used to judge differences.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd

EXPERIMENT_COLUMNS = (
    "id,run_name,kind,dataset_version,base_model,seed,hyperparams,selection_metric,"
    "status,is_selected,is_deployed,notes,created_at"
)
EVALUATION_COLUMNS = (
    "experiment_id,split,n_examples,n_spam,"
    "f1_spam,f1_spam_ci_low,f1_spam_ci_high,"
    "precision_spam,precision_spam_ci_low,precision_spam_ci_high,"
    "recall_spam,recall_spam_ci_low,recall_spam_ci_high,"
    "accuracy,accuracy_ci_low,accuracy_ci_high,"
    "confusion,bootstrap_samples,latency_ms_p50,latency_ms_p95,eval_device,created_at"
)
COMPARISON_COLUMNS = (
    "split,experiment_a_id,experiment_b_id,metric,delta,ci_low,ci_high,method,"
    "bootstrap_samples,n_examples,created_at"
)

METRICS: Tuple[Tuple[str, str], ...] = (
    ("f1_spam", "Spam F1"),
    ("precision_spam", "Spam precision"),
    ("recall_spam", "Spam recall"),
    ("accuracy", "Accuracy"),
)
METRIC_LABELS = dict(METRICS)
KIND_LABELS = {"fine_tuned": "Fine-tuned small model", "zero_shot": "Zero-shot baseline"}
DIAGNOSTIC_LABEL = "Zero-shot diagnostic (threshold tuned on validation; not the baseline)"


def is_diagnostic(exp: Mapping[str, Any]) -> bool:
    """True for a diagnostic zero-shot row (e.g. a validation-tuned threshold).

    The evaluation code marks these with notes starting 'DIAGNOSTIC' and a run name
    ending in '_valtuned'. Either marker is enough; such a row is never the baseline.
    """
    notes = str(exp.get("notes") or "")
    return exp.get("kind") == "zero_shot" and (
        notes.upper().startswith("DIAGNOSTIC") or str(exp.get("run_name", "")).endswith("_valtuned"))


def type_label(exp: Mapping[str, Any]) -> str:
    if is_diagnostic(exp):
        return DIAGNOSTIC_LABEL
    return KIND_LABELS.get(exp.get("kind"), exp.get("kind", "unknown"))
SPLIT_LABELS = {
    "validation": "Validation (used to choose the model)",
    "test": "Test (final held-out report, not used to choose)",
    "adversarial_local": "Local adversarial set (stress test)",
}

NO_DIFFERENCE = "No detectable difference at this sample size"


# ---------------------------------------------------------------------------
# Supabase reads (anon key)
# ---------------------------------------------------------------------------
def make_anon_client(url: str, anon_key: str):
    """Create a supabase-py client with the public anon key."""
    from supabase import create_client  # imported lazily: tests need not touch it

    return create_client(url, anon_key)


def fetch_tables(client: Any) -> Dict[str, List[dict]]:
    """Read the three leaderboard tables. Raises on any client/network error."""
    return {
        "experiments": client.table("experiments").select(EXPERIMENT_COLUMNS)
        .order("id").execute().data or [],
        "evaluation_results": client.table("evaluation_results").select(EVALUATION_COLUMNS)
        .order("experiment_id").execute().data or [],
        "model_comparisons": client.table("model_comparisons").select(COMPARISON_COLUMNS)
        .execute().data or [],
    }


def describe_db_error(exc: BaseException) -> str:
    """Plain-language explanation of a failed leaderboard read (no secrets)."""
    name = type(exc).__name__
    text = str(exc).lower()
    if "timeout" in name.lower() or "timed out" in text:
        return "The results database did not answer in time."
    if any(m in text for m in ("name or service", "nodename", "getaddrinfo", "resolve")):
        return "The results database address could not be found (DNS lookup failed)."
    if any(m in text for m in ("connection refused", "connecterror", "connection")):
        return "A connection to the results database could not be opened."
    if any(m in text for m in ("401", "403", "jwt", "permission", "apikey")):
        return "The results database refused the read (check the anon key and its read policies)."
    if "does not exist" in text or "42p01" in text or "pgrst" in text:
        return "The results tables were not found (the database migration may not be applied yet)."
    return f"The results database read failed ({name})."


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def fmt_metric(value: Optional[float]) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{float(value):.3f}"


def fmt_ci(low: Optional[float], high: Optional[float]) -> str:
    if low is None or high is None or pd.isna(low) or pd.isna(high):
        return "CI not available"
    return f"[{float(low):.3f}, {float(high):.3f}]"


def fmt_metric_with_ci(value, low, high) -> str:
    return f"{fmt_metric(value)} (95% CI {fmt_ci(low, high)})"


def ci_contains_zero(low: float, high: float) -> bool:
    return float(low) <= 0.0 <= float(high)


def describe_comparison(delta: float, ci_low: float, ci_high: float,
                        run_a: str, run_b: str, metric: str = "f1_spam") -> Dict[str, str]:
    """Plain-language verdict for a paired-bootstrap difference (delta = a - b)."""
    label = METRIC_LABELS.get(metric, metric)
    interval = fmt_ci(ci_low, ci_high)
    if ci_contains_zero(ci_low, ci_high):
        verdict = NO_DIFFERENCE
        sentence = (
            f"{run_a} minus {run_b} on {label}: {float(delta):+.3f}, 95% CI {interval}. "
            "The interval includes 0, so this data cannot tell these two apart. "
            "That does not mean they are equivalent; a larger evaluation set might "
            "reveal a difference."
        )
    else:
        winner, loser = (run_a, run_b) if float(ci_low) > 0 else (run_b, run_a)
        verdict = f"{winner} is higher (detectable difference)"
        sentence = (
            f"{run_a} minus {run_b} on {label}: {float(delta):+.3f}, 95% CI {interval}. "
            f"The interval excludes 0, so {winner} scores higher than {loser} on this data."
        )
    return {"verdict": verdict, "sentence": sentence}


def _parse_ts(value: Any) -> Optional[datetime]:
    if value in (None, ""):
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(ts) else ts.to_pydatetime()


# ---------------------------------------------------------------------------
# Leaderboard assembly (pure)
# ---------------------------------------------------------------------------
@dataclass
class Leaderboard:
    tables: Dict[str, pd.DataFrame]            # split -> display frame
    comparisons: pd.DataFrame
    as_of: Optional[datetime]                   # latest created_at in the data
    selected_run: Optional[str]
    deployed_runs: Dict[str, str] = field(default_factory=dict)  # kind -> run_name
    source: str = "supabase"
    raw_evals: List[dict] = field(default_factory=list)

    def split(self, name: str) -> pd.DataFrame:
        return self.tables.get(name, pd.DataFrame())


def _pair_key(a: int, b: int) -> Tuple[int, int]:
    return (a, b) if a <= b else (b, a)


def build_leaderboard(tables: Mapping[str, List[dict]], source: str = "supabase") -> Leaderboard:
    exps = {int(e["id"]): e for e in tables.get("experiments", [])}
    evals = list(tables.get("evaluation_results", []))
    comps = list(tables.get("model_comparisons", []))

    selected = next((e for e in exps.values() if e.get("is_selected")), None)
    deployed = {e["kind"]: e["run_name"] for e in exps.values() if e.get("is_deployed")}

    def run_name(exp_id: Any) -> str:
        e = exps.get(int(exp_id))
        return e["run_name"] if e else f"experiment #{exp_id}"

    # Paired comparisons indexed by (split, metric, unordered pair).
    comp_index: Dict[Tuple[str, str, Tuple[int, int]], dict] = {}
    comp_rows = []
    for c in comps:
        a, b = int(c["experiment_a_id"]), int(c["experiment_b_id"])
        comp_index[(c["split"], c["metric"], _pair_key(a, b))] = c
        desc = describe_comparison(c["delta"], c["ci_low"], c["ci_high"],
                                   run_name(a), run_name(b), c["metric"])
        comp_rows.append({
            "Split": c["split"],
            "Run A": run_name(a),
            "Run B": run_name(b),
            "Metric": METRIC_LABELS.get(c["metric"], c["metric"]),
            "Difference (A - B)": round(float(c["delta"]), 4),
            "95% CI (paired bootstrap)": fmt_ci(c["ci_low"], c["ci_high"]),
            "Verdict": desc["verdict"],
            "Examples": c.get("n_examples"),
            "source": source,
        })

    def vs_selected(exp_id: int, split: str) -> str:
        if selected is None:
            return "no run selected yet"
        sel_id = int(selected["id"])
        if exp_id == sel_id:
            return "this is the selected run"
        c = comp_index.get((split, "f1_spam", _pair_key(exp_id, sel_id)))
        if c is None:
            return "not compared (overlapping intervals alone are not evidence)"
        return describe_comparison(c["delta"], c["ci_low"], c["ci_high"],
                                   run_name(c["experiment_a_id"]),
                                   run_name(c["experiment_b_id"]))["verdict"]

    by_split: Dict[str, List[dict]] = {}
    timestamps = [_parse_ts(r.get("created_at")) for r in
                  list(exps.values()) + evals + comps]
    for r in evals:
        exp_id = int(r["experiment_id"])
        e = exps.get(exp_id, {})
        row = {
            "Run": run_name(exp_id),
            "Type": type_label(e) if e else "unknown",
            "Base model": e.get("base_model", ""),
            "Selected": bool(e.get("is_selected")),
            "Deployed": bool(e.get("is_deployed")),
            "Examples": r.get("n_examples"),
        }
        for key, label in METRICS:
            row[label] = r.get(key)
            row[f"{label} 95% CI"] = fmt_ci(r.get(f"{key}_ci_low"), r.get(f"{key}_ci_high"))
        row["vs selected run (paired bootstrap, spam F1)"] = vs_selected(exp_id, r["split"])
        row["source"] = source
        by_split.setdefault(r["split"], []).append(row)

    frames = {}
    for split, rows in by_split.items():
        df = pd.DataFrame(rows)
        frames[split] = sort_board(df, "Spam F1", ascending=False)

    valid_ts = [t for t in timestamps if t is not None]
    return Leaderboard(
        tables=frames,
        comparisons=pd.DataFrame(comp_rows),
        as_of=max(valid_ts) if valid_ts else None,
        selected_run=selected["run_name"] if selected else None,
        deployed_runs=deployed,
        source=source,
        raw_evals=[dict(r, run_name=run_name(r["experiment_id"])) for r in evals],
    )


def sort_board(df: pd.DataFrame, by: str, ascending: bool = False) -> pd.DataFrame:
    if df.empty or by not in df.columns:
        return df.reset_index(drop=True)
    return df.sort_values(by=by, ascending=ascending, kind="mergesort",
                          na_position="last").reset_index(drop=True)


def deployed_test_summary(board: Leaderboard, kind: str = "fine_tuned") -> Optional[Dict[str, str]]:
    """Test-split metrics (with CI) for the deployed model of ``kind``, if published."""
    run = board.deployed_runs.get(kind)
    if not run:
        return None
    for r in board.raw_evals:
        if r["run_name"] == run and r["split"] == "test":
            out = {"run_name": run, "n_examples": str(r.get("n_examples"))}
            for key, label in METRICS:
                out[label] = fmt_metric_with_ci(r.get(key), r.get(f"{key}_ci_low"),
                                                r.get(f"{key}_ci_high"))
            return out
    return None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
