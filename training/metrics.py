"""Spam-class metrics and bootstrap CIs, written and tested in-house (no sklearn).

Positive class = spam (label 1). Zero-division convention: a ratio whose
denominator is 0 is reported as 0.0 (same value as sklearn's ``zero_division=0``):

* precision = tp / (tp + fp)       -> 0.0 if the model predicts no spam
* recall    = tp / (tp + fn)       -> 0.0 if there is no spam in the sample
* f1        = 2 tp / (2 tp + fp + fn) -> 0.0 if tp + fp + fn == 0
* accuracy  = (tp + tn) / n        -> 0.0 if n == 0

Bootstrap: percentile intervals; resample indices with
``numpy.random.default_rng(seed).integers(0, n, size=(B, n))``. The paired version
draws ONE index matrix and scores BOTH models on it.
"""
from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple

import numpy as np

from shared.contracts import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, CI_LEVEL

METRICS = ("f1_spam", "precision_spam", "recall_spam", "accuracy")


def confusion(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, int]:
    t = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    if t.shape != p.shape:
        raise ValueError("y_true and y_pred must have the same length")
    if t.size and (not np.isin(t, (0, 1)).all() or not np.isin(p, (0, 1)).all()):
        raise ValueError("labels must be 0 (ham) or 1 (spam)")
    return {
        "tp": int(((t == 1) & (p == 1)).sum()),
        "fp": int(((t == 0) & (p == 1)).sum()),
        "fn": int(((t == 1) & (p == 0)).sum()),
        "tn": int(((t == 0) & (p == 0)).sum()),
    }


def _div(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b != 0)


def metrics_from_counts(tp, fp, fn, tn) -> Dict[str, np.ndarray]:
    """Vectorised over arrays of counts (used by the bootstrap)."""
    return {
        "f1_spam": _div(2 * np.asarray(tp), 2 * np.asarray(tp) + np.asarray(fp) + np.asarray(fn)),
        "precision_spam": _div(tp, np.asarray(tp) + np.asarray(fp)),
        "recall_spam": _div(tp, np.asarray(tp) + np.asarray(fn)),
        "accuracy": _div(np.asarray(tp) + np.asarray(tn),
                         np.asarray(tp) + np.asarray(fp) + np.asarray(fn) + np.asarray(tn)),
    }


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    c = confusion(y_true, y_pred)
    return {k: float(v) for k, v in metrics_from_counts(c["tp"], c["fp"], c["fn"], c["tn"]).items()}


def bootstrap_indices(n: int, n_samples: int = BOOTSTRAP_SAMPLES,
                      seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_samples, n))


def _counts_on(idx: np.ndarray, t: np.ndarray, p: np.ndarray):
    tt, pp = t[idx], p[idx]
    return ((tt == 1) & (pp == 1)).sum(1), ((tt == 0) & (pp == 1)).sum(1), \
        ((tt == 1) & (pp == 0)).sum(1), ((tt == 0) & (pp == 0)).sum(1)


def _percentile_ci(values: np.ndarray, level: float = CI_LEVEL) -> Tuple[float, float]:
    alpha = (1.0 - level) / 2.0
    lo, hi = np.percentile(values, [100 * alpha, 100 * (1 - alpha)])
    return float(lo), float(hi)


def bootstrap_metrics(y_true: Sequence[int], y_pred: Sequence[int],
                      n_samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED,
                      level: float = CI_LEVEL) -> Dict[str, Dict[str, float]]:
    """Point estimate + percentile CI for every metric in ``METRICS``."""
    t = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    point = compute_metrics(t, p)
    idx = bootstrap_indices(len(t), n_samples, seed)
    boot = metrics_from_counts(*_counts_on(idx, t, p))
    out = {}
    for m in METRICS:
        lo, hi = _percentile_ci(boot[m], level)
        out[m] = {"value": point[m], "ci_low": lo, "ci_high": hi}
    return out


def paired_bootstrap_delta(y_true: Sequence[int], pred_a: Sequence[int], pred_b: Sequence[int],
                           metric: str = "f1_spam", n_samples: int = BOOTSTRAP_SAMPLES,
                           seed: int = BOOTSTRAP_SEED, level: float = CI_LEVEL,
                           return_draws: bool = False):
    """delta = metric(a) - metric(b); CI from the SAME resampled indices for a and b."""
    t = np.asarray(y_true, dtype=np.int64)
    a = np.asarray(pred_a, dtype=np.int64)
    b = np.asarray(pred_b, dtype=np.int64)
    if not (len(t) == len(a) == len(b)):
        raise ValueError("paired bootstrap needs predictions on the same examples")
    delta = compute_metrics(t, a)[metric] - compute_metrics(t, b)[metric]
    idx = bootstrap_indices(len(t), n_samples, seed)
    da = metrics_from_counts(*_counts_on(idx, t, a))[metric]
    db = metrics_from_counts(*_counts_on(idx, t, b))[metric]
    draws = da - db
    lo, hi = _percentile_ci(draws, level)
    res = {"delta": float(delta), "ci_low": lo, "ci_high": hi, "n_examples": int(len(t))}
    if return_draws:
        res["draws"] = draws
    return res


def latency_percentiles(ms: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(ms, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def threshold_labels(probs: Sequence[float], threshold: float) -> np.ndarray:
    return (np.asarray(probs, dtype=np.float64) >= threshold).astype(np.int64)


MetricFn = Callable[[Sequence[int], Sequence[int]], Dict[str, float]]


def auroc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Threshold-free ROC AUC (Mann-Whitney U with average ranks for ties).

    Returns NaN if only one class is present.
    """
    t = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos, n_neg = int((t == 1).sum()), int((t == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[t == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def average_precision(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """PR-AUC as average precision: sum over distinct thresholds of
    (R_k - R_{k-1}) * P_k, scores sorted descending (same definition as sklearn).
    Returns NaN if there are no positives.
    """
    t = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((t == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted, t_sorted = s[order], t[order]
    tps = np.cumsum(t_sorted)
    fps = np.cumsum(1 - t_sorted)
    last = np.r_[np.where(np.diff(s_sorted) != 0)[0], len(s_sorted) - 1]  # end of tie blocks
    tp, fp = tps[last], fps[last]
    precision = tp / (tp + fp)
    recall = tp / n_pos
    prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev) * precision))


def best_threshold_by_f1(y_true: Sequence[int], scores: Sequence[float],
                         prefer: float = 0.5) -> Tuple[float, float]:
    """Threshold maximising spam F1 (label spam iff score >= thr), searched over the
    distinct observed scores. Tie rule: the threshold closest to ``prefer``, then the
    larger one. Use on VALIDATION only. Returns (threshold, f1)."""
    t = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    best = None
    for thr in np.unique(s):
        f1 = compute_metrics(t, (s >= thr).astype(np.int64))["f1_spam"]
        key = (round(f1, 12), -abs(thr - prefer), thr)
        if best is None or key > best[0]:
            best = (key, float(thr), f1)
    return best[1], best[2]
