"""Hand-worked checks for training/metrics.py (positive class = spam = 1)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from training.metrics import (bootstrap_indices, bootstrap_metrics, compute_metrics, confusion,
                              paired_bootstrap_delta, threshold_labels)

Y_TRUE = [1, 1, 1, 0, 0, 0, 0, 1]
Y_PRED = [1, 1, 0, 1, 0, 0, 0, 0]   # tp=2 fp=1 fn=2 tn=3


def test_confusion_hand_worked():
    assert confusion(Y_TRUE, Y_PRED) == {"tp": 2, "fp": 1, "fn": 2, "tn": 3}


def test_metrics_hand_worked():
    m = compute_metrics(Y_TRUE, Y_PRED)
    assert m["precision_spam"] == pytest.approx(2 / 3)
    assert m["recall_spam"] == pytest.approx(2 / 4)
    assert m["f1_spam"] == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))  # = 4/7
    assert m["f1_spam"] == pytest.approx(4 / 7)
    assert m["accuracy"] == pytest.approx(5 / 8)


def test_perfect_predictions():
    m = compute_metrics([0, 1, 1, 0], [0, 1, 1, 0])
    assert m == {"f1_spam": 1.0, "precision_spam": 1.0, "recall_spam": 1.0, "accuracy": 1.0}


def test_zero_division_no_predicted_spam():
    # true spam exists, model predicts none: tp=0 fp=0 fn=2 -> precision 0/0 -> 0
    m = compute_metrics([1, 1, 0], [0, 0, 0])
    assert m["precision_spam"] == 0.0
    assert m["recall_spam"] == 0.0
    assert m["f1_spam"] == 0.0
    assert m["accuracy"] == pytest.approx(1 / 3)


def test_zero_division_no_true_spam():
    # no spam at all, model predicts none: everything spam-related is 0/0 -> 0
    m = compute_metrics([0, 0, 0], [0, 0, 0])
    assert (m["precision_spam"], m["recall_spam"], m["f1_spam"]) == (0.0, 0.0, 0.0)
    assert m["accuracy"] == 1.0


def test_zero_division_all_false_positives():
    m = compute_metrics([0, 0], [1, 1])  # tp=0 fp=2 fn=0
    assert m["precision_spam"] == 0.0 and m["recall_spam"] == 0.0 and m["f1_spam"] == 0.0
    assert m["accuracy"] == 0.0


def test_empty_input():
    m = compute_metrics([], [])
    assert all(v == 0.0 for v in m.values())


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        confusion([0, 1], [0])
    with pytest.raises(ValueError):
        confusion([0, 2], [0, 1])


def test_threshold_inclusive():
    assert threshold_labels([0.49, 0.5, 0.51], 0.5).tolist() == [0, 1, 1]


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    t = (rng.random(n) < 0.15).astype(int)
    a = np.where(rng.random(n) < 0.9, t, 1 - t)
    b = np.where(rng.random(n) < 0.8, t, 1 - t)
    return t, a, b


def test_bootstrap_deterministic_and_seed_sensitive():
    t, a, _ = _data()
    r1 = bootstrap_metrics(t, a, n_samples=500, seed=123)
    r2 = bootstrap_metrics(t, a, n_samples=500, seed=123)
    r3 = bootstrap_metrics(t, a, n_samples=500, seed=124)
    assert r1 == r2
    assert r1 != r3
    for m, v in r1.items():
        assert v["ci_low"] <= v["value"] <= v["ci_high"], m
        assert v["value"] == pytest.approx(compute_metrics(t, a)[m])


def test_bootstrap_indices_shape_and_range():
    idx = bootstrap_indices(10, n_samples=7, seed=1)
    assert idx.shape == (7, 10)
    assert idx.min() >= 0 and idx.max() < 10
    assert np.array_equal(idx, bootstrap_indices(10, n_samples=7, seed=1))


def test_percentile_ci_matches_manual():
    t, a, _ = _data()
    idx = bootstrap_indices(len(t), 300, 99)
    f1s = [compute_metrics(t[i], a[i])["f1_spam"] for i in idx]
    lo, hi = np.percentile(f1s, [2.5, 97.5])
    r = bootstrap_metrics(t, a, n_samples=300, seed=99)["f1_spam"]
    assert r["ci_low"] == pytest.approx(lo) and r["ci_high"] == pytest.approx(hi)


def test_paired_bootstrap_uses_identical_indices():
    t, a, b = _data()
    res = paired_bootstrap_delta(t, a, b, n_samples=300, seed=7, return_draws=True)
    idx = bootstrap_indices(len(t), 300, 7)
    manual = np.array([compute_metrics(t[i], a[i])["f1_spam"] - compute_metrics(t[i], b[i])["f1_spam"]
                       for i in idx])
    assert np.allclose(res["draws"], manual)
    assert res["delta"] == pytest.approx(compute_metrics(t, a)["f1_spam"]
                                         - compute_metrics(t, b)["f1_spam"])
    assert res["ci_low"] <= res["delta"] <= res["ci_high"]


def test_paired_bootstrap_identical_models_zero_width():
    t, a, _ = _data()
    res = paired_bootstrap_delta(t, a, a, n_samples=200, seed=3)
    assert res["delta"] == 0.0 and res["ci_low"] == 0.0 and res["ci_high"] == 0.0


def test_paired_bootstrap_deterministic_and_length_check():
    t, a, b = _data()
    r1 = paired_bootstrap_delta(t, a, b, n_samples=200, seed=5)
    r2 = paired_bootstrap_delta(t, a, b, n_samples=200, seed=5)
    assert r1 == r2 and not math.isnan(r1["ci_low"])
    with pytest.raises(ValueError):
        paired_bootstrap_delta(t, a[:-1], b)


from training.metrics import auroc, average_precision, best_threshold_by_f1  # noqa: E402


def test_auroc_hand_worked():
    # pos scores {0.8, 0.4}, neg {0.6, 0.2}: pairs won 3 of 4 -> 0.75
    assert auroc([1, 0, 1, 0], [0.8, 0.6, 0.4, 0.2]) == pytest.approx(0.75)
    assert auroc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)  # tie counts half
    assert auroc([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.2]) == 1.0
    assert math.isnan(auroc([0, 0], [0.1, 0.2]))


def test_average_precision_hand_worked():
    # ranking: 0.8(+) 0.6(-) 0.4(+) 0.2(-): AP = 0.5*1 + 0.5*(2/3)
    assert average_precision([1, 0, 1, 0], [0.8, 0.6, 0.4, 0.2]) == pytest.approx(0.5 + 1 / 3)
    assert average_precision([1, 1, 0], [0.9, 0.8, 0.1]) == 1.0
    assert math.isnan(average_precision([0, 0], [0.3, 0.4]))


def test_best_threshold_by_f1():
    thr, f1 = best_threshold_by_f1([1, 1, 0, 0], [0.4, 0.3, 0.2, 0.1])
    assert thr == pytest.approx(0.3) and f1 == 1.0
