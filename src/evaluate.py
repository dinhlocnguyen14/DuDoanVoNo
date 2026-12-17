# Công dụng: Tính chỉ số phân loại, chi phí và độ bất định.
# Hoạt động: Nhận nhãn/điểm để tính metrics, đường ngưỡng, bootstrap và chỉ số theo nhóm.

"""Shared binary metrics; these functions never fit or select a model implicitly."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


def _arrays(y, scores):
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or scores.ndim != 1 or len(y) != len(scores) or not len(y):
        raise ValueError("Expected non-empty, equally sized 1D label/score arrays.")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Labels must be 0/1 and scores must be finite.")
    return y.astype(int), scores


def binary_metrics(y, scores, *, threshold=0.5, probabilities=True):
    """For PLA pass probabilities=False and threshold=0 (no fake PD metrics)."""
    y, scores = _arrays(y, scores)
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite.")
    if probabilities and ((scores < 0).any() or (scores > 1).any()):
        raise ValueError("PD must lie in [0, 1].")
    predicted = scores >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))
    both_classes = len(np.unique(y)) == 2
    auc = float(roc_auc_score(y, scores)) if both_classes else None
    ks = None
    if both_classes:
        fpr, tpr, _ = roc_curve(y, scores)
        ks = float(np.max(np.abs(tpr - fpr)))  # empirical two-sample KS; AUC conveys direction
    result = {
        "n": len(y), "threshold": float(threshold), "roc_auc": auc,
        "gini": 2 * auc - 1 if auc is not None else None, "ks": ks,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "flag_rate": float(predicted.mean()),
        "miss_rate": fn / (tp + fn) if tp + fn else None,
        "cost_total": 5 * fn + fp, "cost_per_customer": (5 * fn + fp) / len(y),
        "log_loss": None, "brier": None,
    }
    if probabilities:
        result["log_loss"] = float(log_loss(y, scores, labels=[0, 1]))
        result["brier"] = float(brier_score_loss(y, scores))
    return result


def threshold_curve(y, probabilities):
    """All distinct decisions; includes flag-none and flag-all, with tied PD grouped."""
    y, probabilities = _arrays(y, probabilities)
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("PD must lie in [0, 1].")
    if len(np.unique(y)) != 2:
        raise ValueError("Threshold selection requires both classes.")
    fpr, tpr, thresholds = roc_curve(y, probabilities, drop_intermediate=False)
    positives, negatives = int(y.sum()), int((y == 0).sum())
    tp = np.rint(tpr * positives).astype(int)
    fp = np.rint(fpr * negatives).astype(int)
    fn = positives - tp
    thresholds[0] = np.nextafter(float(probabilities.max()), np.inf)
    return pd.DataFrame({
        "threshold": thresholds, "tp": tp, "fp": fp, "fn": fn,
        "tn": negatives - fp, "cost_total": 5 * fn + fp,
        "cost_per_customer": (5 * fn + fp) / len(y),
        "flag_rate": (tp + fp) / len(y), "miss_rate": fn / positives,
    })


def select_threshold_on_val(y_val, pd_val):
    """Minimize 5 FN + FP on Val only; ties favor fewer interventions."""
    curve = threshold_curve(y_val, pd_val)
    best = curve.sort_values(["cost_total", "flag_rate", "threshold"],
                             ascending=[True, True, False]).iloc[0]
    return float(best["threshold"]), curve


def bootstrap_auc(y, scores, *, seed, n_bootstrap=1000):
    """Stratified percentile CI, preserving class counts; no retraining/tuning.

    The CI is conditional on this fitted model and split, not training uncertainty.
    Use the same seed and sample ordering for paired resamples across models.
    """
    y, scores = _arrays(y, scores)
    if n_bootstrap < 1000 or len(np.unique(y)) != 2:
        raise ValueError("Need both classes and at least 1000 bootstrap repetitions.")
    rng = np.random.default_rng(seed)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    estimates = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = np.concatenate([rng.choice(positive, len(positive), replace=True),
                              rng.choice(negative, len(negative), replace=True)])
        estimates[i] = roc_auc_score(y[idx], scores[idx])
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {"auc": float(roc_auc_score(y, scores)), "ci_low": float(low),
            "ci_high": float(high), "n_bootstrap": n_bootstrap, "seed": int(seed),
            "method": "stratified percentile bootstrap"}


def metrics_by_group(y, scores, groups, *, threshold):
    y, scores = _arrays(y, scores)
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) != len(y) or pd.isna(groups).any():
        raise ValueError("Expected one non-missing group value per customer.")
    return pd.DataFrame([
        {"group": group, **binary_metrics(y[groups == group], scores[groups == group],
                                          threshold=threshold)}
        for group in np.unique(groups)
    ])
