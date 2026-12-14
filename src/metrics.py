"""Classification + calibration metrics shared by training and evaluation.

All metrics are robust to classes that are absent from ``y_true`` (common in tiny
synthetic runs and small validation folds): such classes are excluded from macro
averages that are undefined for them, and no sklearn warnings are emitted.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.models.calibration import compute_ece

_EPS = 1e-12


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll_from_probs(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], _EPS, 1.0))))


def _nan_to_none(x: float) -> float | None:
    return None if x is None or not np.isfinite(x) else float(x)


def classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute headline, per-class and calibration metrics from class probabilities.

    Returns a JSON-serialisable dict with:
        accuracy, macro_f1, weighted_f1, balanced_accuracy, pr_auc_ovr_macro,
        roc_auc_ovr_macro, nll, ece, mce, n_samples, classes_present, per_class{...},
        confusion_matrix (list of lists, rows = true, cols = predicted).
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).ravel()
    num_classes = len(class_names)
    if p.ndim != 2 or p.shape != (len(y), num_classes):
        raise ValueError(f"probs must be (N, {num_classes}), got {p.shape} for N={len(y)}")
    all_labels = list(range(num_classes))
    pred = p.argmax(axis=1)

    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=all_labels, average=None, zero_division=0
    )
    present = support > 0

    # Balanced accuracy = mean recall over classes present in y_true (sklearn definition),
    # computed directly to avoid sklearn's "y_pred contains classes not in y_true" warning.
    balanced_acc = float(recall[present].mean()) if present.any() else 0.0

    pr_auc = np.full(num_classes, np.nan)
    roc_auc = np.full(num_classes, np.nan)
    for c in all_labels:
        positives = y == c
        if positives.any():
            pr_auc[c] = average_precision_score(positives, p[:, c])
            if not positives.all():
                roc_auc[c] = roc_auc_score(positives, p[:, c])

    ece = compute_ece(p, y, n_bins=n_bins)
    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "pr_auc": _nan_to_none(pr_auc[i]),
            "roc_auc": _nan_to_none(roc_auc[i]),
        }
        for i, name in enumerate(class_names)
    }
    return {
        "n_samples": int(len(y)),
        "classes_present": [class_names[i] for i in all_labels if present[i]],
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(
            f1_score(y, pred, labels=all_labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y, pred, labels=all_labels, average="weighted", zero_division=0)
        ),
        "balanced_accuracy": balanced_acc,
        "pr_auc_ovr_macro": _nan_to_none(np.nanmean(pr_auc)) if present.any() else None,
        "roc_auc_ovr_macro": (
            _nan_to_none(np.nanmean(roc_auc)) if np.isfinite(roc_auc).any() else None
        ),
        "nll": nll_from_probs(p, y),
        "ece": ece.ece,
        "mce": ece.mce,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y, pred, labels=all_labels).tolist(),
    }


HEADLINE_METRICS = (
    "macro_f1",
    "balanced_accuracy",
    "weighted_f1",
    "pr_auc_ovr_macro",
    "accuracy",
    "nll",
    "ece",
)


def headline(metrics: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Flat ``{prefix+name: value}`` dict of scalar headline metrics (for loggers)."""
    return {
        f"{prefix}{k}": float(metrics[k])
        for k in HEADLINE_METRICS
        if metrics.get(k) is not None
    }
