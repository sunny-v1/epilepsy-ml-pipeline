"""Evaluation metrics for clinical ML classification and clustering."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)


def classification_summary(
    y_true: Any,
    y_pred: Any,
    y_proba: np.ndarray | None = None,
    target_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive classification metrics (weighted, macro, MCC, Kappa, ROC-AUC)."""
    summary: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "report": classification_report(
            y_true, y_pred, target_names=target_names, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }

    n_classes = len(np.unique(y_true))
    if y_proba is not None:
        try:
            if n_classes == 2:
                summary["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
            elif n_classes > 2:
                summary["roc_auc"] = float(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
                )
        except ValueError:
            pass

    return summary


def binary_classification_summary(
    y_true: Any,
    y_pred: Any,
    y_proba: np.ndarray | None = None,
    target_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Extend `classification_summary` with medical metrics (sensitivity, specificity, PPV, NPV)."""
    summary = classification_summary(y_true, y_pred, y_proba, target_names)
    cm = summary["confusion_matrix"]
    if cm.shape != (2, 2):
        raise ValueError(f"Expected 2x2 binary confusion matrix, got shape {cm.shape}.")

    tn, fp, fn, tp = cm.ravel()
    summary.update(
        {
            "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
            "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
            "ppv": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
            "npv": float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0,
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
        }
    )
    return summary


def clustering_summary(X: Any, labels: Any) -> dict[str, Any]:
    """Compute silhouette score and cluster sizes."""
    return {
        "silhouette_score": float(silhouette_score(X, labels)),
        "cluster_counts": {int(k): int(v) for k, v in Counter(labels).items()},
    }


def bootstrap_confidence_interval(
    y_true: Any,
    y_pred: Any,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 500,
    alpha: float = 0.05,
    random_state: int = 42,
) -> tuple[float, float]:
    """Estimate a two-sided `(1 - alpha)` bootstrap confidence interval for `metric_fn`."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    n = len(y_true_arr)
    rng = np.random.default_rng(random_state)

    scores = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[i] = metric_fn(y_true_arr[idx], y_pred_arr[idx])

    lower = float(np.percentile(scores, 100.0 * (alpha / 2.0)))
    upper = float(np.percentile(scores, 100.0 * (1.0 - alpha / 2.0)))
    return lower, upper


def evaluate_model_performance(
    y_true: Any,
    y_pred: Any,
    y_proba: np.ndarray | None = None,
    name: str = "Model",
    target_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Print a formatted classification report and return the computed summary dict."""
    if len(np.unique(y_true)) == 2:
        summary = binary_classification_summary(y_true, y_pred, y_proba, target_names)
    else:
        summary = classification_summary(y_true, y_pred, y_proba, target_names)

    print(f"\n{'=' * 60}")
    print(f"Model: {name}")
    print(f"{'=' * 60}")
    print(f"Accuracy:  {summary['accuracy']:.4f}")
    print(f"F1-Score:  {summary['f1_score']:.4f}")
    print(f"Precision: {summary['precision']:.4f}")
    print(f"Recall:    {summary['recall']:.4f}")
    print(f"MCC:       {summary['mcc']:.4f}")

    if "sensitivity" in summary:
        print("\nMedical Metrics:")
        print(f"Sensitivity (TPR): {summary['sensitivity']:.4f}")
        print(f"Specificity (TNR): {summary['specificity']:.4f}")
        print(f"PPV:               {summary['ppv']:.4f}")
        print(f"NPV:               {summary['npv']:.4f}")

    if "roc_auc" in summary:
        print(f"ROC-AUC:   {summary['roc_auc']:.4f}")

    print(f"\n{summary['report']}")
    return summary
