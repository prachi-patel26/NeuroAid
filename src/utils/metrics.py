"""
Evaluation metrics for NeuroAid.
Provides AUC, F1, calibration (ECE), and per-disorder reporting.
"""

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    balanced_accuracy_score,
)


def compute_binary_metrics(y_true: np.ndarray, y_pred_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """
    Compute comprehensive binary classification metrics.

    Args:
        y_true: Ground truth labels (0 or 1).
        y_pred_prob: Predicted probabilities (0.0–1.0).
        threshold: Classification threshold.

    Returns:
        Dictionary of metrics.
    """
    y_pred = (y_pred_prob >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "auc_roc": roc_auc_score(y_true, y_pred_prob) if len(np.unique(y_true)) > 1 else 0.0,
        "auc_pr": average_precision_score(y_true, y_pred_prob) if len(np.unique(y_true)) > 1 else 0.0,
    }

    # Specificity
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    metrics["sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return metrics


def expected_calibration_error(y_true: np.ndarray, y_pred_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute Expected Calibration Error (ECE).

    A perfectly calibrated model has ECE = 0.
    For clinical use, ECE < 0.05 is the target.

    Args:
        y_true: Ground truth labels.
        y_pred_prob: Predicted probabilities.
        n_bins: Number of bins for calibration.

    Returns:
        ECE value (float).
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (y_pred_prob >= bin_lower) & (y_pred_prob < bin_upper)
        n_in_bin = in_bin.sum()

        if n_in_bin == 0:
            continue

        avg_confidence = y_pred_prob[in_bin].mean()
        avg_accuracy = y_true[in_bin].mean()
        ece += (n_in_bin / len(y_true)) * abs(avg_accuracy - avg_confidence)

    return ece


def find_best_threshold_by_balanced_accuracy(
    y_true: np.ndarray,
    y_pred_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> tuple[float, float]:
    """
    Find the probability threshold that maximizes balanced accuracy.

    Returns:
        (best_threshold, best_balanced_accuracy)
    """
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)

    best_threshold = 0.5
    best_balanced_acc = -1.0

    for threshold in thresholds:
        y_pred = (y_pred_prob >= threshold).astype(int)
        bal_acc = balanced_accuracy_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.0
        if bal_acc > best_balanced_acc:
            best_balanced_acc = bal_acc
            best_threshold = float(threshold)

    return best_threshold, float(best_balanced_acc)


def compute_all_disorder_metrics(
    y_true: dict[str, np.ndarray],
    y_pred: dict[str, np.ndarray],
    threshold: float = 0.5,
) -> dict:
    """
    Compute metrics for all three disorders.

    Args:
        y_true: Dict with keys 'parkinsons', 'depression', 'cognitive' → ground truth arrays.
        y_pred: Dict with keys 'parkinsons', 'depression', 'cognitive' → predicted probability arrays.
        threshold: Classification threshold.

    Returns:
        Nested dict of per-disorder metrics.
    """
    results = {}
    for disorder in ["parkinsons", "depression", "cognitive"]:
        if disorder in y_true and disorder in y_pred:
            results[disorder] = compute_binary_metrics(y_true[disorder], y_pred[disorder], threshold)
            results[disorder]["ece"] = expected_calibration_error(y_true[disorder], y_pred[disorder])

    return results
