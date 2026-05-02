"""
NeuroAid — Inductive Conformal Prediction

Provides statistically valid prediction sets with coverage guarantees.
Unlike MC Dropout uncertainty, conformal prediction gives formal guarantees:
  "With probability ≥ 1-α, the true label is in the prediction set."

Pipeline:
  1. Train model normally
  2. Collect logits on a held-out calibration set (NOT val/test)
  3. Compute non-conformity scores
  4. At inference: output prediction set + point estimate + defer flag

Usage:
    # After training
    cp = InductiveConformalPredictor(alpha=0.10)
    cp.calibrate(cal_logits, cal_labels)  # One-time calibration

    # At inference
    result = cp.predict(test_logits)
    # result.prediction_sets = [{0, 1}, {1}, {0}]
    # result.should_defer = [True, False, False]
"""

import torch
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ConformalResult:
    """Output of conformal prediction."""
    # Point predictions (argmax)
    point_predictions: np.ndarray
    # Prediction sets — each element is a set of plausible classes
    prediction_sets: list[set[int]]
    # Conformal p-values per class
    p_values: np.ndarray
    # Whether to defer to clinician (prediction set too large or uncertain)
    should_defer: np.ndarray
    # Set sizes (1 = confident, 2+ = ambiguous)
    set_sizes: np.ndarray
    # Coverage guarantee (1 - alpha)
    coverage_guarantee: float = 0.90
    # Calibration set size used
    n_calibration: int = 0


class InductiveConformalPredictor:
    """
    Inductive Conformal Predictor for multi-label clinical predictions.

    For each disorder head (PD, Depression, MCI), maintains separate
    calibration thresholds. Outputs prediction sets with formal coverage
    guarantees.

    For binary classification (each head), the prediction set is:
      - {0} = confident negative
      - {1} = confident positive
      - {0, 1} = ambiguous → defer to clinician
      - {} = impossible under valid calibration

    Args:
        alpha: Miscoverage rate. 0.10 = 90% coverage guarantee.
        defer_threshold: If prediction set size > 1, recommend deferral.
    """

    def __init__(self, alpha: float = 0.10, defer_threshold: int = 1):
        self.alpha = alpha
        self.defer_threshold = defer_threshold
        self.calibrated = False

        # Per-disorder calibration scores (nonconformity scores on cal set)
        self._cal_scores: dict[str, np.ndarray] = {}
        self._thresholds: dict[str, float] = {}
        self.n_calibration = 0

    def calibrate(
        self,
        cal_logits: dict[str, torch.Tensor],
        cal_labels: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        """
        Calibrate on a held-out calibration set.

        Args:
            cal_logits: {"parkinsons": (N,), "depression": (N,), "cognitive": (N,)}
                        Raw logits from calibration set.
            cal_labels: {"parkinsons": (N,), "depression": (N,), "cognitive": (N,)}
                        Binary labels (0 or 1).

        Returns:
            Dictionary of calibration thresholds per disorder.
        """
        thresholds = {}

        for disorder in cal_logits.keys():
            logits = cal_logits[disorder]
            labels = cal_labels[disorder]

            if isinstance(logits, torch.Tensor):
                logits = logits.detach().cpu().numpy()
            if isinstance(labels, torch.Tensor):
                labels = labels.detach().cpu().numpy()

            probs = _sigmoid(logits)

            # Non-conformity score: 1 - probability of the true class
            # For binary: if y=1, score = 1 - p; if y=0, score = p
            scores = np.where(labels == 1, 1.0 - probs, probs)

            self._cal_scores[disorder] = np.sort(scores)
            self.n_calibration = len(scores)

            # Quantile threshold (adjusted for finite sample)
            n = len(scores)
            q = np.ceil((n + 1) * (1 - self.alpha)) / n
            q = min(q, 1.0)
            threshold = np.quantile(scores, q)

            self._thresholds[disorder] = float(threshold)
            thresholds[disorder] = float(threshold)

        self.calibrated = True
        return thresholds

    def predict(
        self,
        logits: dict[str, torch.Tensor],
    ) -> dict[str, ConformalResult]:
        """
        Produce conformal prediction sets for each disorder.

        Args:
            logits: {"parkinsons": (B,), "depression": (B,), "cognitive": (B,)}

        Returns:
            Dictionary of ConformalResult per disorder.
        """
        if not self.calibrated:
            raise RuntimeError(
                "ConformalPredictor not calibrated. "
                "Call calibrate() with held-out data first."
            )

        results = {}

        for disorder in logits.keys():
            raw = logits[disorder]
            if isinstance(raw, torch.Tensor):
                raw = raw.detach().cpu().numpy()

            probs = _sigmoid(raw)
            threshold = self._thresholds[disorder]

            B = len(probs)
            prediction_sets = []
            set_sizes = np.zeros(B, dtype=int)
            should_defer = np.zeros(B, dtype=bool)
            p_values = np.zeros((B, 2))  # p-value for class 0 and class 1

            for i in range(B):
                p = probs[i]
                pred_set = set()

                # Non-conformity score if true class = 0
                score_0 = p
                # Non-conformity score if true class = 1
                score_1 = 1.0 - p

                # p-values: fraction of calibration scores >= this score
                # (higher p-value = more plausible)
                p_val_0 = np.mean(self._cal_scores[disorder] >= score_0)
                p_val_1 = np.mean(self._cal_scores[disorder] >= score_1)

                p_values[i, 0] = p_val_0
                p_values[i, 1] = p_val_1

                # Include class in prediction set if score <= threshold
                if score_0 <= threshold:
                    pred_set.add(0)
                if score_1 <= threshold:
                    pred_set.add(1)

                prediction_sets.append(pred_set)
                set_sizes[i] = len(pred_set)
                should_defer[i] = len(pred_set) > self.defer_threshold

            results[disorder] = ConformalResult(
                point_predictions=(probs >= 0.5).astype(int),
                prediction_sets=prediction_sets,
                p_values=p_values,
                should_defer=should_defer,
                set_sizes=set_sizes,
                coverage_guarantee=1 - self.alpha,
                n_calibration=self.n_calibration,
            )

        return results

    def get_summary(self, results: dict[str, ConformalResult]) -> dict:
        """Get a human-readable summary of conformal predictions."""
        summary = {}
        for disorder, result in results.items():
            n_confident = int(np.sum(result.set_sizes == 1))
            n_ambiguous = int(np.sum(result.set_sizes > 1))
            n_empty = int(np.sum(result.set_sizes == 0))
            n_defer = int(np.sum(result.should_defer))

            summary[disorder] = {
                "confident_predictions": n_confident,
                "ambiguous_predictions": n_ambiguous,
                "empty_sets": n_empty,
                "defer_to_clinician": n_defer,
                "threshold": self._thresholds.get(disorder, None),
                "coverage_guarantee": f"{(1 - self.alpha) * 100:.0f}%",
            }
        return summary

    def save(self, path: str):
        """Save calibration state."""
        state = {
            "alpha": self.alpha,
            "defer_threshold": self.defer_threshold,
            "thresholds": self._thresholds,
            "cal_scores": {k: v.tolist() for k, v in self._cal_scores.items()},
            "n_calibration": self.n_calibration,
            "calibrated": self.calibrated,
        }
        torch.save(state, path)

    @classmethod
    def load(cls, path: str) -> "InductiveConformalPredictor":
        """Load calibrated predictor."""
        state = torch.load(path, map_location="cpu", weights_only=False)
        predictor = cls(alpha=state["alpha"], defer_threshold=state["defer_threshold"])
        predictor._thresholds = state["thresholds"]
        predictor._cal_scores = {
            k: np.array(v) for k, v in state["cal_scores"].items()
        }
        predictor.n_calibration = state["n_calibration"]
        predictor.calibrated = state["calibrated"]
        return predictor


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-x)),
        np.exp(x) / (1.0 + np.exp(x)),
    )
