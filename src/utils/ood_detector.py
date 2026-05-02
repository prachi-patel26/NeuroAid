"""
NeuroAid — Mahalanobis-based Out-of-Distribution Detector

Detects when input samples are outside the training distribution,
which is critical for clinical safety — the model should not make
confident predictions on data it hasn't learned to handle.

How it works:
  1. Collect fusion embeddings from training set
  2. Fit a multivariate Gaussian per class (PD vs HC)
  3. At inference: compute Mahalanobis distance to nearest class
  4. Flag samples that are far from any training cluster

OOD levels:
  - "in_distribution": distance < threshold_low → trust prediction
  - "ood_warning": threshold_low ≤ distance < threshold_high → caution
  - "ood_critical": distance ≥ threshold_high → do NOT trust prediction

Usage:
    # After training
    detector = MahalanobisOODDetector()
    detector.fit(train_embeddings, train_labels)

    # At inference
    result = detector.score(test_embedding)
    # result.level = "in_distribution" | "ood_warning" | "ood_critical"
"""

import torch
import numpy as np
from dataclasses import dataclass
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class OODResult:
    """Result of OOD detection for a single sample."""
    # Mahalanobis distance to nearest class centroid
    distance: float
    # OOD level: "in_distribution", "ood_warning", "ood_critical"
    level: str
    # Nearest class
    nearest_class: int
    # Distance to each class centroid
    class_distances: dict[int, float]
    # Whether to trust the model's prediction
    trust_prediction: bool


@dataclass
class OODBatchResult:
    """Result of OOD detection for a batch."""
    distances: np.ndarray
    levels: list[str]
    nearest_classes: np.ndarray
    trust_predictions: np.ndarray
    # Summary stats
    n_in_distribution: int
    n_warning: int
    n_critical: int


class MahalanobisOODDetector:
    """
    Mahalanobis distance-based OOD detector for fusion embeddings.

    Fits a class-conditional Gaussian on training fusion embeddings
    and computes Mahalanobis distance at inference to determine if
    a sample is in-distribution.

    The Mahalanobis distance accounts for feature correlations (unlike
    Euclidean distance), making it more robust for high-dimensional
    clinical embeddings.

    Args:
        percentile_low: Percentile of training distances for "in_distribution" threshold.
        percentile_high: Percentile for "ood_critical" threshold.
        regularization: Ridge regularization for covariance matrix inversion.
    """

    def __init__(
        self,
        percentile_low: float = 95.0,
        percentile_high: float = 99.0,
        regularization: float = 1e-5,
    ):
        self.percentile_low = percentile_low
        self.percentile_high = percentile_high
        self.regularization = regularization
        self.fitted = False

        # Fitted parameters
        self._class_means: dict[int, np.ndarray] = {}
        self._precision_matrix: Optional[np.ndarray] = None  # Shared precision (inverse covariance)
        self._threshold_low: float = 0.0
        self._threshold_high: float = 0.0
        self._train_distances: Optional[np.ndarray] = None
        self._embedding_dim: int = 0

    def fit(
        self,
        embeddings: torch.Tensor | np.ndarray,
        labels: torch.Tensor | np.ndarray,
    ) -> dict[str, float]:
        """
        Fit the OOD detector on training fusion embeddings.

        Args:
            embeddings: (N, D) fusion embeddings from training set.
            labels: (N,) integer class labels.

        Returns:
            Dictionary with fitted thresholds and class info.
        """
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy()

        self._embedding_dim = embeddings.shape[1]
        unique_classes = np.unique(labels)

        # Compute per-class means
        for c in unique_classes:
            mask = labels == c
            self._class_means[int(c)] = embeddings[mask].mean(axis=0)

        # Compute shared covariance matrix (tie across classes for stability)
        # This is the standard approach for Mahalanobis OOD (Lee et al., 2018)
        centered = np.zeros_like(embeddings)
        for c in unique_classes:
            mask = labels == c
            centered[mask] = embeddings[mask] - self._class_means[int(c)]

        covariance = np.cov(centered.T)

        # Add ridge regularization for numerical stability
        covariance += self.regularization * np.eye(self._embedding_dim)

        # Compute precision matrix (inverse of covariance)
        try:
            self._precision_matrix = np.linalg.inv(covariance)
        except np.linalg.LinAlgError:
            logger.warning(
                "  [OOD] Covariance matrix singular — using pseudo-inverse. "
                "This may indicate duplicate or zero-variance features."
            )
            self._precision_matrix = np.linalg.pinv(covariance)

        # Compute training distances for threshold calibration
        self._train_distances = self._compute_distances(embeddings)

        # Set thresholds from training distribution
        self._threshold_low = float(np.percentile(self._train_distances, self.percentile_low))
        self._threshold_high = float(np.percentile(self._train_distances, self.percentile_high))

        self.fitted = True

        info = {
            "embedding_dim": self._embedding_dim,
            "n_classes": len(unique_classes),
            "n_samples": len(embeddings),
            "threshold_low": self._threshold_low,
            "threshold_high": self._threshold_high,
            "mean_train_distance": float(self._train_distances.mean()),
            "std_train_distance": float(self._train_distances.std()),
        }

        logger.info(
            f"  [OOD] Fitted on {len(embeddings)} samples, "
            f"dim={self._embedding_dim}, "
            f"thresholds: low={self._threshold_low:.2f}, high={self._threshold_high:.2f}"
        )

        return info

    def _compute_distances(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute minimum Mahalanobis distance to any class centroid."""
        N = embeddings.shape[0]
        min_distances = np.full(N, np.inf)

        for class_idx, mean in self._class_means.items():
            diff = embeddings - mean  # (N, D)
            # Mahalanobis: sqrt((x - μ)ᵀ Σ⁻¹ (x - μ))
            left = diff @ self._precision_matrix  # (N, D)
            distances = np.sqrt(np.sum(left * diff, axis=1))  # (N,)
            min_distances = np.minimum(min_distances, distances)

        return min_distances

    def _compute_class_distances(self, embedding: np.ndarray) -> dict[int, float]:
        """Compute Mahalanobis distance to each class centroid."""
        distances = {}
        for class_idx, mean in self._class_means.items():
            diff = embedding - mean
            distance = float(np.sqrt(diff @ self._precision_matrix @ diff))
            distances[class_idx] = distance
        return distances

    def score(self, embedding: torch.Tensor | np.ndarray) -> OODResult:
        """
        Score a single embedding for OOD detection.

        Args:
            embedding: (D,) or (1, D) fusion embedding.

        Returns:
            OODResult with distance, level, and trust flag.
        """
        if not self.fitted:
            raise RuntimeError("OOD detector not fitted. Call fit() first.")

        if isinstance(embedding, torch.Tensor):
            embedding = embedding.detach().cpu().numpy()

        if embedding.ndim == 2:
            embedding = embedding.squeeze(0)

        class_distances = self._compute_class_distances(embedding)
        min_distance = min(class_distances.values())
        nearest_class = min(class_distances, key=class_distances.get)

        # Determine OOD level
        if min_distance < self._threshold_low:
            level = "in_distribution"
            trust = True
        elif min_distance < self._threshold_high:
            level = "ood_warning"
            trust = True  # Still somewhat trustworthy
        else:
            level = "ood_critical"
            trust = False  # Do NOT trust prediction

        return OODResult(
            distance=min_distance,
            level=level,
            nearest_class=nearest_class,
            class_distances=class_distances,
            trust_prediction=trust,
        )

    def score_batch(self, embeddings: torch.Tensor | np.ndarray) -> OODBatchResult:
        """
        Score a batch of embeddings.

        Args:
            embeddings: (B, D) fusion embeddings.

        Returns:
            OODBatchResult with per-sample OOD scores.
        """
        if not self.fitted:
            raise RuntimeError("OOD detector not fitted. Call fit() first.")

        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.detach().cpu().numpy()

        distances = self._compute_distances(embeddings)
        levels = []
        trust = np.ones(len(embeddings), dtype=bool)

        for i, d in enumerate(distances):
            if d < self._threshold_low:
                levels.append("in_distribution")
            elif d < self._threshold_high:
                levels.append("ood_warning")
            else:
                levels.append("ood_critical")
                trust[i] = False

        # Find nearest class for each sample
        nearest_classes = np.zeros(len(embeddings), dtype=int)
        for i in range(len(embeddings)):
            class_dists = self._compute_class_distances(embeddings[i])
            nearest_classes[i] = min(class_dists, key=class_dists.get)

        n_id = sum(1 for l in levels if l == "in_distribution")
        n_warn = sum(1 for l in levels if l == "ood_warning")
        n_crit = sum(1 for l in levels if l == "ood_critical")

        return OODBatchResult(
            distances=distances,
            levels=levels,
            nearest_classes=nearest_classes,
            trust_predictions=trust,
            n_in_distribution=n_id,
            n_warning=n_warn,
            n_critical=n_crit,
        )

    def save(self, path: str):
        """Save fitted detector state."""
        state = {
            "percentile_low": self.percentile_low,
            "percentile_high": self.percentile_high,
            "regularization": self.regularization,
            "class_means": {k: v.tolist() for k, v in self._class_means.items()},
            "precision_matrix": self._precision_matrix.tolist() if self._precision_matrix is not None else None,
            "threshold_low": self._threshold_low,
            "threshold_high": self._threshold_high,
            "embedding_dim": self._embedding_dim,
            "fitted": self.fitted,
        }
        torch.save(state, path)

    @classmethod
    def load(cls, path: str) -> "MahalanobisOODDetector":
        """Load fitted detector."""
        state = torch.load(path, map_location="cpu", weights_only=False)
        detector = cls(
            percentile_low=state["percentile_low"],
            percentile_high=state["percentile_high"],
            regularization=state["regularization"],
        )
        detector._class_means = {
            int(k): np.array(v) for k, v in state["class_means"].items()
        }
        detector._precision_matrix = np.array(state["precision_matrix"]) if state["precision_matrix"] is not None else None
        detector._threshold_low = state["threshold_low"]
        detector._threshold_high = state["threshold_high"]
        detector._embedding_dim = state["embedding_dim"]
        detector.fitted = state["fitted"]
        return detector
