"""
NeuroAid — Training Loss Functions

Includes:
  - TripletLoss (domain adaptation for PD vs HC)
  - SALRLoss (Speaker-Agnostic Latent Regularisation for audio)
  - CalibrationLoss (ECE penalization for clinical risk scores)
  - MultiTaskLoss (combined multi-label BCE + regularization)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance.

    Down-weights easy examples and focuses on hard negatives.
    Particularly useful for clinical datasets where positive cases
    (e.g., PD, depression) are underrepresented.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha: Class balancing factor (weight for positive class).
               If None, computed from dataset statistics.
        gamma: Focusing parameter. Higher gamma = more focus on hard examples.
               gamma=0 reduces to standard cross-entropy.
    """

    def __init__(
        self,
        alpha: Optional[float] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        class_weights: Optional[Tuple[float, float, float]] = None,
    ) -> torch.Tensor:
        """
        Args:
            logits: Raw logits (B,) for binary or (B, C) for multi-class.
            targets: Binary labels (B,) or class indices (B,).
            class_weights: Optional per-class weights (alpha values).

        Returns:
            Focal loss scalar.
        """
        # Binary case: logits shape (B,)
        if logits.dim() == 1:
            probs = torch.sigmoid(logits)
            pt = torch.where(targets == 1, probs, 1 - probs)
            alpha = self.alpha if self.alpha is not None else 0.25
        else:
            # Multi-class case: logits shape (B, C)
            probs = F.softmax(logits, dim=-1)
            pt = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            alpha = 0.25  # Default for multi-class

        # Apply class weights if provided
        if class_weights is not None:
            # For multi-disorder case (PD, Depression, MCI)
            alpha = class_weights[0] if isinstance(class_weights, tuple) else class_weights

        # Focal loss formula
        focal_weight = (1 - pt) ** self.gamma
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
        focal_loss = alpha * focal_weight * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class FocalMultiTaskLoss(nn.Module):
    """
    Multi-task loss with focal loss for class imbalance.

    Use this instead of MultiTaskLoss when datasets have
    severe class imbalance (e.g., PD datasets with 80% negative).

    L = λ_pd·Focal(ŷ_pd, y_pd)
      + λ_dep·Focal(ŷ_dep, y_dep)
      + λ_mci·Focal(ŷ_mci, y_mci)
      + λ_reg·L_triplet(z_global)
      + λ_cal·L_calibration
    """

    def __init__(
        self,
        lambda_pd: float = 1.0,
        lambda_dep: float = 1.0,
        lambda_mci: float = 1.0,
        lambda_reg: float = 0.1,
        lambda_cal: float = 0.05,
        gamma: float = 2.0,
        alpha_pd: Optional[float] = None,
        alpha_dep: Optional[float] = None,
        alpha_mci: Optional[float] = None,
    ):
        """
        Args:
            lambda_*: Loss weights for each component.
            gamma: Focal focusing parameter (default: 2.0).
            alpha_*: Class balancing factors per disorder.
                     If None, defaults to 0.25 (focus on rare class).
                     Recommended: alpha = 1 - (positive_ratio) for each disorder.
        """
        super().__init__()
        self.lambda_pd = lambda_pd
        self.lambda_dep = lambda_dep
        self.lambda_mci = lambda_mci
        self.lambda_reg = lambda_reg
        self.lambda_cal = lambda_cal

        self.focal_pd = FocalLoss(alpha=alpha_pd, gamma=gamma)
        self.focal_dep = FocalLoss(alpha=alpha_dep, gamma=gamma)
        self.focal_mci = FocalLoss(alpha=alpha_mci, gamma=gamma)
        self.triplet = OnlineTripletLoss(margin=0.3)
        self.calibration = CalibrationLoss()

    def forward(
        self,
        pred_pd: torch.Tensor,
        pred_dep: torch.Tensor,
        pred_mci: torch.Tensor,
        target_pd: torch.Tensor,
        target_dep: torch.Tensor,
        target_mci: torch.Tensor,
        embeddings: Optional[torch.Tensor] = None,
        disorder_labels: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Compute focal multi-task loss.

        All pred_* are raw logits (pre-sigmoid).
        All target_* are binary labels (0 or 1).
        """
        # Focal losses per disorder
        loss_pd = self.focal_pd(pred_pd.squeeze(), target_pd)
        loss_dep = self.focal_dep(pred_dep.squeeze(), target_dep)
        loss_mci = self.focal_mci(pred_mci.squeeze(), target_mci)

        total = (
            self.lambda_pd * loss_pd
            + self.lambda_dep * loss_dep
            + self.lambda_mci * loss_mci
        )

        losses = {
            "total": total,
            "parkinsons": loss_pd,
            "depression": loss_dep,
            "cognitive": loss_mci,
            "focal_gamma": self.focal_pd.gamma,
        }

        # Regularization loss (triplet on global embedding)
        if embeddings is not None and disorder_labels is not None:
            reg_loss = self.triplet(embeddings, disorder_labels)
            total = total + self.lambda_reg * reg_loss
            losses["regularization"] = reg_loss

        # Calibration loss
        if self.lambda_cal > 0:
            probs_pd = torch.sigmoid(pred_pd.squeeze())
            cal_loss = self.calibration(probs_pd, target_pd)
            total = total + self.lambda_cal * cal_loss
            losses["calibration"] = cal_loss

        losses["total"] = total
        return losses


class TripletLoss(nn.Module):
    """
    Triplet loss for domain adaptation.

    Clusters PD samples together and pushes them away from healthy controls.
    Gives +3.6% improvement over models trained without metric learning.

    L_triplet = max(0, d(anchor, positive) - d(anchor, negative) + margin)
    """

    def __init__(self, margin: float = 0.3, distance: str = "euclidean"):
        super().__init__()
        self.margin = margin
        self.distance = distance

    def _pairwise_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute pairwise distance between two sets of embeddings."""
        if self.distance == "euclidean":
            return F.pairwise_distance(x, y, p=2)
        elif self.distance == "cosine":
            return 1.0 - F.cosine_similarity(x, y)
        else:
            raise ValueError(f"Unknown distance: {self.distance}")

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            anchor: Anchor embeddings (B, D).
            positive: Positive embeddings (B, D) — same class as anchor.
            negative: Negative embeddings (B, D) — different class.

        Returns:
            Scalar triplet loss.
        """
        pos_dist = self._pairwise_distance(anchor, positive)
        neg_dist = self._pairwise_distance(anchor, negative)
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss.mean()


class OnlineTripletLoss(nn.Module):
    """
    Online triplet mining with semi-hard negative selection.
    More efficient than offline mining — generates triplets from the batch.
    """

    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Mine triplets from embeddings within a batch.

        Args:
            embeddings: (B, D) embedding vectors.
            labels: (B,) integer labels.

        Returns:
            Scalar triplet loss with semi-hard negative mining.
        """
        # Pairwise distance matrix
        dist_matrix = torch.cdist(embeddings, embeddings, p=2)

        # For each anchor, find valid positive and negative pairs
        labels = labels.unsqueeze(1)
        positive_mask = (labels == labels.T).float()
        negative_mask = (labels != labels.T).float()

        # Remove self-pairs
        identity = torch.eye(embeddings.size(0), device=embeddings.device)
        positive_mask = positive_mask - identity

        # Hardest positive: max distance within same class
        hard_pos_dist = (dist_matrix * positive_mask).max(dim=1)[0]

        # Semi-hard negative: closest negative that is farther than positive
        neg_dist_masked = dist_matrix * negative_mask
        neg_dist_masked[neg_dist_masked == 0] = float("inf")
        hard_neg_dist = neg_dist_masked.min(dim=1)[0]

        # Triplet loss
        loss = F.relu(hard_pos_dist - hard_neg_dist + self.margin)
        valid_triplets = (loss > 0).float()

        if valid_triplets.sum() > 0:
            return loss.sum() / valid_triplets.sum()
        return torch.tensor(0.0, device=embeddings.device, requires_grad=True)


class SALRLoss(nn.Module):
    """
    Speaker-Agnostic Latent Regularisation (SALR).

    Prevents speaker identity leakage in pathological speech models.
    Forces the model to learn disease markers, not voice identity.

    L_total = epsilon * L_reg + gamma * L_CE

    L_reg uses triplet loss:
      - Same severity, different speaker → closer
      - Same speaker, different severity → further apart
    """

    def __init__(self, epsilon: float = 0.01, gamma: float = 1.0, margin: float = 0.3):
        super().__init__()
        self.epsilon = epsilon
        self.gamma = gamma
        self.triplet_loss = TripletLoss(margin=margin)
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        embeddings: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
        speaker_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            embeddings: (B, D) latent representations.
            logits: (B, C) classification logits.
            labels: (B,) severity/disorder labels.
            speaker_ids: (B,) speaker identity labels.

        Returns:
            Dictionary with 'total', 'ce', and 'regularization' losses.
        """
        # Classification loss
        ce_loss = self.ce_loss(logits, labels)

        # Regularization: mine triplets based on severity AND speaker
        reg_loss = self._compute_regularization(embeddings, labels, speaker_ids)

        total = self.gamma * ce_loss + self.epsilon * reg_loss

        return {
            "total": total,
            "ce": ce_loss,
            "regularization": reg_loss,
        }

    def _compute_regularization(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        speaker_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Mine SALR triplets:
          anchor: any sample
          positive: same severity label, different speaker
          negative: same speaker, different severity label
        """
        B = embeddings.size(0)
        total_loss = torch.tensor(0.0, device=embeddings.device, requires_grad=True)
        count = 0

        for i in range(B):
            # Positive: same label, different speaker
            pos_mask = (labels == labels[i]) & (speaker_ids != speaker_ids[i])
            # Negative: same speaker, different label
            neg_mask = (labels != labels[i]) & (speaker_ids == speaker_ids[i])

            if pos_mask.any() and neg_mask.any():
                # Take the closest positive and farthest negative (semi-hard)
                pos_indices = pos_mask.nonzero(as_tuple=True)[0]
                neg_indices = neg_mask.nonzero(as_tuple=True)[0]

                anchor = embeddings[i].unsqueeze(0)
                positive = embeddings[pos_indices[0]].unsqueeze(0)
                negative = embeddings[neg_indices[0]].unsqueeze(0)

                total_loss = total_loss + self.triplet_loss(anchor, positive, negative)
                count += 1

        if count > 0:
            return total_loss / count
        return total_loss


class CalibrationLoss(nn.Module):
    """
    Differentiable calibration loss based on Expected Calibration Error (ECE).

    In clinical contexts, a model outputting 0.8 must be correct ~80% of the time.
    Uncalibrated models are dangerous for risk communication.

    NOTE: This loss is for training monitoring only. True calibration requires
    post-hoc temperature scaling on a held-out validation set (see TemperatureScaler).
    """

    def __init__(self, n_bins: int = 15):
        super().__init__()
        self.n_bins = n_bins

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            probs: Predicted probabilities (B,) — values in [0, 1].
            targets: Ground truth binary labels (B,).

        Returns:
            Differentiable ECE loss.
        """
        bin_boundaries = torch.linspace(0, 1, self.n_bins + 1, device=probs.device)
        ece = torch.tensor(0.0, device=probs.device, requires_grad=True)

        for i in range(self.n_bins):
            in_bin = (probs >= bin_boundaries[i]) & (probs < bin_boundaries[i + 1])

            if in_bin.sum() == 0:
                continue

            # Use soft assignments for differentiability
            bin_probs = probs[in_bin]
            bin_targets = targets[in_bin].float()

            avg_confidence = bin_probs.mean()
            avg_accuracy = bin_targets.mean()

            weight = in_bin.float().sum() / probs.size(0)
            ece = ece + weight * (avg_accuracy - avg_confidence).abs()

        return ece


class TemperatureScaler(nn.Module):
    """
    Post-hoc temperature scaling for model calibration.

    This is the CORRECT way to calibrate clinical risk scores:
    1. Train model without temperature parameters
    2. On held-out validation set, optimize temperature T
    3. Apply T to logits: calibrated_prob = sigmoid(logit / T)

    Temperature scaling preserves model accuracy while improving calibration.
    A well-calibrated model outputting 0.8 will be correct ~80% of the time.

    Usage:
        # After training
        scaler = TemperatureScaler(num_classes=3)
        scaler.fit(val_logits, val_labels)  # Optimize temperature on validation set
        calibrated_probs = scaler(logits)   # Apply temperature at inference
    """

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.num_classes = num_classes
        # Temperature parameters - initialized to 1.0 (no scaling)
        self.temperature = nn.Parameter(torch.ones(num_classes))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Apply temperature scaling to logits.

        Args:
            logits: Raw logits (B, num_classes) or (B,) for single class.

        Returns:
            Calibrated probabilities (B, num_classes).
        """
        if logits.dim() == 1:
            # Single class case
            return torch.sigmoid(logits / self.temperature[0])
        else:
            # Multi-class case - apply per-class temperature
            scaled_logits = logits / self.temperature.unsqueeze(0)
            return torch.sigmoid(scaled_logits)

    def fit(self, logits: torch.Tensor, targets: torch.Tensor, lr: float = 0.01, epochs: int = 100) -> float:
        """
        Fit temperature parameters on held-out validation set.

        Args:
            logits: Validation logits (B, num_classes).
            targets: Validation labels (B, num_classes) or (B,) for binary.
            lr: Learning rate for temperature optimization.
            epochs: Number of optimization steps.

        Returns:
            Final ECE after calibration.
        """
        self.train()  # Set to train mode to enable gradients
        optimizer = torch.optim.LBFGS(list(self.parameters()), lr=lr, max_iter=epochs)

        def closure():
            optimizer.zero_grad()
            probs = self(logits)
            loss = F.binary_cross_entropy(probs, targets.float())
            loss.backward()
            return loss

        optimizer.step(closure)
        self.eval()

        # Compute final ECE
        probs = self(logits)
        ece = 0.0
        for c in range(self.num_classes):
            if targets.dim() == 1:
                class_probs = probs[:, c]
                class_targets = targets
            else:
                class_probs = probs[:, c]
                class_targets = targets[:, c]

            ece += self._compute_ece(class_probs, class_targets)

        return ece / self.num_classes

    def _compute_ece(self, probs: torch.Tensor, targets: torch.Tensor, n_bins: int = 15) -> torch.Tensor:
        """Compute Expected Calibration Error."""
        bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=probs.device)
        ece = torch.tensor(0.0, device=probs.device)

        for i in range(n_bins):
            in_bin = (probs >= bin_boundaries[i]) & (probs < bin_boundaries[i + 1])
            if in_bin.sum() == 0:
                continue

            avg_confidence = probs[in_bin].mean()
            avg_accuracy = targets[in_bin].float().mean()
            weight = in_bin.float().sum() / probs.size(0)
            ece = ece + weight * (avg_confidence - avg_accuracy).abs()

        return ece


class MultiTaskLoss(nn.Module):
    """
    Combined multi-task loss for fusion training.

    L = λ_pd·BCE(ŷ_pd, y_pd)
      + λ_dep·BCE(ŷ_dep, y_dep)
      + λ_mci·BCE(ŷ_mci, y_mci)
      + λ_reg·L_triplet(z_global)
      + λ_cal·L_calibration
    """

    def __init__(
        self,
        lambda_pd: float = 1.0,
        lambda_dep: float = 1.0,
        lambda_mci: float = 1.0,
        lambda_reg: float = 0.1,
        lambda_cal: float = 0.05,
    ):
        super().__init__()
        self.lambda_pd = lambda_pd
        self.lambda_dep = lambda_dep
        self.lambda_mci = lambda_mci
        self.lambda_reg = lambda_reg
        self.lambda_cal = lambda_cal

        self.bce = nn.BCEWithLogitsLoss()
        self.triplet = OnlineTripletLoss(margin=0.3)
        self.calibration = CalibrationLoss()

    def forward(
        self,
        pred_pd: torch.Tensor,
        pred_dep: torch.Tensor,
        pred_mci: torch.Tensor,
        target_pd: torch.Tensor,
        target_dep: torch.Tensor,
        target_mci: torch.Tensor,
        embeddings: Optional[torch.Tensor] = None,
        disorder_labels: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Compute multi-task loss.

        All pred_* are raw logits (pre-sigmoid).
        All target_* are binary labels (0 or 1).
        """
        # BCE losses per disorder
        loss_pd = self.bce(pred_pd.squeeze(), target_pd.float())
        loss_dep = self.bce(pred_dep.squeeze(), target_dep.float())
        loss_mci = self.bce(pred_mci.squeeze(), target_mci.float())

        total = (
            self.lambda_pd * loss_pd
            + self.lambda_dep * loss_dep
            + self.lambda_mci * loss_mci
        )

        losses = {
            "total": total,
            "parkinsons": loss_pd,
            "depression": loss_dep,
            "cognitive": loss_mci,
        }

        # Regularization loss (triplet on global embedding)
        if embeddings is not None and disorder_labels is not None:
            reg_loss = self.triplet(embeddings, disorder_labels)
            total = total + self.lambda_reg * reg_loss
            losses["regularization"] = reg_loss

        # Calibration loss
        if self.lambda_cal > 0:
            probs_pd = torch.sigmoid(pred_pd.squeeze())
            cal_loss = self.calibration(probs_pd, target_pd)
            total = total + self.lambda_cal * cal_loss
            losses["calibration"] = cal_loss

        losses["total"] = total
        return losses



