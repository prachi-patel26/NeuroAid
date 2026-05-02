"""
NeuroAid — Domain Adversarial Training

Implements gradient reversal for domain-invariant feature learning.
Forces the audio encoder to learn disease markers rather than
device/language/recording-condition artifacts.

Based on: Ganin & Lempitsky, "Domain-Adversarial Training of Neural Networks" (2016)

Architecture:
  Audio Encoder → [features] → Disease Classifier (normal gradient)
                             → Domain Discriminator (reversed gradient)

The gradient reversal layer flips the sign during backpropagation:
  forward: identity
  backward: multiply gradient by -λ

This pushes the encoder to produce features that are INFORMATIVE for
disease classification but UNINFORMATIVE for domain classification.

Domains can be: recording device, language, clinical site, etc.

Usage:
    grl = GradientReversalLayer(lambda_=0.1)
    domain_head = DomainDiscriminator(input_dim=768, n_domains=3)

    features = audio_encoder(waveform)
    reversed_features = grl(features)
    domain_pred = domain_head(reversed_features)
    domain_loss = F.cross_entropy(domain_pred, domain_labels)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from typing import Optional


class GradientReversalFunction(Function):
    """
    Gradient Reversal Layer (GRL).

    Forward: identity (passes features through unchanged)
    Backward: multiplies gradient by -lambda (reverses gradient direction)
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    Wrapper around GradientReversalFunction for use in nn.Sequential.

    Args:
        lambda_: Gradient reversal strength. Higher = stronger domain invariance.
                 Typically annealed from 0 → 1 during training.
    """

    def __init__(self, lambda_: float = 1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.lambda_)

    def set_lambda(self, lambda_: float):
        """Update reversal strength (for annealing)."""
        self.lambda_ = lambda_


class DomainDiscriminator(nn.Module):
    """
    Domain discriminator head for adversarial training.

    Classifies embeddings into domain categories (device, language, site).
    Connected via GRL so that gradients push the encoder to be domain-invariant.

    Args:
        input_dim: Embedding dimension from encoder.
        hidden_dim: Hidden layer dimension.
        n_domains: Number of domain categories.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 256,
        n_domains: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.grl = GradientReversalLayer(lambda_=1.0)

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, n_domains),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, input_dim) encoder embeddings.

        Returns:
            (B, n_domains) domain logits.
        """
        reversed_features = self.grl(features)
        return self.classifier(reversed_features)

    def set_lambda(self, lambda_: float):
        """Update GRL strength for lambda annealing."""
        self.grl.set_lambda(lambda_)


class DomainAdversarialLoss(nn.Module):
    """
    Combined loss for domain adversarial training.

    L_total = L_task + λ_domain * L_domain

    Where L_domain uses gradient reversal, so the encoder is trained to:
      - MINIMIZE task loss (maximize disease classification accuracy)
      - MAXIMIZE domain loss (minimize domain classification accuracy)

    Args:
        lambda_domain: Weight for domain adversarial loss.
        n_domains: Number of domain categories.
        input_dim: Embedding dimension.
    """

    def __init__(
        self,
        lambda_domain: float = 0.1,
        n_domains: int = 2,
        input_dim: int = 768,
    ):
        super().__init__()
        self.lambda_domain = lambda_domain
        self.domain_disc = DomainDiscriminator(
            input_dim=input_dim,
            n_domains=n_domains,
        )
        self.domain_criterion = nn.CrossEntropyLoss()

    def forward(
        self,
        embeddings: torch.Tensor,
        domain_labels: torch.Tensor,
        task_loss: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Compute combined task + adversarial loss.

        Args:
            embeddings: (B, D) encoder features.
            domain_labels: (B,) integer domain labels.
            task_loss: Scalar task loss (already computed).

        Returns:
            Dict with total loss, task loss, and domain loss.
        """
        domain_logits = self.domain_disc(embeddings)
        domain_loss = self.domain_criterion(domain_logits, domain_labels)

        total_loss = task_loss + self.lambda_domain * domain_loss

        # Domain accuracy (for monitoring — should DECREASE with good adversarial training)
        domain_preds = domain_logits.argmax(dim=-1)
        domain_acc = (domain_preds == domain_labels).float().mean()

        return {
            "total": total_loss,
            "task": task_loss,
            "domain": domain_loss,
            "domain_accuracy": domain_acc,
        }

    def set_lambda(self, lambda_: float):
        """Update GRL lambda (for annealing schedule)."""
        self.domain_disc.set_lambda(lambda_)


def lambda_schedule(epoch: int, max_epochs: int, gamma: float = 10.0) -> float:
    """
    Annealing schedule for GRL lambda (Ganin et al., 2016).

    Gradually increases lambda from 0 to 1 during training.
    This prevents the domain discriminator from destabilizing
    early training when the encoder hasn't learned useful features yet.

    Args:
        epoch: Current epoch.
        max_epochs: Total number of epochs.
        gamma: Steepness of the sigmoid schedule.

    Returns:
        Lambda value in [0, 1].
    """
    p = epoch / max_epochs
    return float(2.0 / (1.0 + __import__("math").exp(-gamma * p)) - 1.0)
