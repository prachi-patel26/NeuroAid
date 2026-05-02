"""
NeuroAid — Behavioral Encoder

Architecture (from NeuroAid_Architecture.md Section 5):

    Input Features:
      - Keystroke dynamics: hold time (HT), flight time (FT), inter-key interval (IKI)
      - Tap timing: mean, variance, coefficient of variation
      - Reaction times: simple RT, choice RT
      - Clock drawing test (CDT): spatial scores (optional, future)
      - Digit span: forward + backward scores

    Processing pipeline:
        Raw behavioral features (B, n_features)
            ↓
        Feature normalization (Z-score, fit on train only)
            ↓
        3-layer MLP with dropout (128 → 64 → 128)
            ↓
        Behavioral embedding (B, 128)

    Cognitive task-specific enrichment:
        CDT spatial features → CNN (optional, deferred)
        Digit span features → Attention-based scoring

Output: 128-dim behavioral feature vector for fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class BehavioralEncoder(nn.Module):
    """
    MLP-based Behavioral Encoder for digital biomarkers.

    Processes keystroke dynamics, reaction times, tap timing, and
    other behavioral features into a fixed-size embedding.

    The architecture is intentionally simpler than vision/audio because:
    1. Behavioral features are already hand-crafted (not raw signals)
    2. The feature space is much smaller (~20-50 features)
    3. Overfitting risk is higher due to smaller sample sizes
    """

    def __init__(
        self,
        input_dim: int = 20,
        hidden_dim: int = 128,
        output_dim: int = 128,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.encoder = nn.Sequential(
            # Layer 1: input → hidden/2 (simplified per research recommendation)
            nn.Linear(input_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),

            # Layer 2: hidden/2 → output
            nn.Linear(hidden_dim // 2, output_dim),
            nn.LayerNorm(output_dim),
        )

        self.classifier = None

    def add_classifier(self, num_classes: int):
        """Add a classification head for standalone training."""
        self.classifier = nn.Sequential(
            nn.Linear(self.output_dim, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            features: Behavioral features (B, input_dim).

        Returns:
            Dictionary with 'embedding' and optionally 'logits'.
        """
        embedding = self.encoder(features)

        result = {"embedding": embedding}

        if self.classifier is not None:
            result["logits"] = self.classifier(embedding)

        return result


class DigitSpanAttention(nn.Module):
    """
    Attention-based digit span scoring module.

    Digit span forward (DSF) and backward (DSB) scores are strong
    predictors of cognitive decline. This module learns attention
    weights over sequential digit responses.

    Input:  Sequence of digit responses (B, max_seq, features)
    Output: Attended score (B, output_dim)
    """

    def __init__(self, input_dim: int = 4, hidden_dim: int = 32, output_dim: int = 16):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=2,
            batch_first=True,
        )

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, digit_responses: torch.Tensor) -> torch.Tensor:
        """
        Args:
            digit_responses: (B, seq_len, features) — features include:
                - digit presented, digit recalled, correct (0/1), reaction time

        Returns:
            Attended digit span representation (B, output_dim).
        """
        x = self.input_proj(digit_responses)
        attended, _ = self.attention(x, x, x)
        pooled = attended.mean(dim=1)
        return self.output_proj(pooled)


class EnrichedBehavioralEncoder(nn.Module):
    """
    Enhanced Behavioral Encoder that combines:
    1. Standard behavioral features (keystroke, RT, tap)
    2. Digit span attention features
    3. Optional CDT spatial features (future)

    Produces a richer embedding when multiple behavioral tasks are available.
    """

    def __init__(
        self,
        standard_dim: int = 20,
        digit_span_dim: int = 16,
        output_dim: int = 128,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.output_dim = output_dim

        # Standard behavioral MLP
        self.standard_encoder = BehavioralEncoder(
            input_dim=standard_dim,
            hidden_dim=128,
            output_dim=output_dim - digit_span_dim,
            dropout=dropout,
        )

        # Digit span attention
        self.digit_span = DigitSpanAttention(
            input_dim=4,
            hidden_dim=32,
            output_dim=digit_span_dim,
        )

        # Final fusion
        self.fusion = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        self.classifier = None

    def add_classifier(self, num_classes: int):
        """Add classification head."""
        self.classifier = nn.Sequential(
            nn.Linear(self.output_dim, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        behavioral_features: torch.Tensor,
        digit_span_responses: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            behavioral_features: Standard features (B, standard_dim).
            digit_span_responses: Optional digit span (B, seq_len, 4).

        Returns:
            Dictionary with 'embedding' and optionally 'logits'.
        """
        std_result = self.standard_encoder(behavioral_features)
        std_embedding = std_result["embedding"]

        if digit_span_responses is not None:
            ds_embedding = self.digit_span(digit_span_responses)
            combined = torch.cat([std_embedding, ds_embedding], dim=-1)
        else:
            # Pad with zeros if digit span not available
            ds_padding = torch.zeros(
                std_embedding.size(0),
                self.output_dim - std_embedding.size(1),
                device=std_embedding.device,
            )
            combined = torch.cat([std_embedding, ds_padding], dim=-1)

        embedding = self.fusion(combined)
        result = {"embedding": embedding}

        if self.classifier is not None:
            result["logits"] = self.classifier(embedding)

        return result
