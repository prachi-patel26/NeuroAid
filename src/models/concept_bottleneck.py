"""
NeuroAid — Concept Bottleneck Layer

Implements concept bottleneck supervision for interpretable predictions.
Instead of opaque embeddings, the model predicts clinically meaningful
concepts (e.g., "masked facies", "speech rate") which then feed into
the final classifier.

This makes the model's reasoning transparent to clinicians:
  "PD risk is 78% because: masked_facies=0.82, prosody_flatness=0.71, tremor_score=0.65"

Architecture:
  Encoder embedding → Concept predictions (supervised) → Risk predictions

Based on: Koh et al., "Concept Bottleneck Models" (ICML 2020)
"""

import torch
import torch.nn as nn
from typing import Optional
from dataclasses import dataclass


@dataclass
class ConceptOutput:
    """Output from concept bottleneck layer."""
    # Concept activations (0-1 for each concept)
    concept_scores: dict[str, float]
    # Downstream risk predictions from concepts
    risk_predictions: dict[str, float]
    # Which concepts contributed most to each risk
    concept_attributions: dict[str, list[tuple[str, float]]]


# Clinically meaningful concepts per modality
VISION_CONCEPTS = [
    "masked_facies",       # Reduced facial expression (PD hallmark)
    "brow_lowerer",        # AU4: inner brow lowering
    "cheek_raiser",        # AU6: zygomaticus activation
    "lip_corner_puller",   # AU12: smile intensity
    "blink_rate",          # Reduced blink rate in PD
    "gaze_stability",      # Saccadic eye movement abnormalities
    "facial_asymmetry",    # Unilateral motor symptoms
]

AUDIO_CONCEPTS = [
    "prosody_flatness",    # Monotone speech (PD)
    "speech_rate",         # Bradykinesia in speech
    "jitter_severity",     # Pitch perturbation level
    "voice_quality",       # Overall voice clarity
    "pause_frequency",     # Abnormal pausing patterns
    "volume_variation",    # Hypophonia indicator
]

BEHAVIORAL_CONCEPTS = [
    "reaction_slowness",    # Psychomotor slowing
    "typing_irregularity",  # Keystroke timing variance
    "memory_span",          # Working memory capacity
    "attention_lapses",     # Sustained attention deficits
    "motor_planning",       # Movement planning ability
    "fatigue_indicator",    # Performance degradation over time
]


class ConceptBottleneckLayer(nn.Module):
    """
    Concept Bottleneck Layer for interpretable clinical predictions.

    Projects encoder embeddings into clinically meaningful concept
    activations, then uses those concepts (not raw embeddings) for
    risk prediction.

    Args:
        input_dim: Encoder embedding dimension.
        concept_names: List of concept names.
        n_disorders: Number of disorder outputs (default: 3 for PD/Dep/MCI).
        concept_supervision_weight: Weight for concept prediction loss.
    """

    def __init__(
        self,
        input_dim: int,
        concept_names: list[str],
        n_disorders: int = 3,
        concept_supervision_weight: float = 0.5,
    ):
        super().__init__()
        self.concept_names = concept_names
        self.n_concepts = len(concept_names)
        self.n_disorders = n_disorders
        self.concept_supervision_weight = concept_supervision_weight

        # Embedding → concept predictions
        self.concept_predictor = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(input_dim // 2, self.n_concepts),
            nn.Sigmoid(),  # Concepts are in [0, 1]
        )

        # Concept activations → risk predictions
        # This is the "bottleneck" — only concept scores, not raw embeddings, inform risks
        self.risk_predictor = nn.Linear(self.n_concepts, n_disorders)

        # Optional: residual connection from embedding (partial bottleneck)
        # Set to None for strict concept bottleneck
        self.residual_proj: Optional[nn.Linear] = None

    def enable_residual(self, input_dim: int):
        """Enable residual connection (partial concept bottleneck)."""
        self.residual_proj = nn.Linear(input_dim, self.n_disorders)

    def forward(
        self,
        embedding: torch.Tensor,
        concept_labels: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass through concept bottleneck.

        Args:
            embedding: (B, input_dim) encoder embedding.
            concept_labels: (B, n_concepts) optional supervision targets.

        Returns:
            Dict with concept scores, risk logits, and optional concept loss.
        """
        # Predict concepts
        concept_scores = self.concept_predictor(embedding)  # (B, n_concepts)

        # Predict risks from concepts ONLY (bottleneck)
        risk_logits = self.risk_predictor(concept_scores)  # (B, n_disorders)

        # Add residual if enabled (partial bottleneck)
        if self.residual_proj is not None:
            risk_logits = risk_logits + self.residual_proj(embedding)

        result = {
            "concept_scores": concept_scores,
            "risk_logits": risk_logits,
            "risk_probs": torch.sigmoid(risk_logits),
        }

        # Concept supervision loss
        if concept_labels is not None:
            concept_loss = nn.functional.binary_cross_entropy(
                concept_scores, concept_labels.float()
            )
            result["concept_loss"] = concept_loss * self.concept_supervision_weight

        return result

    def get_concept_output(self, embedding: torch.Tensor) -> ConceptOutput:
        """Get interpretable concept output for a single sample."""
        self.eval()
        with torch.no_grad():
            result = self.forward(embedding.unsqueeze(0))

        concepts = result["concept_scores"].squeeze(0)
        risks = result["risk_probs"].squeeze(0)

        # Build concept scores dict
        concept_scores = {
            name: float(concepts[i])
            for i, name in enumerate(self.concept_names)
        }

        # Risk predictions
        disorder_names = ["parkinsons", "depression", "cognitive"]
        risk_preds = {
            disorder_names[i]: float(risks[i])
            for i in range(min(len(disorder_names), self.n_disorders))
        }

        # Concept attributions: which concepts contribute to each risk
        risk_weights = self.risk_predictor.weight.detach()  # (n_disorders, n_concepts)
        attributions = {}
        for d_idx, d_name in enumerate(disorder_names[:self.n_disorders]):
            weighted = (risk_weights[d_idx] * concepts).abs()
            sorted_indices = weighted.argsort(descending=True)
            top_concepts = [
                (self.concept_names[i], float(weighted[i]))
                for i in sorted_indices[:5]
            ]
            attributions[d_name] = top_concepts

        return ConceptOutput(
            concept_scores=concept_scores,
            risk_predictions=risk_preds,
            concept_attributions=attributions,
        )


def create_vision_bottleneck(input_dim: int = 512) -> ConceptBottleneckLayer:
    """Create a concept bottleneck for the vision encoder."""
    return ConceptBottleneckLayer(input_dim=input_dim, concept_names=VISION_CONCEPTS)


def create_audio_bottleneck(input_dim: int = 768) -> ConceptBottleneckLayer:
    """Create a concept bottleneck for the audio encoder."""
    return ConceptBottleneckLayer(input_dim=input_dim, concept_names=AUDIO_CONCEPTS)


def create_behavioral_bottleneck(input_dim: int = 128) -> ConceptBottleneckLayer:
    """Create a concept bottleneck for the behavioral encoder."""
    return ConceptBottleneckLayer(input_dim=input_dim, concept_names=BEHAVIORAL_CONCEPTS)
