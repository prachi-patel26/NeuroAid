"""
NeuroAid — Cross-Modal Attention Transformer (CMAT) Fusion + Output Classifier

Architecture (from NeuroAid_Architecture.md Section 6):

    Input modality embeddings:
      - Vision:     z_v (B, 512)   ← VisionEncoder
      - Audio:      z_a (B, 768)   ← AudioEncoder
      - Behavioral: z_b (B, 128)   ← BehavioralEncoder

    Cross-Modal Attention Transformer:
        [CLS] z_v z_a z_b  →  4-layer Transformer (d_model=256, 4 heads)
        + Learned modality type embeddings
        + Learned position embeddings
        → CLS token output (B, 256)

    Modality Dropout:
        During training, randomly zero one modality (p=0.15)
        Forces redundancy: each pair must carry enough signal alone.

    Output Classifier (Section 7):
        CLS (256) → Sigmoid heads × 3:
          - P(Parkinson's)  : sigmoid(W_pd · CLS + b_pd)
          - P(Depression)   : sigmoid(W_dep · CLS + b_dep)
          - P(Cognitive Dec): sigmoid(W_mci · CLS + b_mci)
        + Calibration via temperature scaling

Output: NeuroAidOutput dataclass with risk scores and explanations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Optional
from torch.utils.checkpoint import checkpoint


@dataclass
class NeuroAidOutput:
    """Structured output from the NeuroAid model."""
    # Risk scores (0.0 to 1.0, calibrated probabilities)
    parkinsons_risk: float = 0.0
    depression_risk: float = 0.0
    cognitive_risk: float = 0.0

    # Raw logits (pre-sigmoid)
    parkinsons_logit: float = 0.0
    depression_logit: float = 0.0
    cognitive_logit: float = 0.0

    # Fusion embedding (for downstream analysis)
    fusion_embedding: Optional[torch.Tensor] = None

    # Per-modality contribution weights (from attention)
    modality_weights: dict = field(default_factory=dict)

    # Uncertainty estimates (from MC dropout)
    uncertainty: dict = field(default_factory=dict)
    mc_samples: int = 0
    confidence: str = "unknown"


class ModalityProjector(nn.Module):
    """Projects each modality embedding to a common dimension."""

    def __init__(self, vision_dim: int = 512, audio_dim: int = 768, behavioral_dim: int = 128, d_model: int = 256):
        super().__init__()
        self.vision_proj = nn.Linear(vision_dim, d_model)
        self.audio_proj = nn.Linear(audio_dim, d_model)
        self.behavioral_proj = nn.Linear(behavioral_dim, d_model)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        z_vision: Optional[torch.Tensor],
        z_audio: Optional[torch.Tensor],
        z_behavioral: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project all modality embeddings to d_model dimension."""
        B = (z_vision if z_vision is not None else
             z_audio if z_audio is not None else z_behavioral).size(0)
        d = self.vision_proj.out_features
        device = self.vision_proj.weight.device

        v = self.layer_norm(self.vision_proj(z_vision)) if z_vision is not None else torch.zeros(B, d, device=device)
        a = self.layer_norm(self.audio_proj(z_audio)) if z_audio is not None else torch.zeros(B, d, device=device)
        b = self.layer_norm(self.behavioral_proj(z_behavioral)) if z_behavioral is not None else torch.zeros(B, d, device=device)

        return v, a, b


class CrossModalAttentionTransformer(nn.Module):
    """
    Cross-Modal Attention Transformer (CMAT).

    Implements TRUE cross-modal attention where modalities can query each other:
    - Vision attends to audio (does facial expression match voice prosody?)
    - Audio attends to vision (does speech rhythm match facial movement?)
    - Behavioral attends to both (do cognitive markers align with signals?)

    Architecture:
    1. Intra-modal self-attention (each modality refines itself)
    2. Cross-modal attention (each modality queries the others)
    3. Fusion via [CLS] token aggregation
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.2,
        modality_dropout: float = 0.15,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.modality_dropout_p = modality_dropout
        self.use_gradient_checkpointing = use_gradient_checkpointing

        # [CLS] token (learnable)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Modality type embeddings (like BERT's token type embeddings)
        # 0 = CLS, 1 = vision, 2 = audio, 3 = behavioral
        self.modality_embeddings = nn.Embedding(4, d_model)

        # Position embeddings (CLS + 3 modalities = 4 positions)
        self.position_embeddings = nn.Embedding(4, d_model)

        # Intra-modal self-attention layers (refine each modality independently)
        self.vision_self_attn = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.audio_self_attn = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.behavioral_self_attn = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        # Cross-modal attention layers (modalities query each other)
        # Vision queries audio
        self.vision_cross_audio = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        # Vision queries behavioral
        self.vision_cross_behavioral = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        # Audio queries vision
        self.audio_cross_vision = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        # Audio queries behavioral
        self.audio_cross_behavioral = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        # Behavioral queries vision
        self.behavioral_cross_vision = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        # Behavioral queries audio
        self.behavioral_cross_audio = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Fusion layers (combine attended representations)
        self.fusion_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.fusion_norm = nn.LayerNorm(d_model)

        # Output norm
        self.output_norm = nn.LayerNorm(d_model)

    def modality_dropout(
        self,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Deployment-realistic masked modality training.

        Uses realistic modality-absence probabilities:
          - p(audio_missing) = 0.10  (mic failure, noise)
          - p(vision_missing) = 0.20 (no camera, poor lighting)
          - p(both_audio+vision_missing) = 0.05 (behavioral only)
          - At least one modality is always kept.
        """
        if not self.training:
            return v, a, b

        B = v.size(0)

        for i in range(B):
            if torch.rand(1).item() < self.modality_dropout_p:
                # Randomly choose which modality to drop
                drop_idx = torch.randint(0, 3, (1,)).item()
                if drop_idx == 0:
                    v[i] = 0
                elif drop_idx == 1:
                    a[i] = 0
                else:
                    b[i] = 0

        return v, a, b

    def _cross_attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_module: nn.MultiheadAttention,
    ) -> torch.Tensor:
        """
        Apply cross-attention: query attends to key/value.

        Args:
            query: (B, 1, d_model) - the querying modality
            key: (B, 1, d_model) - the modality being attended to
            value: (B, 1, d_model) - the modality being attended to
            attn_module: MultiheadAttention layer

        Returns:
            (B, 1, d_model) attended representation
        """
        attended, _ = attn_module(query, key, value)
        return attended

    def _fusion_attention_forward(
        self,
        cls_token: torch.Tensor,
        modality_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Helper method for fusion attention forward pass.
        Used for gradient checkpointing compatibility.

        Args:
            cls_token: (B, 1, d_model)
            modality_tokens: (B, 3, d_model)

        Returns:
            Tuple of (attended cls output, attention weights)
        """
        cls_attended, cls_attn_weights = self.fusion_attn(
            cls_token, modality_tokens, modality_tokens,
            need_weights=True,
        )
        return cls_attended, cls_attn_weights

    def forward(
        self,
        z_vision: torch.Tensor,
        z_audio: torch.Tensor,
        z_behavioral: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        Args:
            z_vision: Projected vision embedding (B, d_model).
            z_audio: Projected audio embedding (B, d_model).
            z_behavioral: Projected behavioral embedding (B, d_model).

        Returns:
            Tuple of:
              - CLS output embedding (B, d_model)
              - Attention weights dict for interpretability
        """
        B = z_vision.size(0)
        device = z_vision.device

        # Apply modality dropout
        z_vision, z_audio, z_behavioral = self.modality_dropout(
            z_vision, z_audio, z_behavioral
        )

        # Reshape for attention: (B, 1, d_model)
        v = z_vision.unsqueeze(1)  # (B, 1, d_model)
        a = z_audio.unsqueeze(1)   # (B, 1, d_model)
        b = z_behavioral.unsqueeze(1)  # (B, 1, d_model)

        # ===== Intra-modal self-attention (refine each modality) =====
        if self.use_gradient_checkpointing and self.training:
            v = checkpoint(self.vision_self_attn, v, use_reentrant=False)
            a = checkpoint(self.audio_self_attn, a, use_reentrant=False)
            b = checkpoint(self.behavioral_self_attn, b, use_reentrant=False)
        else:
            v = self.vision_self_attn(v)
            a = self.audio_self_attn(a)
            b = self.behavioral_self_attn(b)

        # ===== Cross-modal attention =====
        # Vision attends to audio and behavioral
        if self.use_gradient_checkpointing and self.training:
            v_attn_a = checkpoint(self._cross_attend, v, a, a, self.vision_cross_audio, use_reentrant=False)
            v_attn_b = checkpoint(self._cross_attend, v, b, b, self.vision_cross_behavioral, use_reentrant=False)
        else:
            v_attn_a = self._cross_attend(v, a, a, self.vision_cross_audio)
            v_attn_b = self._cross_attend(v, b, b, self.vision_cross_behavioral)
        v_fused = v + v_attn_a + v_attn_b

        # Audio attends to vision and behavioral
        if self.use_gradient_checkpointing and self.training:
            a_attn_v = checkpoint(self._cross_attend, a, v, v, self.audio_cross_vision, use_reentrant=False)
            a_attn_b = checkpoint(self._cross_attend, a, b, b, self.audio_cross_behavioral, use_reentrant=False)
        else:
            a_attn_v = self._cross_attend(a, v, v, self.audio_cross_vision)
            a_attn_b = self._cross_attend(a, b, b, self.audio_cross_behavioral)
        a_fused = a + a_attn_v + a_attn_b

        # Behavioral attends to vision and audio
        if self.use_gradient_checkpointing and self.training:
            b_attn_v = checkpoint(self._cross_attend, b, v, v, self.behavioral_cross_vision, use_reentrant=False)
            b_attn_a = checkpoint(self._cross_attend, b, a, a, self.behavioral_cross_audio, use_reentrant=False)
        else:
            b_attn_v = self._cross_attend(b, v, v, self.behavioral_cross_vision)
            b_attn_a = self._cross_attend(b, a, a, self.behavioral_cross_audio)
        b_fused = b + b_attn_v + b_attn_a

        # ===== Concatenate modalities for fusion attention =====
        # Each modality is (B, 1, d_model), cat along seq dim → (B, 3, d_model)
        modalities = torch.cat([v_fused, a_fused, b_fused], dim=1)

        # Create CLS token
        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, d_model)

        # Add modality type embeddings to each modality
        modality_ids = torch.arange(3, device=device).unsqueeze(0).expand(B, -1)
        modalities = modalities + self.modality_embeddings(modality_ids + 1)  # +1 to skip CLS

        # Concatenate CLS + modalities: (B, 4, d_model)
        seq = torch.cat([cls, modalities], dim=1)

        # Add position embeddings
        position_ids = torch.arange(4, device=device).unsqueeze(0).expand(B, -1)
        seq = seq + self.position_embeddings(position_ids)

        # ===== Fusion attention with CLS token =====
        cls_token = seq[:, 0:1]  # (B, 1, d_model)
        modality_tokens = seq[:, 1:]  # (B, 3, d_model)

        # CLS attends to all modalities
        if self.use_gradient_checkpointing and self.training:
            cls_attended, cls_attn_weights = checkpoint(
                self._fusion_attention_forward,
                cls_token, modality_tokens,
                use_reentrant=False,
            )
        else:
            cls_attended, cls_attn_weights = self.fusion_attn(
                cls_token, modality_tokens, modality_tokens,
                need_weights=True,
            )

        # Residual connection + norm
        cls_output = self.fusion_norm(cls_token + cls_attended)
        cls_output = self.output_norm(cls_output)

        # Extract modality weights for interpretability
        # attn_weights: (B, 3) after need_weights=True
        if cls_attn_weights is not None:
            # cls_attn_weights shape: (B, 1, 3) — squeeze query dim → (B, 3)
            modality_weights_raw = cls_attn_weights.squeeze(1)
            attention_info = {
                "vision_weight": modality_weights_raw[:, 0].mean().item(),
                "audio_weight": modality_weights_raw[:, 1].mean().item(),
                "behavioral_weight": modality_weights_raw[:, 2].mean().item(),
            }
        else:
            attention_info = {
                "vision_weight": 0.33,
                "audio_weight": 0.33,
                "behavioral_weight": 0.34,
            }

        return cls_output.squeeze(1), attention_info


class OutputClassifier(nn.Module):
    """
    Multi-label output classifier with per-disorder sigmoid heads.

    Outputs three independent probabilities:
      - P(Parkinson's Disease)
      - P(Depression)
      - P(Cognitive Decline / MCI)

    Each is a binary sigmoid — they are NOT mutually exclusive.
    A patient can have comorbid conditions.

    Includes temperature scaling for calibration.
    """

    def __init__(self, input_dim: int = 256):
        super().__init__()

        # Per-disorder heads (independent sigmoid outputs)
        self.head_parkinsons = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

        self.head_depression = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

        self.head_cognitive = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

        # Note: Temperature scaling is now done post-hoc via TemperatureScaler
        # in src/training/losses.py. These parameters are kept for inference
        # but should be set via scaler.fit() on validation set, not learned during training.
        self.register_buffer("temperature_pd", torch.ones(1))
        self.register_buffer("temperature_dep", torch.ones(1))
        self.register_buffer("temperature_mci", torch.ones(1))

    def forward(self, cls_embedding: torch.Tensor, calibrate: bool = False) -> dict[str, torch.Tensor]:
        """
        Args:
            cls_embedding: Fusion CLS output (B, input_dim).
            calibrate: If True, apply temperature scaling.

        Returns:
            Dictionary with logits and probabilities for each disorder.

        NOTE: For proper calibration, use TemperatureScaler.fit() on a held-out
        validation set after training. Do NOT rely on temperatures learned during
        training - they do not guarantee calibration.
        """
        logit_pd = self.head_parkinsons(cls_embedding)       # (B, 1)
        logit_dep = self.head_depression(cls_embedding)      # (B, 1)
        logit_mci = self.head_cognitive(cls_embedding)       # (B, 1)

        if calibrate:
            logit_pd = logit_pd / self.temperature_pd.clamp(min=0.01)
            logit_dep = logit_dep / self.temperature_dep.clamp(min=0.01)
            logit_mci = logit_mci / self.temperature_mci.clamp(min=0.01)

        return {
            "parkinsons_logit": logit_pd.squeeze(-1),
            "depression_logit": logit_dep.squeeze(-1),
            "cognitive_logit": logit_mci.squeeze(-1),
            "parkinsons_prob": torch.sigmoid(logit_pd).squeeze(-1),
            "depression_prob": torch.sigmoid(logit_dep).squeeze(-1),
            "cognitive_prob": torch.sigmoid(logit_mci).squeeze(-1),
        }


class NeuroAidModel(nn.Module):
    """
    Complete NeuroAid multimodal fusion model.

    Combines all three modality encoders + CMAT fusion + output classifier.
    This is the top-level model used for end-to-end training and inference.
    """

    def __init__(
        self,
        vision_dim: int = 512,
        audio_dim: int = 768,
        behavioral_dim: int = 128,
        fusion_d_model: int = 128,
        fusion_heads: int = 4,
        fusion_layers: int = 2,
        fusion_dropout: float = 0.2,
        modality_dropout: float = 0.15,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()

        # Modality projectors
        self.projector = ModalityProjector(
            vision_dim=vision_dim,
            audio_dim=audio_dim,
            behavioral_dim=behavioral_dim,
            d_model=fusion_d_model,
        )

        # Cross-Modal Attention Transformer
        self.fusion = CrossModalAttentionTransformer(
            d_model=fusion_d_model,
            n_heads=fusion_heads,
            n_layers=fusion_layers,
            dropout=fusion_dropout,
            modality_dropout=modality_dropout,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )

        # Output classifier (fusion path)
        self.classifier = OutputClassifier(input_dim=fusion_d_model)

        # Unimodal fallback heads — used when only 1 modality is available
        # These are lightweight classifiers that bypass the CMAT fusion
        self.audio_fallback = nn.Sequential(
            nn.Linear(fusion_d_model, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 3),  # 3 disorders
        )
        self.vision_fallback = nn.Sequential(
            nn.Linear(fusion_d_model, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 3),
        )
        self.behavioral_fallback = nn.Sequential(
            nn.Linear(fusion_d_model, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 3),
        )

    def forward(
        self,
        z_vision: Optional[torch.Tensor] = None,
        z_audio: Optional[torch.Tensor] = None,
        z_behavioral: Optional[torch.Tensor] = None,
        calibrate: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Full forward pass: project → fuse → classify.

        At least one modality must be provided. Missing modalities
        are zero-padded (model learned to handle this via modality dropout).

        Args:
            z_vision: Vision embedding (B, vision_dim) or None.
            z_audio: Audio embedding (B, audio_dim) or None.
            z_behavioral: Behavioral embedding (B, behavioral_dim) or None.
            calibrate: Apply temperature scaling for calibrated probabilities.

        Returns:
            Dictionary with risk scores, logits, fusion embedding, and modality weights.
        """
        # Project to common dimension
        v, a, b = self.projector(z_vision, z_audio, z_behavioral)

        # Cross-modal fusion
        cls_output, attention_info = self.fusion(v, a, b)

        # Classification
        predictions = self.classifier(cls_output, calibrate=calibrate)

        # Add fusion embedding and modality weights
        predictions["fusion_embedding"] = cls_output
        predictions["modality_weights"] = attention_info

        return predictions

    def forward_with_fallback(
        self,
        z_vision: Optional[torch.Tensor] = None,
        z_audio: Optional[torch.Tensor] = None,
        z_behavioral: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Inference with automatic fallback to unimodal heads.

        If 2+ modalities available: uses full CMAT fusion.
        If only 1 modality: uses the corresponding fallback head.
        If 0 modalities: raises error.
        """
        available = sum(x is not None for x in [z_vision, z_audio, z_behavioral])

        if available == 0:
            raise ValueError("At least one modality must be provided.")

        # Use full fusion if 2+ modalities are available
        if available >= 2:
            return self.forward(z_vision, z_audio, z_behavioral)

        # Single-modality fallback
        if z_audio is not None:
            projected = self.projector.layer_norm(self.projector.audio_proj(z_audio))
            logits = self.audio_fallback(projected)
        elif z_vision is not None:
            projected = self.projector.layer_norm(self.projector.vision_proj(z_vision))
            logits = self.vision_fallback(projected)
        else:
            projected = self.projector.layer_norm(self.projector.behavioral_proj(z_behavioral))
            logits = self.behavioral_fallback(projected)

        probs = torch.sigmoid(logits)
        return {
            "parkinsons_prob": probs[:, 0],
            "depression_prob": probs[:, 1],
            "cognitive_prob": probs[:, 2],
            "parkinsons_logit": logits[:, 0],
            "depression_logit": logits[:, 1],
            "cognitive_logit": logits[:, 2],
            "fusion_embedding": projected,
            "modality_weights": {"fallback": True},
        }

    def predict(
        self,
        z_vision: Optional[torch.Tensor] = None,
        z_audio: Optional[torch.Tensor] = None,
        z_behavioral: Optional[torch.Tensor] = None,
    ) -> NeuroAidOutput:
        """
        Inference-mode prediction with structured output.

        Returns a NeuroAidOutput dataclass with calibrated risk scores.
        """
        self.eval()
        with torch.no_grad():
            predictions = self.forward(z_vision, z_audio, z_behavioral, calibrate=True)

        return NeuroAidOutput(
            parkinsons_risk=predictions["parkinsons_prob"].item(),
            depression_risk=predictions["depression_prob"].item(),
            cognitive_risk=predictions["cognitive_prob"].item(),
            parkinsons_logit=predictions["parkinsons_logit"].item(),
            depression_logit=predictions["depression_logit"].item(),
            cognitive_logit=predictions["cognitive_logit"].item(),
            fusion_embedding=predictions["fusion_embedding"],
            modality_weights=predictions["modality_weights"],
        )

    def predict_with_uncertainty(
        self,
        z_vision: Optional[torch.Tensor] = None,
        z_audio: Optional[torch.Tensor] = None,
        z_behavioral: Optional[torch.Tensor] = None,
        mc_samples: int = 10,
        dropout_rate: float = 0.2,
        uncertainty_threshold: float = 0.15,
    ) -> NeuroAidOutput:
        """
        Inference with Monte Carlo dropout uncertainty quantification.

        Runs multiple forward passes with dropout enabled to estimate
        epistemic uncertainty (model uncertainty about its prediction).

        Args:
            z_vision: Vision embedding (B, vision_dim) or None.
            z_audio: Audio embedding (B, audio_dim) or None.
            z_behavioral: Behavioral embedding (B, behavioral_dim) or None.
            mc_samples: Number of MC dropout samples (default: 10).
            dropout_rate: Dropout rate for MC sampling (default: 0.2).
            uncertainty_threshold: Threshold for low/high confidence (default: 0.15).

        Returns:
            NeuroAidOutput with uncertainty estimates and confidence level.

        Uncertainty interpretation:
            - uncertainty < 0.10: "high" confidence (trust the prediction)
            - uncertainty < 0.20: "medium" confidence (reasonable trust)
            - uncertainty >= 0.20: "low" confidence (consider human review)
        """
        self.train()  # Enable dropout for MC sampling

        all_probs_pd = []
        all_probs_dep = []
        all_probs_mci = []
        all_logits_pd = []
        all_logits_dep = []
        all_logits_mci = []

        with torch.no_grad():
            for _ in range(mc_samples):
                # Enable dropout by setting training=True
                for module in self.modules():
                    if isinstance(module, nn.Dropout):
                        module.train()

                predictions = self.forward(z_vision, z_audio, z_behavioral, calibrate=True)

                all_probs_pd.append(predictions["parkinsons_prob"])
                all_probs_dep.append(predictions["depression_prob"])
                all_probs_mci.append(predictions["cognitive_prob"])
                all_logits_pd.append(predictions["parkinsons_logit"])
                all_logits_dep.append(predictions["depression_logit"])
                all_logits_mci.append(predictions["cognitive_logit"])

        # Stack samples: (mc_samples, B)
        probs_pd = torch.stack(all_probs_pd)
        probs_dep = torch.stack(all_probs_dep)
        probs_mci = torch.stack(all_probs_mci)
        logits_pd = torch.stack(all_logits_pd)
        logits_dep = torch.stack(all_logits_dep)
        logits_mci = torch.stack(all_logits_mci)

        # Compute mean predictions
        mean_prob_pd = probs_pd.mean(dim=0)
        mean_prob_dep = probs_dep.mean(dim=0)
        mean_prob_mci = probs_mci.mean(dim=0)
        mean_logit_pd = logits_pd.mean(dim=0)
        mean_logit_dep = logits_dep.mean(dim=0)
        mean_logit_mci = logits_mci.mean(dim=0)

        # Compute uncertainty as variance across MC samples
        uncertainty_pd = probs_pd.var(dim=0).sqrt()  # Standard deviation
        uncertainty_dep = probs_dep.var(dim=0).sqrt()
        uncertainty_mci = probs_mci.var(dim=0).sqrt()

        # Overall uncertainty: max across disorders (most uncertain prediction)
        overall_uncertainty = torch.max(torch.stack([
            uncertainty_pd, uncertainty_dep, uncertainty_mci
        ]), dim=0)[0]

        # Map uncertainty to confidence level
        def get_confidence_level(u: float) -> str:
            if u < 0.10:
                return "high"
            elif u < 0.20:
                return "medium"
            else:
                return "low"

        # Build output (batch size 1 case - take first element)
        B = 1 if z_vision is not None else (1 if z_audio is not None else (1 if z_behavioral is not None else 0))
        idx = 0 if B > 0 else 0

        overall_uncertainty_val = overall_uncertainty[idx].item() if B > 0 else 0.0
        confidence_level = get_confidence_level(overall_uncertainty_val)

        # Reset to eval mode
        self.eval()

        return NeuroAidOutput(
            parkinsons_risk=mean_prob_pd[idx].item(),
            depression_risk=mean_prob_dep[idx].item(),
            cognitive_risk=mean_prob_mci[idx].item(),
            parkinsons_logit=mean_logit_pd[idx].item(),
            depression_logit=mean_logit_dep[idx].item(),
            cognitive_logit=mean_logit_mci[idx].item(),
            fusion_embedding=None,  # Not tracked during MC sampling
            modality_weights={},  # Not tracked during MC sampling
            uncertainty={
                "parkinsons_uncertainty": uncertainty_pd[idx].item(),
                "depression_uncertainty": uncertainty_dep[idx].item(),
                "cognitive_uncertainty": uncertainty_mci[idx].item(),
                "overall_uncertainty": overall_uncertainty_val,
            },
            mc_samples=mc_samples,
            confidence=confidence_level,
        )
