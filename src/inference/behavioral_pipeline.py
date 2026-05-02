"""
NeuroAid — Behavioral Inference Pipeline

Processes behavioral test data (keystroke dynamics, reaction time, etc.)
→ BehavioralEncoder → returns embeddings.

Usage:
    from src.inference.behavioral_pipeline import BehavioralPipeline
    pipe = BehavioralPipeline()
    result = pipe.predict({"hold_time_mean": 0.12, "flight_time_mean": 0.08, ...})
"""

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.config import config, MODELS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Feature ordering — must match training pipeline
BEHAVIORAL_FEATURES = [
    "hold_time_mean", "hold_time_std", "hold_time_p95",
    "flight_time_mean", "flight_time_std", "flight_time_p95",
    "ikd_mean", "ikd_std",
    "reaction_time_mean", "reaction_time_std", "reaction_time_p95",
    "digit_span_forward", "digit_span_backward",
    "clock_drawing_score", "clock_symmetry", "clock_spacing",
    "trail_making_a_time", "trail_making_b_time",
    "typing_speed_wpm", "error_rate",
]


class BehavioralPipeline:
    """End-to-end behavioral inference: JSON features → normalize → encoder → embedding."""

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model(checkpoint)
        self.model.eval()
        self.model.to(self.device)

        # Normalization stats (populated during training or set manually)
        input_dim = self.model.encoder[0].in_features if hasattr(self.model, "encoder") else len(BEHAVIORAL_FEATURES)
        self.feature_mean = np.zeros(input_dim, dtype=np.float32)
        self.feature_std = np.ones(input_dim, dtype=np.float32)

        logger.info(f"BehavioralPipeline ready on {self.device}")

    def _load_model(self, checkpoint: Optional[str] = None):
        """Load the behavioral encoder from checkpoint."""
        from src.models.behavioral_encoder import BehavioralEncoder

        if checkpoint:
            ckpt_path = Path(checkpoint)
        else:
            candidates = [
                MODELS_DIR / "behavioral_encoder" / "behavioral_ppmi.pt",
                MODELS_DIR / "behavioral_encoder" / "behavioral_encoder.pt",
            ]
            ckpt_path = next((p for p in candidates if p.exists()), candidates[-1])

        hidden_dim = max(config.behavioral.mlp_layers) if config.behavioral.mlp_layers else config.behavioral.output_dim
        input_dim = len(BEHAVIORAL_FEATURES)
        output_dim = config.behavioral.output_dim
        checkpoint_payload = None

        if ckpt_path.exists():
            checkpoint_payload = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            input_dim, hidden_dim, output_dim = self._infer_dims_from_checkpoint(checkpoint_payload)

        model = BehavioralEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            dropout=config.behavioral.dropout,
        )

        if ckpt_path.exists():
            model.load_state_dict(checkpoint_payload["model_state_dict"], strict=False)
            logger.info(
                f"Loaded behavioral checkpoint: {ckpt_path.name} "
                f"(acc: {checkpoint_payload.get('val_accuracy', '?')}, input_dim={input_dim}, output_dim={output_dim})"
            )
        else:
            logger.warning("No behavioral checkpoint found — using untrained model")

        return model

    @staticmethod
    def _infer_dims_from_checkpoint(checkpoint: dict) -> tuple[int, int, int]:
        """Infer BehavioralEncoder dimensions from a saved checkpoint."""
        if "input_dim" in checkpoint:
            input_dim = int(checkpoint["input_dim"])
        else:
            input_dim = int(checkpoint["model_state_dict"]["encoder.0.weight"].shape[1])

        hidden_half = int(checkpoint["model_state_dict"]["encoder.0.weight"].shape[0])
        hidden_dim = hidden_half * 2
        output_dim = int(checkpoint["model_state_dict"]["encoder.4.weight"].shape[0])
        return input_dim, hidden_dim, output_dim

    def preprocess(self, features_dict: dict) -> torch.Tensor:
        """Convert feature dict to normalized tensor."""
        values = []
        for fname in BEHAVIORAL_FEATURES:
            val = features_dict.get(fname, 0.0)
            values.append(float(val) if val is not None else 0.0)

        features = np.array(values, dtype=np.float32)

        if features.shape[0] != self.feature_mean.shape[0]:
            if features.shape[0] < self.feature_mean.shape[0]:
                features = np.pad(features, (0, self.feature_mean.shape[0] - features.shape[0]))
            else:
                features = features[: self.feature_mean.shape[0]]

        # Z-score normalize
        features = (features - self.feature_mean) / (self.feature_std + 1e-8)

        return torch.tensor(features, dtype=torch.float32)

    @torch.no_grad()
    def predict(self, features_dict: dict) -> dict:
        """Run inference on behavioral features."""
        features = self.preprocess(features_dict)
        features = features.unsqueeze(0).to(self.device)  # (1, D)

        result = self.model(features)
        embedding = result["embedding"]

        return {
            "embedding": embedding.cpu().squeeze(0),
            "embedding_dim": embedding.shape[-1],
            "num_features": len(BEHAVIORAL_FEATURES),
        }
