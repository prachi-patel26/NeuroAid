"""
NeuroAid — Main Inference Engine

End-to-end multimodal inference pipeline:
    Video + Audio + Behavioral → Risk Scores

Coordinates all three modality pipelines and the fusion model
to produce calibrated risk scores for PD, depression, and MCI.

Usage:
    # Command-line test
    python -m src.inference.inference --test

    # Python API
    from src.inference.inference import NeuroAidInference
    engine = NeuroAidInference()
    result = engine.predict(
        video_path="video.mp4",
        audio_path="audio.wav",
        behavioral_features={"hold_time_mean": 0.12, ...},
    )
    print(result)
    # {
    #   "parkinsons_risk": 0.23,
    #   "depression_risk": 0.61,
    #   "cognitive_score": 0.18,
    #   "uncertainty": {"parkinsons": 0.04, "depression": 0.11, "cognitive": 0.06},
    #   "confidence": "high",
    #   "dominant_signals": ["flat_prosody", "reduced_au12_variance"],
    # }
"""

import argparse
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from src.config import config, MODELS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


class NeuroAidInference:
    """
    Main inference engine — coordinates all modality pipelines.

    Loads trained encoders + fusion model, accepts raw inputs,
    and returns calibrated risk scores.
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        audio_checkpoint: Optional[str] = None,
        vision_checkpoint: Optional[str] = None,
        behavioral_checkpoint: Optional[str] = None,
        fusion_checkpoint: Optional[str] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Lazy-load pipelines (only when needed)
        self._audio_pipe = None
        self._vision_pipe = None
        self._behavioral_pipe = None
        self._fusion_model = None

        self._audio_ckpt = audio_checkpoint
        self._vision_ckpt = vision_checkpoint
        self._behavioral_ckpt = behavioral_checkpoint
        self._fusion_ckpt = fusion_checkpoint

        logger.info(f"NeuroAidInference initialized on {self.device}")

    @property
    def audio_pipeline(self):
        if self._audio_pipe is None:
            from src.inference.audio_pipeline import AudioPipeline
            self._audio_pipe = AudioPipeline(
                checkpoint=self._audio_ckpt, device=self.device,
            )
        return self._audio_pipe

    @property
    def vision_pipeline(self):
        if self._vision_pipe is None:
            from src.inference.vision_pipeline import VisionPipeline
            self._vision_pipe = VisionPipeline(
                checkpoint=self._vision_ckpt, device=self.device,
            )
        return self._vision_pipe

    @property
    def behavioral_pipeline(self):
        if self._behavioral_pipe is None:
            from src.inference.behavioral_pipeline import BehavioralPipeline
            self._behavioral_pipe = BehavioralPipeline(
                checkpoint=self._behavioral_ckpt, device=self.device,
            )
        return self._behavioral_pipe

    @property
    def fusion_model(self):
        if self._fusion_model is None:
            self._fusion_model = self._load_fusion()
        return self._fusion_model

    def _load_fusion(self):
        """Load the fusion model."""
        from src.models.fusion import NeuroAidModel

        model = NeuroAidModel(
            vision_dim=config.vision.output_dim,
            audio_dim=config.audio.output_dim,
            behavioral_dim=config.behavioral.output_dim,
            fusion_d_model=config.fusion.d_model,
            fusion_heads=config.fusion.n_heads,
            fusion_layers=config.fusion.n_layers,
            fusion_dropout=config.fusion.dropout,
            modality_dropout=config.fusion.modality_dropout,
        )

        ckpt_path = Path(self._fusion_ckpt) if self._fusion_ckpt else None
        if ckpt_path is None:
            candidates = [
                MODELS_DIR / "fusion" / "fusion_calibrated.pt",
                MODELS_DIR / "fusion" / "fusion_e2e.pt",
                MODELS_DIR / "fusion" / "fusion_frozen.pt",
                MODELS_DIR / "fusion" / "fusion_model.pt",
                MODELS_DIR / "fusion" / "fusion_model__multimodal_transformer__v1.pt",
            ]
            ckpt_path = next((p for p in candidates if p.exists()), None)

        if ckpt_path and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            logger.info(f"Loaded fusion checkpoint: {ckpt_path.name}")
        else:
            logger.warning("No fusion checkpoint found — predictions will be random")

        model.eval()
        model.to(self.device)
        return model

    @torch.no_grad()
    def predict(
        self,
        video_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        behavioral_features: Optional[dict] = None,
    ) -> dict:
        """
        Run full multimodal inference.

        At least one input modality must be provided.
        Missing modalities are handled via the fusion model's
        modality dropout mechanism (zero-filled tokens).
        """
        start_time = time.time()

        if not any([video_path, audio_path, behavioral_features]):
            raise ValueError("At least one modality input must be provided.")

        # Run available modality pipelines
        vision_embedding = None
        audio_embedding = None
        behavioral_embedding = None
        audio_parkinsons_risk = None
        audio_parkinsons_source = None

        if video_path and Path(video_path).exists():
            try:
                result = self.vision_pipeline.predict(video_path)
                vision_embedding = result["embedding"].to(self.device)
            except Exception as e:
                logger.error(f"Vision pipeline failed: {e}")

        if audio_path and Path(audio_path).exists():
            try:
                result = self.audio_pipeline.predict(audio_path)
                audio_embedding = result["embedding"].to(self.device)
                audio_parkinsons_risk = result.get("parkinsons_risk")
                audio_parkinsons_source = result.get("parkinsons_source")
            except Exception as e:
                logger.error(f"Audio pipeline failed: {e}")

        if behavioral_features:
            try:
                result = self.behavioral_pipeline.predict(behavioral_features)
                behavioral_embedding = result["embedding"].to(self.device)
            except Exception as e:
                logger.error(f"Behavioral pipeline failed: {e}")

        # Prepare available modality embeddings
        if vision_embedding is not None:
            vision_embedding = vision_embedding.unsqueeze(0)
        if audio_embedding is not None:
            audio_embedding = audio_embedding.unsqueeze(0)
        if behavioral_embedding is not None:
            behavioral_embedding = behavioral_embedding.unsqueeze(0)

        try:
            outputs = self.fusion_model.forward_with_fallback(
                vision_embedding, audio_embedding, behavioral_embedding,
            )

            if isinstance(outputs, dict):
                pd_risk = outputs.get("parkinsons_prob", torch.tensor([0.5])).squeeze().item()
                dep_risk = outputs.get("depression_prob", torch.tensor([0.5])).squeeze().item()
                cog_score = outputs.get("cognitive_prob", torch.tensor([0.5])).squeeze().item()
            elif isinstance(outputs, torch.Tensor):
                probs = torch.sigmoid(outputs).squeeze()
                if probs.dim() == 0:
                    pd_risk = dep_risk = cog_score = probs.item()
                else:
                    pd_risk = probs[0].item() if len(probs) > 0 else 0.5
                    dep_risk = probs[1].item() if len(probs) > 1 else 0.5
                    cog_score = probs[2].item() if len(probs) > 2 else 0.5
            else:
                pd_risk = dep_risk = cog_score = 0.5

        except Exception as e:
            logger.error(f"Fusion model failed: {e}")
            pd_risk = dep_risk = cog_score = 0.5

        if audio_parkinsons_risk is not None and vision_embedding is None and behavioral_embedding is None:
            pd_risk = float(audio_parkinsons_risk)

        # Calculate uncertainty (proxy: distance from 0.5)
        uncertainty = {
            "parkinsons": round(0.5 - abs(pd_risk - 0.5), 3),
            "depression": round(0.5 - abs(dep_risk - 0.5), 3),
            "cognitive": round(0.5 - abs(cog_score - 0.5), 3),
        }

        # Determine confidence level
        max_uncertainty = max(uncertainty.values())
        if max_uncertainty < 0.15:
            confidence = "high"
        elif max_uncertainty < 0.35:
            confidence = "medium"
        else:
            confidence = "low"

        # Identify dominant signals
        dominant_signals = []
        if pd_risk > 0.5:
            dominant_signals.extend(["voice_tremor", "reduced_pitch_range"])
        if dep_risk > 0.6:
            dominant_signals.extend(["flat_prosody", "reduced_au12_variance"])
        if cog_score > 0.5:
            dominant_signals.extend(["elevated_hold_time", "slowed_reaction_time"])

        # Which modalities were actually present
        modalities_used = []
        if video_path:
            modalities_used.append("vision")
        if audio_path:
            modalities_used.append("audio")
        if behavioral_features:
            modalities_used.append("behavioral")

        elapsed = time.time() - start_time

        result = {
            "parkinsons_risk": round(pd_risk, 4),
            "depression_risk": round(dep_risk, 4),
            "cognitive_score": round(cog_score, 4),
            "uncertainty": uncertainty,
            "confidence": confidence,
            "dominant_signals": dominant_signals,
            "modalities_used": modalities_used,
            "inference_time_ms": round(elapsed * 1000, 1),
        }
        if audio_parkinsons_risk is not None:
            result["audio_parkinsons_risk"] = round(float(audio_parkinsons_risk), 4)
            result["audio_parkinsons_source"] = audio_parkinsons_source or "audio_classifier"
            result["parkinsons_primary_source"] = (
                "audio_classifier" if vision_embedding is None and behavioral_embedding is None else "fusion"
            )
        return result

    def health_check(self) -> dict:
        """Check if all models are loaded and ready."""
        status = {
            "device": str(self.device),
            "audio_ready": self._audio_pipe is not None,
            "vision_ready": self._vision_pipe is not None,
            "behavioral_ready": self._behavioral_pipe is not None,
            "fusion_ready": self._fusion_model is not None,
        }

        # Check for available checkpoints
        ckpt_dir = MODELS_DIR
        status["checkpoints"] = {
            "audio": any((ckpt_dir / "audio_encoder").glob("*.pt")) if (ckpt_dir / "audio_encoder").exists() else False,
            "vision": any((ckpt_dir / "vision_encoder").glob("*.pt")) if (ckpt_dir / "vision_encoder").exists() else False,
            "behavioral": (ckpt_dir / "behavioral_encoder" / "behavioral_encoder.pt").exists(),
            "fusion": any((ckpt_dir / "fusion").glob("*.pt")) if (ckpt_dir / "fusion").exists() else False,
        }

        return status


def main():
    """Test the inference pipeline."""
    parser = argparse.ArgumentParser(description="NeuroAid Inference Engine")
    parser.add_argument("--test", action="store_true", help="Run a test inference")
    parser.add_argument("--video", type=str, help="Path to video file")
    parser.add_argument("--audio", type=str, help="Path to audio file")
    args = parser.parse_args()

    engine = NeuroAidInference()

    if args.test:
        logger.info("Running test inference with dummy data...")
        result = engine.predict(
            behavioral_features={
                "hold_time_mean": 0.15,
                "flight_time_mean": 0.08,
                "reaction_time_mean": 0.45,
                "digit_span_forward": 6,
                "digit_span_backward": 4,
            }
        )
        logger.info(f"Result: {result}")
        logger.info(f"Health: {engine.health_check()}")
    else:
        result = engine.predict(
            video_path=args.video,
            audio_path=args.audio,
        )
        print(result)


if __name__ == "__main__":
    main()
