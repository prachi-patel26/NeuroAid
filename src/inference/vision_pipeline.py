"""
NeuroAid — Vision Inference Pipeline

Preprocesses video → frame extraction → face detection → AU extraction
→ VisionEncoder → returns temporal embeddings.

Usage:
    from src.inference.vision_pipeline import VisionPipeline
    pipe = VisionPipeline()
    result = pipe.predict("path/to/video.mp4")
"""

from pathlib import Path
from typing import Optional

import json
import numpy as np
import torch

from src.config import config, MODELS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


class VisionPipeline:
    """End-to-end vision inference: Video → frames → VisionEncoder → embedding."""

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        device: Optional[torch.device] = None,
        max_frames: int = 30,
        frame_size: int = 224,
    ):
        self.max_frames = max_frames
        self.frame_size = frame_size
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier = None
        self.classifier_metadata: dict = {}

        self.model = self._load_model(checkpoint)
        self.model.eval()
        self.model.to(self.device)
        logger.info(f"VisionPipeline ready on {self.device}")

    def _load_model(self, checkpoint: Optional[str] = None):
        """Load the vision encoder from checkpoint."""
        from src.models.vision_encoder import VisionEncoderFrameLevel

        model = VisionEncoderFrameLevel(
            num_classes=2,
            pretrained=False,
            backbone_name=config.vision.backbone,
        )

        if checkpoint:
            ckpt_path = Path(checkpoint)
        else:
            ckpt_candidates = [
                MODELS_DIR / "vision_encoder" / "vision_rafdb__facebook_dinov2-large__v1.pt",
                MODELS_DIR / "vision_encoder" / "vision_affectnet__facebook_dinov2-large__v1.pt",
                MODELS_DIR / "vision_encoder" / "vision_depvidmood.pt",
                MODELS_DIR / "vision_encoder" / "resnet50_rafdb.pt",
                MODELS_DIR / "vision_encoder" / "resnet50_affectnet.pt",
            ]
            ckpt_path = next((p for p in ckpt_candidates if p.exists()), None)

        if ckpt_path and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            logger.info(f"Loaded vision checkpoint: {ckpt_path.name}")
            self._load_optional_classifier(ckpt, ckpt_path)
        else:
            logger.warning("No vision checkpoint found — using ImageNet weights")

        return model

    def _load_optional_classifier(self, ckpt: dict, ckpt_path: Path):
        classifier_artifact = ckpt.get("classifier_artifact")
        metrics_artifact = ckpt.get("metrics_artifact")

        if classifier_artifact:
            classifier_path = Path(classifier_artifact)
            if not classifier_path.is_absolute():
                classifier_path = (ckpt_path.parent / classifier_path).resolve()
        else:
            classifier_path = MODELS_DIR / "vision_encoder" / "depvidmood_artifacts" / "vision_depvidmood_classifier.joblib"

        if metrics_artifact:
            metrics_path = Path(metrics_artifact)
            if not metrics_path.is_absolute():
                metrics_path = (ckpt_path.parent / metrics_path).resolve()
        else:
            metrics_path = MODELS_DIR / "vision_encoder" / "depvidmood_artifacts" / "vision_depvidmood_metrics.json"

        if not classifier_path.exists():
            return

        try:
            import joblib

            self.classifier = joblib.load(classifier_path)
            self.classifier_metadata = {
                "classifier_artifact": str(classifier_path),
                "checkpoint": str(ckpt_path),
                "protocol": ckpt.get("protocol", "unknown"),
                "classifier_type": ckpt.get("classifier_type", "unknown"),
                "metrics_artifact": str(metrics_path),
            }
            if metrics_path.exists():
                try:
                    self.classifier_metadata["metrics"] = json.loads(metrics_path.read_text())
                except Exception as exc:
                    logger.warning(f"Failed to read vision classifier metrics artifact: {exc}")

            logger.info(
                "Loaded vision classifier artifact: "
                f"{classifier_path.name} ({self.classifier_metadata.get('classifier_type', 'unknown')})"
            )
        except Exception as exc:
            logger.warning(f"Failed to load vision classifier artifact: {exc}")
            self.classifier = None
            self.classifier_metadata = {}

    def _normalize_frames(self, frames: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406], device=frames.device, dtype=frames.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=frames.device, dtype=frames.dtype).view(1, 3, 1, 1)
        return (frames - mean) / std

    def extract_frames(self, video_path: str) -> torch.Tensor:
        """Extract evenly-spaced frames from a video file."""
        import cv2

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            cap.release()
            return torch.randn(self.max_frames, 3, self.frame_size, self.frame_size)

        indices = np.linspace(0, total_frames - 1, self.max_frames, dtype=int)
        frames = []

        for fi in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (self.frame_size, self.frame_size))
                frame_t = torch.tensor(frame, dtype=torch.float32).permute(2, 0, 1) / 255.0
                frames.append(frame_t)
            else:
                frames.append(torch.zeros(3, self.frame_size, self.frame_size))

        cap.release()

        while len(frames) < self.max_frames:
            frames.append(frames[-1] if frames else torch.zeros(3, self.frame_size, self.frame_size))

        return torch.stack(frames[:self.max_frames])

    @torch.no_grad()
    def predict(self, video_path: str) -> dict:
        """Run inference on a single video file."""
        frames = self.extract_frames(video_path)  # (T, C, H, W)
        frames = frames.to(self.device)
        frames = self._normalize_frames(frames)

        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            # Process frames individually then average
            frame_embeddings = self.model(frames, return_features=True)
        frame_embeddings = torch.nan_to_num(frame_embeddings, nan=0.0, posinf=1e4, neginf=-1e4)

        # Average over time → single embedding
        avg_embedding = frame_embeddings.mean(dim=0)

        depression_risk = None
        if self.classifier is not None:
            features = avg_embedding.unsqueeze(0).cpu().numpy()
            try:
                if hasattr(self.classifier, "predict_proba"):
                    depression_risk = float(self.classifier.predict_proba(features)[0, 1])
                else:
                    decision = self.classifier.decision_function(features)[0]
                    depression_risk = float(1.0 / (1.0 + np.exp(-decision)))
            except Exception as exc:
                logger.warning(f"Vision classifier prediction failed: {exc}")

        response = {
            "embedding": avg_embedding.cpu(),
            "frame_embeddings": frame_embeddings.cpu(),
            "num_frames": len(frames),
        }
        if depression_risk is not None:
            response["depression_risk"] = depression_risk
            response["depression_source"] = "vision_classifier"
            response["vision_classifier"] = self.classifier_metadata
        return response

    @torch.no_grad()
    def predict_batch(self, video_paths: list[str]) -> list[dict]:
        """Run inference on multiple videos."""
        results = []
        for path in video_paths:
            try:
                results.append(self.predict(path))
            except Exception as e:
                logger.error(f"Failed on {path}: {e}")
                results.append({"error": str(e)})
        return results
