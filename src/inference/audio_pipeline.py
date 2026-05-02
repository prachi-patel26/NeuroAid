"""
NeuroAid — Audio Inference Pipeline

Preprocesses raw audio → runs through trained AudioEncoder → returns embeddings.

Usage:
    from src.inference.audio_pipeline import AudioPipeline
    pipe = AudioPipeline()
    embedding = pipe.predict("path/to/audio.wav")
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.config import config, MODELS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


class AudioPipeline:
    """End-to-end audio inference: WAV → preprocess → AudioEncoder → embedding."""

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        device: Optional[torch.device] = None,
        target_sr: int = 16000,
        max_duration: float = 30.0,
    ):
        self.target_sr = target_sr
        self.max_duration = max_duration
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier = None
        self.classifier_metadata: dict = {}

        # Load model
        self.model = self._load_model(checkpoint)
        self.model.eval()
        self.model.to(self.device)
        logger.info(f"AudioPipeline ready on {self.device}")

    def _load_model(self, checkpoint: Optional[str] = None):
        """Load the audio encoder from checkpoint."""
        from src.models.audio_encoder import AudioEncoder

        model = AudioEncoder(
            wav2vec_model=config.audio.wav2vec_model,
            freeze_layers=config.audio.freeze_layers,
            n_mels=config.audio.n_mels,
            hop_length=config.audio.hop_length,
            sample_rate=config.audio.sample_rate,
            output_dim=config.audio.output_dim,
            spectral_backbone=config.audio.spectral_backbone,
        )

        # Priority order for checkpoints
        if checkpoint:
            ckpt_path = Path(checkpoint)
        else:
            ckpt_candidates = [
                MODELS_DIR / "audio_encoder" / "audio_encoder_daic__microsoft_wavlm-large__v1.pt",
                MODELS_DIR / "audio_encoder" / "audio_lite_uci__mlp__v1.pt",
                MODELS_DIR / "audio_encoder" / "audio_figshare_pd.pt",
                MODELS_DIR / "audio_encoder" / "audio_italian_pd.pt",
                MODELS_DIR / "audio_encoder" / "audio_uci_parkinsons.pt",
            ]
            ckpt_path = next((p for p in ckpt_candidates if p.exists()), None)

        if ckpt_path and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            logger.info(f"Loaded audio checkpoint: {ckpt_path.name} (acc: {ckpt.get('val_accuracy', '?')})")
            self._load_optional_classifier(ckpt, ckpt_path)
        else:
            logger.warning("No audio checkpoint found — using untrained model")

        return model

    def _load_optional_classifier(self, ckpt: dict, ckpt_path: Path):
        """Load an optional sklearn-style downstream classifier saved alongside the encoder."""
        classifier_artifact = ckpt.get("classifier_artifact")
        metrics_artifact = ckpt.get("metrics_artifact")

        if classifier_artifact:
            classifier_path = Path(classifier_artifact)
            if not classifier_path.is_absolute():
                classifier_path = (ckpt_path.parent / classifier_path).resolve()
        else:
            classifier_path = MODELS_DIR / "audio_encoder" / "figshare_pd_artifacts" / "audio_figshare_pd_classifier.joblib"

        if metrics_artifact:
            metrics_path = Path(metrics_artifact)
            if not metrics_path.is_absolute():
                metrics_path = (ckpt_path.parent / metrics_path).resolve()
        else:
            metrics_path = MODELS_DIR / "audio_encoder" / "figshare_pd_artifacts" / "audio_figshare_pd_metrics.json"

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
            }

            if metrics_path.exists():
                try:
                    self.classifier_metadata["metrics"] = json.loads(metrics_path.read_text())
                except Exception as exc:
                    logger.warning(f"Failed to read audio classifier metrics artifact: {exc}")

            logger.info(
                "Loaded audio classifier artifact: "
                f"{classifier_path.name} ({self.classifier_metadata.get('classifier_type', 'unknown')})"
            )
        except Exception as exc:
            logger.warning(f"Failed to load audio classifier artifact: {exc}")
            self.classifier = None
            self.classifier_metadata = {}

    def preprocess(self, audio_path: str) -> torch.Tensor:
        """Load and preprocess audio file."""
        import torchaudio

        waveform, sr = torchaudio.load(audio_path)

        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample
        if sr != self.target_sr:
            waveform = torchaudio.transforms.Resample(sr, self.target_sr)(waveform)

        # Trim to max duration
        max_samples = int(self.max_duration * self.target_sr)
        if waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]

        # Normalize
        if waveform.abs().max() > 0:
            waveform = waveform / waveform.abs().max()

        return waveform

    @torch.no_grad()
    def predict(self, audio_path: str) -> dict:
        """Run inference on a single audio file."""
        waveform = self.preprocess(audio_path)
        waveform = waveform.to(self.device)  # (1, T)

        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            result = self.model(waveform)
            embedding = result["embedding"]
        embedding = torch.nan_to_num(embedding, nan=0.0, posinf=1e4, neginf=-1e4)

        parkinsons_risk = None
        if self.classifier is not None:
            features = embedding.cpu().numpy()
            try:
                if hasattr(self.classifier, "predict_proba"):
                    parkinsons_risk = float(self.classifier.predict_proba(features)[0, 1])
                else:
                    decision = self.classifier.decision_function(features)[0]
                    parkinsons_risk = float(1.0 / (1.0 + np.exp(-decision)))
            except Exception as exc:
                logger.warning(f"Audio classifier prediction failed: {exc}")

        response = {
            "embedding": embedding.cpu().squeeze(0),
            "embedding_dim": embedding.shape[-1],
        }
        if parkinsons_risk is not None:
            response["parkinsons_risk"] = parkinsons_risk
            response["parkinsons_source"] = "audio_classifier"
            response["audio_classifier"] = self.classifier_metadata
        return response

    @torch.no_grad()
    def predict_batch(self, audio_paths: list[str]) -> list[dict]:
        """Run inference on multiple audio files."""
        results = []
        for path in audio_paths:
            try:
                results.append(self.predict(path))
            except Exception as e:
                logger.error(f"Failed on {path}: {e}")
                results.append({"embedding": torch.zeros(config.audio.output_dim), "error": str(e)})
        return results
