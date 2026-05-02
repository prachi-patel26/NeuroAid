"""
NeuroAid Configuration Loader.

Loads structured hyperparameters from params.yaml using Pydantic
for validation and type safety.

Usage:
    from src.config import config, PROJECT_ROOT, MODELS_DIR, RAW_DATA_DIR
    print(config.vision.backbone)       # "resnet50"
    print(config.audio.wav2vec_model)   # "facebook/wav2vec2-base"
"""

import yaml
from pathlib import Path
from pydantic import BaseModel
from typing import List


class VisionConfig(BaseModel):
    backbone: str
    video_backbone: str
    pretrain_dataset: str
    input_size: int
    num_aus: int
    sequence_length: int
    bilstm_hidden: int
    output_dim: int
    triplet_margin: float
    lr: float
    weight_decay: float
    batch_size: int
    epochs: int


class AudioConfig(BaseModel):
    wav2vec_model: str
    spectral_backbone: str = "cnn"
    sample_rate: int
    max_duration_sec: int
    n_mels: int
    hop_length: int
    cnn_output_dim: int
    output_dim: int
    freeze_layers: int
    finetune_layers: int
    lr: float
    weight_decay: float
    batch_size: int
    epochs: int
    salr_epsilon: float
    salr_gamma: float


class BehavioralConfig(BaseModel):
    feature_dim: int
    mlp_layers: List[int]
    dropout: float
    lr: float
    weight_decay: float
    output_dim: int


class FusionConfig(BaseModel):
    d_model: int
    n_heads: int
    n_layers: int
    feedforward_dim: int
    dropout: float
    modality_dropout: float
    lr: float
    weight_decay: float
    batch_size: int
    epochs: int
    grad_clip: float
    use_fp16: bool


class ClassifierConfig(BaseModel):
    hidden_dims: List[int]
    dropout: List[float]
    num_disorders: int
    mc_dropout_samples: int
    uncertainty_threshold: float


class TrainingConfig(BaseModel):
    seed: int
    num_workers: int
    participant_split: bool
    precision: str


class Config(BaseModel):
    vision: VisionConfig
    audio: AudioConfig
    behavioral: BehavioralConfig
    fusion: FusionConfig
    classifier: ClassifierConfig
    training: TrainingConfig

    @classmethod
    def load(cls, path: str | None = None):
        """Load config from params.yaml, searching upward from this file."""
        if path is None:
            # Search for params.yaml relative to this file
            search = Path(__file__).parent.parent / "params.yaml"
            if search.exists():
                path = str(search)
            else:
                # Fallback: current working directory
                path = "params.yaml"

        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)


# Global config instance (lazy-loaded to avoid import-time file errors)
_config: Config | None = None


def get_config() -> Config:
    """Get the global config, loading it on first access."""
    global _config
    if _config is None:
        _config = Config.load()
    return _config


# For backward compatibility: import config directly
# This will fail at import time if params.yaml is missing (acceptable)
try:
    config = Config.load()
except Exception:
    config = None  # Will be loaded lazily via get_config()

# Convenience path resolution
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
