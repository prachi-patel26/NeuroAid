"""
NeuroAid — Data Transforms and Augmentation Pipelines

Provides modality-specific transforms for training and evaluation.
All transforms are deterministic during evaluation (no augmentation).
"""

import numpy as np
import torch
import torchvision.transforms as T
import torchaudio.transforms as AT
from typing import Optional


# ============================================================
# VISION TRANSFORMS
# ============================================================

def get_vision_train_transforms(input_size: int = 224) -> T.Compose:
    """
    Training augmentations for facial images.
    Includes random crop, flip, color jitter, and random erasing
    as specified in the architecture document.
    """
    return T.Compose([
        T.Resize((input_size + 32, input_size + 32)),
        T.RandomCrop(input_size),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1,
        ),
        T.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet normalization
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_vision_eval_transforms(input_size: int = 224) -> T.Compose:
    """Evaluation transforms — no augmentation, just resize and normalize."""
    return T.Compose([
        T.Resize((input_size, input_size)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


# ============================================================
# AUDIO TRANSFORMS
# ============================================================

class AudioAugmentation:
    """
    Audio augmentation pipeline for training.
    Applies time masking, frequency masking, speed perturbation, and noise.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        time_mask_param: int = 80,
        freq_mask_param: int = 27,
        noise_scale: float = 0.005,
    ):
        self.sample_rate = sample_rate
        self.time_mask_param = time_mask_param
        self.freq_mask_param = freq_mask_param
        self.noise_scale = noise_scale

    def add_noise(self, waveform: torch.Tensor) -> torch.Tensor:
        """Add small Gaussian noise to the waveform."""
        noise = torch.randn_like(waveform) * self.noise_scale
        return waveform + noise

    def speed_perturbation(self, waveform: torch.Tensor, factor: float = None) -> torch.Tensor:
        """Random speed perturbation (0.9x to 1.1x)."""
        if factor is None:
            factor = 0.9 + torch.rand(1).item() * 0.2  # [0.9, 1.1]

        effects = [["speed", str(factor)], ["rate", str(self.sample_rate)]]

        try:
            import torchaudio
            augmented, _ = torchaudio.sox_effects.apply_effects_tensor(
                waveform, self.sample_rate, effects
            )
            return augmented
        except Exception:
            # Fallback: no speed perturbation if sox not available
            return waveform

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply all augmentations."""
        # 50% chance for each augmentation
        if torch.rand(1).item() < 0.5:
            waveform = self.add_noise(waveform)
        if torch.rand(1).item() < 0.3:
            waveform = self.speed_perturbation(waveform)
        return waveform


def get_mel_spectrogram_transform(
    sample_rate: int = 16000,
    n_mels: int = 128,
    hop_length: int = 512,
) -> AT.MelSpectrogram:
    """Create a Mel spectrogram transform for the CNN spectral path."""
    return AT.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=1024,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )


# ============================================================
# BEHAVIORAL TRANSFORMS
# ============================================================

class BehavioralNormalizer:
    """
    Z-score normalization for behavioral features.
    IMPORTANT: Must be fit on TRAINING data only, then applied
    to validation/test data to prevent data leakage.
    """

    def __init__(self):
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.is_fitted = False

    def fit(self, features: np.ndarray) -> "BehavioralNormalizer":
        """
        Compute mean and std from training data.

        Args:
            features: Training feature matrix (n_samples, n_features).
        """
        self.mean = features.mean(axis=0)
        self.std = features.std(axis=0)
        # Prevent division by zero for constant features
        self.std[self.std < 1e-8] = 1.0
        self.is_fitted = True
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        """
        Apply z-score normalization.

        Args:
            features: Feature matrix (n_samples, n_features).
        """
        if not self.is_fitted:
            raise RuntimeError("BehavioralNormalizer must be fit() before transform()")
        return (features - self.mean) / self.std

    def fit_transform(self, features: np.ndarray) -> np.ndarray:
        """Fit and transform in one step (training data only)."""
        self.fit(features)
        return self.transform(features)

    def save(self, path: str):
        """Save normalization parameters."""
        np.savez(path, mean=self.mean, std=self.std)

    def load(self, path: str) -> "BehavioralNormalizer":
        """Load normalization parameters."""
        data = np.load(path)
        self.mean = data["mean"]
        self.std = data["std"]
        self.is_fitted = True
        return self
