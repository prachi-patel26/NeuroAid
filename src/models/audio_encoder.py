"""
NeuroAid audio encoder.

This version keeps the original dual-path idea but upgrades the speech backbone
to support stronger Hugging Face encoders such as WavLM in addition to the
previous Wav2Vec2 path.
"""

from typing import Optional

import torch
import torch.nn as nn


class SpeechFoundationPath(nn.Module):
    """
    Foundation speech encoder path.

    Supports Hugging Face speech encoders that operate on raw waveforms, with
    WavLM as the default and Wav2Vec2 kept for compatibility.
    """

    def __init__(
        self,
        model_name: str = "microsoft/wavlm-large",
        freeze_layers: int = 16,
    ):
        super().__init__()
        from transformers import AutoModel

        self.model_name = model_name
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_size = getattr(self.encoder.config, "hidden_size", 768)

        feature_extractor = getattr(self.encoder, "feature_extractor", None)
        if feature_extractor is not None and hasattr(feature_extractor, "_freeze_parameters"):
            feature_extractor._freeze_parameters()

        encoder_stack = getattr(self.encoder, "encoder", None)
        layers = getattr(encoder_stack, "layers", None)
        if layers is not None:
            for idx, layer in enumerate(layers):
                if idx < freeze_layers:
                    for param in layer.parameters():
                        param.requires_grad = False

    def _pool_hidden_states(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Mean-pool hidden states while respecting padded time steps when possible."""
        if attention_mask is None:
            return hidden_states.mean(dim=1)

        feature_mask = None
        mask_fn = getattr(self.encoder, "_get_feature_vector_attention_mask", None)
        if callable(mask_fn):
            try:
                feature_mask = mask_fn(hidden_states.shape[1], attention_mask)
            except Exception:
                feature_mask = None

        if feature_mask is None:
            feature_mask = attention_mask[:, :hidden_states.shape[1]]

        feature_mask = feature_mask.unsqueeze(-1).float()
        denom = feature_mask.sum(dim=1).clamp(min=1.0)
        return (hidden_states * feature_mask).sum(dim=1) / denom

    def forward(
        self,
        waveform: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.encoder(
            input_values=waveform,
            attention_mask=attention_mask,
        )
        return self._pool_hidden_states(outputs.last_hidden_state, attention_mask)


class CNNSpectralPath(nn.Module):
    """CNN spectral branch over mel spectrograms."""

    def __init__(self, n_mels: int = 128, output_dim: int = 256):
        super().__init__()
        self.output_dim = output_dim

        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.fc = nn.Sequential(
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, output_dim),
        )

    def forward(self, mel_spec: torch.Tensor) -> torch.Tensor:
        if mel_spec.dim() == 3:
            mel_spec = mel_spec.unsqueeze(1)
        mel_spec = torch.log(mel_spec.clamp(min=1e-9))
        features = self.conv_layers(mel_spec)
        return self.fc(features.flatten(start_dim=1))


class DynamicGatingFusion(nn.Module):
    """Fuse the foundation speech path and the spectral path."""

    def __init__(self, speech_dim: int, cnn_dim: int = 256, output_dim: int = 768):
        super().__init__()
        self.speech_proj = nn.Identity() if speech_dim == output_dim else nn.Linear(speech_dim, output_dim)
        self.cnn_proj = nn.Linear(cnn_dim, output_dim)
        self.gate = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.Sigmoid(),
        )
        self.layer_norm = nn.LayerNorm(output_dim)

    def forward(self, z_speech: torch.Tensor, z_cnn: torch.Tensor) -> torch.Tensor:
        z_speech = self.speech_proj(z_speech)
        z_cnn = self.cnn_proj(z_cnn)
        gate_weights = self.gate(torch.cat([z_speech, z_cnn], dim=-1))
        fused = gate_weights * z_speech + (1.0 - gate_weights) * z_cnn
        return self.layer_norm(fused)


class AudioEncoder(nn.Module):
    """
    Dual-path audio encoder with a Hugging Face speech backbone and a spectral CNN.
    """

    def __init__(
        self,
        wav2vec_model: str = "microsoft/wavlm-large",
        freeze_layers: int = 16,
        n_mels: int = 128,
        hop_length: int = 512,
        sample_rate: int = 16000,
        cnn_output_dim: int = 256,
        output_dim: int = 768,
        spectral_backbone: str = "cnn",
    ):
        super().__init__()
        self.output_dim = output_dim
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.sample_rate = sample_rate
        self.spectral_backbone = spectral_backbone

        self.speech_path = SpeechFoundationPath(
            model_name=wav2vec_model,
            freeze_layers=freeze_layers,
        )
        self.cnn_path = CNNSpectralPath(n_mels=n_mels, output_dim=cnn_output_dim)
        self.gating = DynamicGatingFusion(
            speech_dim=self.speech_path.hidden_size,
            cnn_dim=cnn_output_dim,
            output_dim=output_dim,
        )

        self.classifier = None
        self._mel_transform_module = None

    def _get_mel_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        import torchaudio.transforms as AT

        if self._mel_transform_module is None:
            self._mel_transform_module = AT.MelSpectrogram(
                sample_rate=self.sample_rate,
                n_fft=1024,
                hop_length=self.hop_length,
                n_mels=self.n_mels,
                power=2.0,
            ).to(waveform.device)

        mel_spec = self._mel_transform_module(waveform)
        return mel_spec.unsqueeze(1)

    def add_classifier(self, num_classes: int):
        self.classifier = nn.Sequential(
            nn.Linear(self.output_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(
        self,
        waveform: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> dict[str, torch.Tensor]:
        z_speech = self.speech_path(waveform, attention_mask)
        z_cnn = self.cnn_path(self._get_mel_spectrogram(waveform))
        z_audio = self.gating(z_speech, z_cnn)

        result = {"embedding": z_audio}
        if return_features:
            result["speech_features"] = z_speech
            result["cnn_features"] = z_cnn
        if self.classifier is not None:
            result["logits"] = self.classifier(z_audio)
        return result


class AudioEncoderLite(nn.Module):
    """Lightweight tabular-audio encoder for pre-extracted features."""

    def __init__(self, input_dim: int = 22, output_dim: int = 768, hidden_dim: int = 256):
        super().__init__()
        self.output_dim = output_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )
        self.classifier = None

    def add_classifier(self, num_classes: int):
        self.classifier = nn.Sequential(
            nn.Linear(self.output_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        embedding = self.encoder(features)
        result = {"embedding": embedding}
        if self.classifier is not None:
            result["logits"] = self.classifier(embedding)
        return result
