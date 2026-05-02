"""
NeuroAid vision encoder.

This version supports stronger transfer-learning backbones:
- DINOv2 for frame-level image features
- VideoMAE for clip-level video features
- Existing ResNet50 / R(2+1)D paths for compatibility
"""

from typing import Optional

import torch
import torch.nn as nn


class R2Plus1DBackbone(nn.Module):
    """Torchvision R(2+1)D backbone for clip features."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        import torchvision.models.video as video_models

        weights = video_models.R2Plus1D_18_Weights.DEFAULT if pretrained else None
        backbone = video_models.r2plus1d_18(weights=weights)
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.pool = nn.AdaptiveAvgPool3d((None, 1, 1))
        self.hidden_size = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        features = self.pool(features).squeeze(-1).squeeze(-1)
        return features.permute(0, 2, 1)


class VideoMAEBackbone(nn.Module):
    """Hugging Face VideoMAE clip encoder."""

    def __init__(self, model_name: str = "MCG-NJU/videomae-base-short"):
        super().__init__()
        from transformers import VideoMAEModel

        self.model = VideoMAEModel.from_pretrained(model_name)
        self.hidden_size = self.model.config.hidden_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input expected by HF VideoMAE: (B, T, C, H, W)
        outputs = self.model(pixel_values=x.permute(0, 2, 1, 3, 4))
        cls_tokens = outputs.last_hidden_state[:, 0]
        return cls_tokens.unsqueeze(1)


class SpatioTemporalCNN(nn.Module):
    """Configurable video backbone."""

    def __init__(
        self,
        pretrained: bool = True,
        feature_dim: int = 512,
        backbone_name: str = "r2plus1d_18",
    ):
        super().__init__()
        self.feature_dim = feature_dim

        if "videomae" in backbone_name.lower():
            self.backbone = VideoMAEBackbone(model_name=backbone_name)
        else:
            self.backbone = R2Plus1DBackbone(pretrained=pretrained)

        hidden_size = getattr(self.backbone, "hidden_size", feature_dim)
        self.project = nn.Identity() if hidden_size == feature_dim else nn.Linear(hidden_size, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.project(features)


class ResNet50FaceBackbone(nn.Module):
    """ResNet50 frame encoder via timm."""

    def __init__(self, pretrained: bool = True, num_classes: int = 8):
        super().__init__()
        import timm

        self.backbone = timm.create_model("resnet50", pretrained=pretrained, num_classes=0)
        self.feature_dim = self.backbone.num_features
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        features = self.backbone(x)
        if return_features:
            return features
        return self.classifier(features)


class DinoV2FaceBackbone(nn.Module):
    """DINOv2 image encoder via Hugging Face Transformers."""

    def __init__(self, model_name: str = "facebook/dinov2-large", num_classes: int = 8):
        super().__init__()
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(model_name)
        self.feature_dim = getattr(self.model.config, "hidden_size", 1024)
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        outputs = self.model(pixel_values=x)
        features = outputs.last_hidden_state[:, 0]
        if return_features:
            return features
        return self.classifier(features)


class BiLSTMTemporal(nn.Module):
    """Temporal model over frame/video features plus AU signals."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        output_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.output_proj = nn.Linear(hidden_dim * 2, output_dim)
        self.layer_norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        projected = self.layer_norm(self.output_proj(lstm_out))
        return projected.mean(dim=1)


class VisionEncoder(nn.Module):
    """Clip-level vision encoder with configurable video backbone."""

    def __init__(
        self,
        spatial_dim: int = 512,
        num_aus: int = 17,
        bilstm_hidden: int = 256,
        output_dim: int = 512,
        pretrained: bool = True,
        dropout: float = 0.3,
        video_backbone: str = "r2plus1d_18",
    ):
        super().__init__()
        self.spatial_dim = spatial_dim
        self.num_aus = num_aus
        self.output_dim = output_dim

        self.spatial_cnn = SpatioTemporalCNN(
            pretrained=pretrained,
            feature_dim=spatial_dim,
            backbone_name=video_backbone,
        )
        self.temporal_model = BiLSTMTemporal(
            input_dim=spatial_dim + num_aus,
            hidden_dim=bilstm_hidden,
            output_dim=output_dim,
            dropout=dropout,
        )
        self.au_proj = nn.Sequential(
            nn.Linear(num_aus, num_aus),
            nn.LayerNorm(num_aus),
        )

    def forward(self, video: torch.Tensor, au_sequence: torch.Tensor) -> torch.Tensor:
        spatial_features = self.spatial_cnn(video)
        t_spatial = spatial_features.shape[1]
        t_au = au_sequence.shape[1]

        if t_spatial != t_au:
            au_sequence = torch.nn.functional.interpolate(
                au_sequence.permute(0, 2, 1),
                size=t_spatial,
                mode="nearest-exact",
            ).permute(0, 2, 1)

        combined = torch.cat([spatial_features, self.au_proj(au_sequence)], dim=-1)
        return self.temporal_model(combined)


class VisionEncoderFrameLevel(nn.Module):
    """Frame-level encoder with ResNet50 or DINOv2 backbones."""

    def __init__(
        self,
        num_classes: int = 8,
        pretrained: bool = True,
        backbone_name: str = "facebook/dinov2-large",
    ):
        super().__init__()
        self.backbone_name = backbone_name

        if "dinov2" in backbone_name.lower():
            self.backbone = DinoV2FaceBackbone(model_name=backbone_name, num_classes=num_classes)
        else:
            self.backbone = ResNet50FaceBackbone(pretrained=pretrained, num_classes=num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        return self.backbone(x, return_features=return_features)

    @property
    def feature_dim(self) -> int:
        return self.backbone.feature_dim
