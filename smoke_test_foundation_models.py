"""
Server-side smoke test for the upgraded Hugging Face backbones.

Run this on the training server after dependencies are installed and before
launching long jobs.
"""

import argparse
import sys

import torch

from src.config import config


def test_audio(device: torch.device):
    from src.models.audio_encoder import AudioEncoder

    model = AudioEncoder(
        wav2vec_model=config.audio.wav2vec_model,
        freeze_layers=config.audio.freeze_layers,
        n_mels=config.audio.n_mels,
        hop_length=config.audio.hop_length,
        sample_rate=config.audio.sample_rate,
        output_dim=config.audio.output_dim,
        spectral_backbone=config.audio.spectral_backbone,
    ).to(device)
    waveform = torch.randn(2, config.audio.sample_rate * 4, device=device)
    out = model(waveform, return_features=True)
    print(f"[audio] ok: embedding={tuple(out['embedding'].shape)} speech={tuple(out['speech_features'].shape)}")


def test_frame_vision(device: torch.device):
    from src.models.vision_encoder import VisionEncoderFrameLevel

    model = VisionEncoderFrameLevel(
        num_classes=2,
        pretrained=False,
        backbone_name=config.vision.backbone,
    ).to(device)
    images = torch.randn(2, 3, config.vision.input_size, config.vision.input_size, device=device)
    out = model(images, return_features=True)
    print(f"[vision-frame] ok: features={tuple(out.shape)}")


def test_video_vision(device: torch.device):
    from src.models.vision_encoder import VisionEncoder

    model = VisionEncoder(
        spatial_dim=config.vision.output_dim,
        num_aus=config.vision.num_aus,
        bilstm_hidden=config.vision.bilstm_hidden,
        output_dim=config.vision.output_dim,
        pretrained=False,
        video_backbone=config.vision.video_backbone,
    ).to(device)
    video = torch.randn(1, 3, 8, config.vision.input_size, config.vision.input_size, device=device)
    aus = torch.randn(1, 8, config.vision.num_aus, device=device)
    out = model(video, aus)
    print(f"[vision-video] ok: embedding={tuple(out.shape)}")


def main():
    parser = argparse.ArgumentParser(description="Smoke test HF backbones and core forward passes")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--skip-frame-vision", action="store_true")
    parser.add_argument("--skip-video-vision", action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"Using device: {device}")

    failures = 0
    tests = [
        ("audio", test_audio, args.skip_audio),
        ("frame_vision", test_frame_vision, args.skip_frame_vision),
        ("video_vision", test_video_vision, args.skip_video_vision),
    ]

    for name, fn, skip in tests:
        if skip:
            print(f"[{name}] skipped")
            continue
        try:
            fn(device)
        except Exception as exc:
            failures += 1
            print(f"[{name}] failed: {exc}")

    if failures:
        sys.exit(1)

    print("All requested smoke tests passed.")


if __name__ == "__main__":
    main()
