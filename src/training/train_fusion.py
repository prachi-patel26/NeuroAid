"""
NeuroAid — Fusion Training Script

Trains the full multimodal pipeline end-to-end:
    Vision Encoder + Audio Encoder + Behavioral Encoder
        → Cross-Modal Attention Transformer (CMAT)
        → Multi-label output classifier

Training strategy (from Architecture doc Section 9.3):
  1. Load pre-trained modality encoders (Phase 2-4 checkpoints)
  2. Freeze encoders initially, train only fusion + classifier
  3. Gradually unfreeze encoders with lower learning rates
  4. Apply modality dropout (p=0.15) throughout
  5. Multi-task loss: BCE per disorder + triplet + calibration

Usage:
    python -m src.training.train_fusion --phase frozen
    python -m src.training.train_fusion --phase end2end
    python -m src.training.train_fusion --phase calibrate
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset

from src.config import config, MODELS_DIR, RAW_DATA_DIR
from src.models.fusion import NeuroAidModel
from src.training.losses import MultiTaskLoss
from src.utils.checkpoints import build_checkpoint_name, save_checkpoint
from src.utils.logger import get_logger
from src.utils.metrics import compute_all_disorder_metrics, expected_calibration_error
from src.utils.reproducibility import set_seed, get_device
from src.data.datasets import (
    UCIParkinsonDataset,
    ItalianPDVoiceDataset,
    FigsharePDVoiceDataset,
    DAICWOZDataset,
    DepVidMoodDataset,
    BehavioralDataset,
)
from src.models.audio_encoder import AudioEncoder, AudioEncoderLite
from src.models.vision_encoder import VisionEncoderFrameLevel
from src.models.behavioral_encoder import BehavioralEncoder

logger = get_logger(__name__)


def _infer_behavioral_encoder_dims(checkpoint: dict) -> tuple[int, int, int]:
    """Infer BehavioralEncoder dimensions from a saved state dict/checkpoint."""
    if "input_dim" in checkpoint:
        input_dim = int(checkpoint["input_dim"])
    else:
        input_dim = int(checkpoint["model_state_dict"]["encoder.0.weight"].shape[1])

    hidden_half = int(checkpoint["model_state_dict"]["encoder.0.weight"].shape[0])
    hidden_dim = hidden_half * 2
    output_dim = int(checkpoint["model_state_dict"]["encoder.4.weight"].shape[0])
    return input_dim, hidden_dim, output_dim


def train_frozen_fusion(args):
    """
    Phase 1: Train fusion + classifier with frozen encoders.
    Fastest convergence — learns cross-modal interactions first.
    """
    logger.info("=" * 60)
    logger.info("Fusion Training Phase 1: Frozen Encoders")
    logger.info("=" * 60)

    set_seed(config.training.seed)
    device = get_device()

    # W&B is managed by the outer orchestrator. Disable it in this subprocess to avoid
    # nested-run/preinit issues and keep fusion training deterministic.
    use_wandb = False

    # Build model
    model = NeuroAidModel(
        vision_dim=config.vision.output_dim,
        audio_dim=config.audio.output_dim,
        behavioral_dim=config.behavioral.output_dim,
        fusion_d_model=config.fusion.d_model,
        fusion_heads=config.fusion.n_heads,
        fusion_layers=config.fusion.n_layers,
        fusion_dropout=config.fusion.dropout,
        modality_dropout=config.fusion.modality_dropout,
    ).to(device)

    # Multi-task loss
    criterion = MultiTaskLoss(
        lambda_pd=1.0,
        lambda_dep=1.0,
        lambda_mci=1.0,
        lambda_reg=0.1,
        lambda_cal=0.05,
    )

    # Only train fusion + classifier parameters
    fusion_params = (
        list(model.projector.parameters())
        + list(model.fusion.parameters())
        + list(model.classifier.parameters())
        + list(model.audio_fallback.parameters())
        + list(model.vision_fallback.parameters())
        + list(model.behavioral_fallback.parameters())
    )

    optimizer = torch.optim.AdamW(
        fusion_params,
        lr=config.fusion.lr,
        weight_decay=config.fusion.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.fusion.epochs
    )
    scaler = torch.amp.GradScaler("cuda")

    # MLflow logging
    try:
        import mlflow
        mlflow.set_experiment("neuroaid_fusion")
        mlflow.start_run(run_name=f"fusion_frozen_v{args.version}")
        mlflow.log_params({
            "phase": "frozen",
            "d_model": config.fusion.d_model,
            "n_layers": config.fusion.n_layers,
            "n_heads": config.fusion.n_heads,
            "modality_dropout": config.fusion.modality_dropout,
            "lr": config.fusion.lr,
        })
        use_mlflow = True
    except Exception:
        use_mlflow = False

    save_dir = MODELS_DIR / "fusion"
    save_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"Trainable parameters: {sum(p.numel() for p in fusion_params):,}")

    # Load multimodal datasets
    train_loader = _build_multimodal_loader(args.data_root, device)
    frozen_encoders = _load_frozen_encoders(device)

    if train_loader is None:
        logger.info("No real multimodal data available. Use --synthetic for pipeline validation.")
        if args.synthetic:
            _train_with_synthetic(model, criterion, optimizer, scheduler, scaler,
                                  device, save_dir, config.fusion.epochs, use_mlflow, use_wandb)
        else:
            logger.warn("Skipping training - no data provided.")
        if use_mlflow:
            mlflow.end_run()
        return

    logger.info(f"Training on {len(train_loader)} batches per epoch")

    _train_with_real_data(
        model, criterion, optimizer, scheduler, scaler,
        train_loader, frozen_encoders, device, save_dir, config.fusion.epochs, use_mlflow, use_wandb
    )

    if use_mlflow:
        mlflow.end_run()


def _build_multimodal_loader(data_root: Path, device):
    """
    Build DataLoader that yields multimodal batches.
    Returns None if no real data is available.
    """
    batch_size = config.fusion.batch_size
    num_workers = config.training.num_workers

    # Try to load available datasets
    audio_datasets = []
    vision_datasets = []
    behavioral_datasets = []

    # Audio datasets
    italian_pd_path = data_root / "italian_pd_voice"
    if italian_pd_path.exists():
        try:
            italian_ds = ItalianPDVoiceDataset(str(italian_pd_path), split="train")
            if italian_ds.is_tabular:
                logger.warning("  [Fusion] Italian PD Voice is tabular in this environment; skipping for fusion training.")
            elif len(italian_ds) > 0:
                audio_datasets.append(italian_ds)
                logger.info(f"  [Fusion] Italian PD Voice: {len(italian_ds)} samples")
        except Exception as e:
            logger.warning(f"  [Fusion] Failed to load Italian PD: {e}")

    figshare_pd_path = data_root / "figshare_pd_voice"
    if figshare_pd_path.exists():
        try:
            figshare_ds = FigsharePDVoiceDataset(str(figshare_pd_path), split="train")
            if len(figshare_ds) > 0:
                audio_datasets.append(figshare_ds)
                logger.info(f"  [Fusion] Figshare PD Voice: {len(figshare_ds)} samples")
        except Exception as e:
            logger.warning(f"  [Fusion] Failed to load Figshare PD: {e}")

    # Vision datasets
    depvidmood_path = data_root / "depvidmood"
    if depvidmood_path.exists():
        try:
            depvid_ds = DepVidMoodDataset(str(depvidmood_path), split="train", binary=True)
            if len(depvid_ds) > 0:
                vision_datasets.append(depvid_ds)
                logger.info(f"  [Fusion] DepVidMood: {len(depvid_ds)} samples")
        except Exception as e:
            logger.warning(f"  [Fusion] Failed to load DepVidM: {e}")

    # Behavioral datasets
    for behavioral_name in ["behavioral_collected", "nqmitcsxpd", "tappy"]:
        behavioral_path = data_root / behavioral_name
        if not behavioral_path.exists():
            continue
        try:
            if behavioral_name == "behavioral_collected":
                behav_ds = BehavioralDataset(str(behavioral_path), split="train")
            else:
                from src.data.datasets import NeuroQWERTYDataset, TappyDataset

                dataset_cls = NeuroQWERTYDataset if behavioral_name == "nqmitcsxpd" else TappyDataset
                behav_ds = dataset_cls(str(behavioral_path), split="train")
            if len(behav_ds) > 0:
                behavioral_datasets.append(behav_ds)
                logger.info(f"  [Fusion] {behavioral_name}: {len(behav_ds)} samples")
        except Exception as e:
            logger.warning(f"  [Fusion] Failed to load {behavioral_name}: {e}")

    # Need at least some real data
    if not (audio_datasets or vision_datasets or behavioral_datasets):
        return None

    # For now, use audio as primary modality (most mature datasets)
    # TODO: Implement proper multimodal collator to align samples across modalities
    if audio_datasets:
        combined_audio = ConcatDataset(audio_datasets)
        return DataLoader(
            combined_audio,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=_multimodal_collate,
            pin_memory=True,
        )
    elif vision_datasets:
        return DataLoader(
            vision_datasets[0],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
    elif behavioral_datasets:
        return DataLoader(
            behavioral_datasets[0],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

    return None


def _multimodal_collate(batch):
    """
    Collate function for multimodal batches.
    Handles variable modality availability per sample.
    """
    audio_batch = []
    vision_batch = []
    behavioral_batch = []
    labels = []
    pids = []

    for sample in batch:
        if "audio" in sample:
            audio_batch.append(sample["audio"])
        if "frames" in sample:
            vision_batch.append(sample["frames"])
        if "features" in sample:
            behavioral_batch.append(sample["features"])
        labels.append(sample["label"])
        pids.append(sample["participant_id"])

    result = {
        "labels": torch.stack(labels),
        "participant_ids": pids,
    }

    if audio_batch:
        result["audio"] = torch.nn.utils.rnn.pad_sequence(
            [audio.squeeze(0) for audio in audio_batch],
            batch_first=True,
            padding_value=0,
        )
    if vision_batch:
        result["vision"] = torch.stack(vision_batch)
    if behavioral_batch:
        result["behavioral"] = torch.stack(behavioral_batch)

    return result


def _load_frozen_encoders(device):
    """Load modality encoders for embedding extraction during frozen fusion training."""
    encoders = {}

    audio_encoder = AudioEncoder(
        wav2vec_model=config.audio.wav2vec_model,
        freeze_layers=config.audio.freeze_layers,
        n_mels=config.audio.n_mels,
        hop_length=config.audio.hop_length,
        sample_rate=config.audio.sample_rate,
        output_dim=config.audio.output_dim,
        spectral_backbone=config.audio.spectral_backbone,
    )
    audio_ckpts = [
        MODELS_DIR / "audio_encoder" / "audio_encoder_daic__microsoft_wavlm-large__v1.pt",
        MODELS_DIR / "audio_encoder" / "audio_lite_uci__mlp__v1.pt",
        MODELS_DIR / "audio_encoder" / "audio_figshare_pd.pt",
        MODELS_DIR / "audio_encoder" / "audio_italian_pd.pt",
        MODELS_DIR / "audio_encoder" / "audio_encoder_daic.pt",
    ]
    audio_ckpt = next((p for p in audio_ckpts if p.exists()), None)
    if audio_ckpt is not None:
        ckpt = torch.load(audio_ckpt, map_location=device, weights_only=True)
        audio_encoder.load_state_dict(ckpt["model_state_dict"], strict=False)
        logger.info(f"  [Fusion] Loaded audio encoder checkpoint: {audio_ckpt.name}")
    else:
        logger.warning("  [Fusion] No trained audio encoder checkpoint found; using base audio encoder weights.")
    audio_encoder.eval().to(device)
    for param in audio_encoder.parameters():
        param.requires_grad = False
    encoders["audio"] = audio_encoder

    vision_encoder = VisionEncoderFrameLevel(
        num_classes=2,
        pretrained=False,
        backbone_name=config.vision.backbone,
    )
    vision_ckpts = [
        MODELS_DIR / "vision_encoder" / "vision_rafdb__facebook_dinov2-large__v1.pt",
        MODELS_DIR / "vision_encoder" / "vision_affectnet__facebook_dinov2-large__v1.pt",
        MODELS_DIR / "vision_encoder" / "vision_depvidmood.pt",
        MODELS_DIR / "vision_encoder" / "resnet50_rafdb.pt",
        MODELS_DIR / "vision_encoder" / "resnet50_affectnet.pt",
    ]
    vision_ckpt = next((p for p in vision_ckpts if p.exists()), None)
    if vision_ckpt is not None:
        ckpt = torch.load(vision_ckpt, map_location=device, weights_only=True)
        vision_encoder.load_state_dict(ckpt["model_state_dict"], strict=False)
        logger.info(f"  [Fusion] Loaded vision encoder checkpoint: {vision_ckpt.name}")
    else:
        logger.warning("  [Fusion] No trained vision checkpoint found; using randomly initialized frame encoder.")
    vision_encoder.eval().to(device)
    for param in vision_encoder.parameters():
        param.requires_grad = False
    encoders["vision"] = vision_encoder

    behavioral_ckpts = [
        MODELS_DIR / "behavioral_encoder" / "behavioral_ppmi.pt",
        MODELS_DIR / "behavioral_encoder" / "behavioral_encoder.pt",
    ]
    behavioral_ckpt = next((p for p in behavioral_ckpts if p.exists()), None)

    if behavioral_ckpt is not None:
        ckpt = torch.load(behavioral_ckpt, map_location=device, weights_only=True)
        input_dim, behavioral_hidden, output_dim = _infer_behavioral_encoder_dims(ckpt)
        behavioral_encoder = BehavioralEncoder(
            input_dim=input_dim,
            hidden_dim=behavioral_hidden,
            output_dim=output_dim,
            dropout=config.behavioral.dropout,
        )
        behavioral_encoder.load_state_dict(ckpt["model_state_dict"], strict=False)
        logger.info(
            f"  [Fusion] Loaded behavioral encoder checkpoint: {behavioral_ckpt.name} "
            f"(input_dim={input_dim}, output_dim={output_dim})"
        )
    else:
        behavioral_hidden = max(config.behavioral.mlp_layers) if config.behavioral.mlp_layers else config.behavioral.output_dim
        behavioral_encoder = BehavioralEncoder(
            input_dim=config.behavioral.feature_dim,
            hidden_dim=behavioral_hidden,
            output_dim=config.behavioral.output_dim,
            dropout=config.behavioral.dropout,
        )
        logger.warning("  [Fusion] No trained behavioral checkpoint found; using current behavioral encoder weights.")
    behavioral_encoder.eval().to(device)
    for param in behavioral_encoder.parameters():
        param.requires_grad = False
    encoders["behavioral"] = behavioral_encoder

    return encoders


def _extract_modality_embeddings(batch, encoders, device):
    """Convert raw batch inputs into frozen modality embeddings."""
    z_audio = None
    z_vision = None
    z_behavioral = None

    with torch.no_grad():
        if "audio" in batch:
            audio = batch["audio"].to(device)
            z_audio = encoders["audio"](audio)["embedding"]

        if "vision" in batch:
            frames = batch["vision"].to(device)  # (B, T, C, H, W)
            B, T, C, H, W = frames.shape
            flat_frames = frames.view(B * T, C, H, W)
            frame_features = encoders["vision"](flat_frames, return_features=True)
            frame_features = frame_features.view(B, T, -1).mean(dim=1)
            z_vision = torch.nn.functional.adaptive_avg_pool1d(
                frame_features.unsqueeze(1),
                config.vision.output_dim,
            ).squeeze(1)

        if "behavioral" in batch:
            behavioral = batch["behavioral"].to(device)
            z_behavioral = encoders["behavioral"](behavioral)["embedding"]

    return z_vision, z_audio, z_behavioral


def _infer_supervision_task(z_vision, z_audio, z_behavioral) -> str:
    """Infer which disorder head should be supervised for the current batch."""
    available = {
        "parkinsons": z_audio is not None,
        "depression": z_vision is not None,
        "cognitive": z_behavioral is not None,
    }
    active = [name for name, present in available.items() if present]
    if len(active) != 1:
        raise ValueError(
            f"Fusion training currently expects a single supervised modality family per batch, got: {active}"
        )
    return active[0]


def _compute_task_specific_loss(predictions, target_labels, task, criterion):
    """Compute loss only for the disorder head supported by the current dataset family."""
    target = target_labels.float()
    zero = torch.tensor(0.0, device=target_labels.device)

    if task == "parkinsons":
        head_loss = criterion.bce(predictions["parkinsons_logit"], target)
        calibration = criterion.calibration(predictions["parkinsons_prob"], target)
    elif task == "depression":
        head_loss = criterion.bce(predictions["depression_logit"], target)
        calibration = criterion.calibration(predictions["depression_prob"], target)
    elif task == "cognitive":
        head_loss = criterion.bce(predictions["cognitive_logit"], target)
        calibration = criterion.calibration(predictions["cognitive_prob"], target)
    else:
        raise ValueError(f"Unknown supervision task: {task}")

    regularization = zero
    if target_labels.unique().numel() > 1:
        regularization = criterion.triplet(predictions["fusion_embedding"], target_labels.long())

    total = head_loss + criterion.lambda_cal * calibration + criterion.lambda_reg * regularization
    return {
        "total": total,
        "parkinsons": head_loss if task == "parkinsons" else zero,
        "depression": head_loss if task == "depression" else zero,
        "cognitive": head_loss if task == "cognitive" else zero,
        "regularization": regularization,
        "calibration": calibration,
        "task": task,
    }


def _train_with_real_data(model, criterion, optimizer, scheduler, scaler,
                          train_loader, frozen_encoders, device, save_dir, n_epochs, use_mlflow, use_wandb):
    """
    Train fusion model with real multimodal data.
    """
    logger.info("Training with REAL multimodal data...")
    logger.info(f"  DataLoader: {len(train_loader)} batches")

    best_val_loss = float("inf")

    for epoch in range(1, n_epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            target_labels = batch["labels"].to(device)
            z_vision, z_audio, z_behavioral = _extract_modality_embeddings(batch, frozen_encoders, device)
            task = _infer_supervision_task(z_vision, z_audio, z_behavioral)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda"):
                predictions = model.forward_with_fallback(z_vision, z_audio, z_behavioral)
                losses = _compute_task_specific_loss(predictions, target_labels, task, criterion)

            scaler.scale(losses["total"]).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += losses["total"].item()
            n_batches += 1

            if batch_idx % 10 == 0:
                logger.debug(
                    f"Epoch {epoch} | Batch {batch_idx}/{len(train_loader)} | "
                    f"Task: {losses['task']} | Loss: {losses['total'].item():.4f}"
                )

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)

        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch}/{n_epochs} | Avg Loss: {avg_loss:.4f}"
            )

            if use_mlflow:
                import mlflow
                mlflow.log_metrics({
                    "total_loss": avg_loss,
                    "epoch": epoch,
                }, step=epoch)

            if avg_loss < best_val_loss:
                best_val_loss = avg_loss
                save_checkpoint(
                    save_dir / build_checkpoint_name("fusion_model", "multimodal_transformer", "v1"),
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "loss": best_val_loss,
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    stage="fusion_real",
                    backbone="multimodal_transformer",
                    version="v1",
                )
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "loss": best_val_loss,
                    "optimizer_state_dict": optimizer.state_dict(),
                }, save_dir / "fusion_model.pt")

    logger.info("Fusion training complete with real data")


def _train_with_synthetic(model, criterion, optimizer, scheduler, scaler,
                          device, save_dir, n_epochs, use_mlflow, use_wandb):
    """
    Train with synthetic data for pipeline validation.
    Ensures the full pipeline runs end-to-end without errors.
    """
    logger.info("Training with SYNTHETIC data for pipeline validation...")

    B = 16  # Batch size
    best_val_loss = float("inf")

    for epoch in range(1, n_epochs + 1):
        model.train()

        # Generate synthetic embeddings (as if encoders produced them)
        z_vision = torch.randn(B, 512, device=device)
        z_audio = torch.randn(B, 768, device=device)
        z_behavioral = torch.randn(B, 128, device=device)

        # Synthetic labels (multi-label, not mutually exclusive)
        target_pd = torch.randint(0, 2, (B,), device=device)
        target_dep = torch.randint(0, 2, (B,), device=device)
        target_mci = torch.randint(0, 2, (B,), device=device)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda"):
            predictions = model(z_vision, z_audio, z_behavioral)
            losses = criterion(
                pred_pd=predictions["parkinsons_logit"],
                pred_dep=predictions["depression_logit"],
                pred_mci=predictions["cognitive_logit"],
                target_pd=target_pd,
                target_dep=target_dep,
                target_mci=target_mci,
                embeddings=predictions["fusion_embedding"],
                disorder_labels=target_pd,  # Use PD as grouping for triplet
            )

        scaler.scale(losses["total"]).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch}/{n_epochs} | "
                f"Total: {losses['total'].item():.4f} | "
                f"PD: {losses['parkinsons'].item():.4f} | "
                f"Dep: {losses['depression'].item():.4f} | "
                f"MCI: {losses['cognitive'].item():.4f} | "
                f"Modality weights: {predictions['modality_weights']}"
            )

            if use_mlflow:
                import mlflow
                mlflow.log_metrics({
                    "total_loss": losses["total"].item(),
                    "pd_loss": losses["parkinsons"].item(),
                    "dep_loss": losses["depression"].item(),
                    "mci_loss": losses["cognitive"].item(),
                }, step=epoch)

            if losses["total"].item() < best_val_loss:
                best_val_loss = losses["total"].item()
                save_checkpoint(
                    save_dir / build_checkpoint_name("fusion_model", "multimodal_transformer", "v1"),
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "loss": best_val_loss,
                    },
                    stage="fusion_synthetic",
                    backbone="multimodal_transformer",
                    version="v1",
                )
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "loss": best_val_loss,
                }, save_dir / "fusion_model.pt")

    logger.info("✅  Synthetic training complete — pipeline validated end-to-end")


def train_end2end(args):
    """
    Phase 2: End-to-end fine-tuning with unfrozen encoders.
    Uses lower LR for encoders, higher for fusion/classifier.
    """
    raise NotImplementedError(
        "Fusion end-to-end fine-tuning is scaffolded but not implemented yet. "
        "Run only the frozen fusion phase for now."
    )


def calibrate_temperatures(args):
    """
    Phase 3: Post-hoc temperature scaling on validation set.
    Optimizes temperature parameters to minimize ECE.

    Target: ECE < 0.05 for all three disorders.
    """
    raise NotImplementedError(
        "Fusion calibration is scaffolded but not implemented yet. "
        "Run only the frozen fusion phase for now."
    )


def main():
    parser = argparse.ArgumentParser(description="NeuroAid Fusion Training")
    parser.add_argument("--phase", choices=["frozen", "end2end", "calibrate", "all"], default="frozen")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data for pipeline validation")
    parser.add_argument("--data-root", type=str, default=str(RAW_DATA_DIR), help="Root directory for datasets")
    args = parser.parse_args()

    # Store data root in args for _build_multimodal_loader
    args.data_root = Path(args.data_root)

    if args.phase in ("frozen", "all"):
        train_frozen_fusion(args)
    if args.phase in ("end2end", "all"):
        train_end2end(args)
    if args.phase in ("calibrate", "all"):
        calibrate_temperatures(args)


if __name__ == "__main__":
    main()
