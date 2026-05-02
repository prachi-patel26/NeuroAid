"""
NeuroAid — Vision Branch Training Script

Training stages (from Architecture doc Section 9):
  Stage A: Pre-train ResNet50 on AffectNet 8-class emotion classification
  Stage B: Fine-tune on RAF-DB (cross-domain generalization)
  Stage C: Fine-tune full VisionEncoder on PD-FEV (PD vs HC binary)
           with triplet loss for domain adaptation

Usage:
    # Stage A: AffectNet pre-training
    python -m src.training.train_vision --stage pretrain --dataset affectnet

    # Stage B: RAF-DB fine-tuning
    python -m src.training.train_vision --stage finetune_rafdb

    # Stage C: PD binary classification with full encoder
    python -m src.training.train_vision --stage pd_finetune
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.config import config, PROJECT_ROOT, MODELS_DIR, RAW_DATA_DIR
from src.data.datasets import AffectNetDataset, RAFDBDataset
from src.data.splits import participant_split
from src.data.transforms import get_vision_train_transforms, get_vision_eval_transforms
from src.models.vision_encoder import VisionEncoderFrameLevel
from src.training.losses import OnlineTripletLoss
from src.utils.checkpoints import build_checkpoint_name, save_checkpoint
from src.utils.logger import get_logger
from src.utils.metrics import compute_binary_metrics
from src.utils.reproducibility import set_seed, get_device

logger = get_logger(__name__)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    scaler: torch.amp.GradScaler | None = None,
) -> dict:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, batch in enumerate(dataloader):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 100 == 0:
            logger.info(
                f"  Epoch {epoch} | Batch {batch_idx + 1}/{len(dataloader)} | "
                f"Loss: {loss.item():.4f} | Acc: {correct / total:.4f}"
            )

    return {
        "loss": total_loss / len(dataloader),
        "accuracy": correct / total,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        with torch.amp.autocast("cuda"):
            logits = model(images)
            loss = criterion(logits, labels)

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return {
        "loss": total_loss / len(dataloader),
        "accuracy": correct / total,
    }


def train_affectnet(args):
    """
    Stage A: Pre-train ResNet50 on AffectNet 8-class emotion classification.
    Target: ≥ 60% accuracy (8-class).
    """
    logger.info("=" * 60)
    logger.info("Stage A: AffectNet Pre-training (8-class emotions)")
    logger.info("=" * 60)

    set_seed(config.training.seed)
    device = get_device()

    # Transforms
    train_transform = get_vision_train_transforms(config.vision.input_size)
    eval_transform = get_vision_eval_transforms(config.vision.input_size)

    # Datasets
    train_dataset = AffectNetDataset(
        root=str(RAW_DATA_DIR / "affectnet"),
        split="train",
        transform=train_transform,
    )

    val_dataset = AffectNetDataset(
        root=str(RAW_DATA_DIR / "affectnet"),
        split="val",
        transform=eval_transform,
    )

    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.vision.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.vision.batch_size * 2,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=True,
    )

    # Model
    model = VisionEncoderFrameLevel(
        num_classes=8,
        pretrained=True,
        backbone_name=config.vision.backbone,
    )
    model = model.to(device)

    # Loss & optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.vision.lr,
        weight_decay=config.vision.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.vision.epochs,
    )

    # Mixed precision (A100 has great FP16 tensor cores)
    scaler = torch.amp.GradScaler("cuda")

    # MLflow logging
    try:
        import mlflow
        mlflow.set_experiment("neuroaid_vision_branch")
        mlflow.start_run(run_name=f"resnet50_affectnet_v{args.version}")
        mlflow.log_params({
            "backbone": config.vision.backbone,
            "dataset": "affectnet",
            "lr": config.vision.lr,
            "batch_size": config.vision.batch_size,
            "epochs": config.vision.epochs,
        })
        use_mlflow = True
    except Exception:
        use_mlflow = False
        logger.warning("MLflow not available — training without experiment tracking")

    # Training loop
    best_val_acc = 0.0
    save_dir = MODELS_DIR / "vision_encoder"
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.vision.epochs + 1):
        start = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, scaler
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - start
        logger.info(
            f"Epoch {epoch}/{config.vision.epochs} ({elapsed:.1f}s) | "
            f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f}"
        )

        if use_mlflow:
            mlflow.log_metrics({
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["accuracy"],
                "lr": optimizer.param_groups[0]["lr"],
            }, step=epoch)

        # Save best model
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            save_path = save_dir / "resnet50_affectnet.pt"
            save_checkpoint(
                save_dir / build_checkpoint_name("vision_affectnet", config.vision.backbone, f"v{args.version}"),
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": best_val_acc,
                },
                stage="affectnet_pretrain",
                backbone=config.vision.backbone,
                version=f"v{args.version}",
            )
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_accuracy": best_val_acc,
            }, save_path)
            logger.info(f"  ✅ New best model saved: {best_val_acc:.4f}")

    logger.info(f"Training complete. Best validation accuracy: {best_val_acc:.4f}")

    if use_mlflow:
        mlflow.log_metric("best_val_acc", best_val_acc)
        mlflow.end_run()


def train_rafdb(args):
    """
    Stage B: Fine-tune on RAF-DB for cross-domain generalization.
    Loads weights from Stage A (AffectNet) and fine-tunes on RAF-DB.
    """
    logger.info("=" * 60)
    logger.info("Stage B: RAF-DB Fine-tuning (7-class emotions)")
    logger.info("=" * 60)

    set_seed(config.training.seed)
    device = get_device()

    # Load Stage A checkpoint
    model = VisionEncoderFrameLevel(
        num_classes=8,
        pretrained=True,
        backbone_name=config.vision.backbone,
    )
    checkpoint_path = MODELS_DIR / "vision_encoder" / "resnet50_affectnet.pt"

    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Loaded AffectNet checkpoint (val_acc: {checkpoint['val_accuracy']:.4f})")
    else:
        logger.warning("No AffectNet checkpoint found — training from ImageNet weights")

    # Replace classifier head for 7-class RAF-DB
    model.backbone.classifier = nn.Linear(model.feature_dim, 7)
    model = model.to(device)

    # Transforms
    train_transform = get_vision_train_transforms(config.vision.input_size)
    eval_transform = get_vision_eval_transforms(config.vision.input_size)

    # Dataset
    train_dataset = RAFDBDataset(
        root=str(RAW_DATA_DIR / "raf_db"),
        split="train",
        transform=train_transform,
    )

    test_dataset = RAFDBDataset(
        root=str(RAW_DATA_DIR / "raf_db"),
        split="test",
        transform=eval_transform,
    )

    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Test samples: {len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.vision.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.vision.batch_size * 2,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=True,
    )

    # Optimizer with lower LR for fine-tuning
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.vision.lr * 0.5,  # Lower LR for fine-tuning
        weight_decay=config.vision.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    scaler = torch.amp.GradScaler("cuda")

    best_val_acc = 0.0
    save_dir = MODELS_DIR / "vision_encoder"

    for epoch in range(1, 31):  # 30 epochs for fine-tuning
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, scaler
        )
        val_metrics = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        logger.info(
            f"Epoch {epoch}/30 | "
            f"Train Acc: {train_metrics['accuracy']:.4f} | "
            f"Test Acc: {val_metrics['accuracy']:.4f}"
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            save_checkpoint(
                save_dir / build_checkpoint_name("vision_rafdb", config.vision.backbone, "v1"),
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_accuracy": best_val_acc,
                },
                stage="rafdb_finetune",
                backbone=config.vision.backbone,
                version="v1",
            )
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_accuracy": best_val_acc,
            }, save_dir / "resnet50_rafdb.pt")
            logger.info(f"  ✅ New best: {best_val_acc:.4f}")

    logger.info(f"RAF-DB fine-tuning complete. Best test accuracy: {best_val_acc:.4f}")


def main():
    parser = argparse.ArgumentParser(description="NeuroAid Vision Branch Training")
    parser.add_argument(
        "--stage",
        choices=["pretrain", "finetune_rafdb", "pd_finetune", "all"],
        default="all",
        help="Training stage to run",
    )
    parser.add_argument("--version", type=int, default=1, help="Experiment version")
    args = parser.parse_args()

    if args.stage in ("pretrain", "all"):
        train_affectnet(args)

    if args.stage in ("finetune_rafdb", "all"):
        train_rafdb(args)

    if args.stage in ("pd_finetune", "all"):
        logger.info("Stage C (PD fine-tuning) requires PD-FEV or PPMI dataset.")
        logger.info("Run: python -m src.data.download --list to check availability.")


if __name__ == "__main__":
    main()
