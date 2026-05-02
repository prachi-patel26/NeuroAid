"""
NeuroAid — Audio Branch Training Script

Training stages (from Architecture doc Section 4.4):
  Stage A: Train on UCI Parkinson's (MDVP features, PD vs HC binary)
           Uses AudioEncoderLite with tabular features.

  Stage B: Train full AudioEncoder on DAIC-WOZ/E-DAIC audio (depression detection)
           Uses Wav2Vec 2.0 + CNN Spectral + Dynamic Gating.
           Applies SALR (Speaker-Agnostic Latent Regularisation).

  Stage C: Fine-tune on multi-task (PD severity + depression + MCI)
           Uses combined data from all audio sources.

Usage:
    # Stage A: UCI Parkinson's (tabular features)
    python -m src.training.train_audio --stage uci_parkinsons

    # Stage B: DAIC-WOZ depression detection with SALR
    python -m src.training.train_audio --stage daic_woz

    # All stages
    python -m src.training.train_audio --stage all
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.config import config, MODELS_DIR, RAW_DATA_DIR
from src.data.datasets import UCIParkinsonDataset, DAICWOZDataset
from src.data.splits import participant_split, leave_one_speaker_out_cv
from src.models.audio_encoder import AudioEncoder, AudioEncoderLite
from src.training.losses import SALRLoss
from src.utils.checkpoints import build_checkpoint_name, save_checkpoint
from src.utils.logger import get_logger
from src.utils.metrics import compute_binary_metrics
from src.utils.reproducibility import set_seed, get_device

logger = get_logger(__name__)


def train_uci_parkinsons(args):
    """
    Stage A: Train AudioEncoderLite on UCI Parkinson's MDVP features.
    Binary classification: PD (1) vs Healthy (0).

    Uses participant-level splitting (31 subjects → ~22 train, 4 val, 5 test).
    Target: AUC ≥ 0.90 (literature baseline with SVM on same features).
    """
    logger.info("=" * 60)
    logger.info("Stage A: UCI Parkinson's — AudioEncoderLite Training")
    logger.info("=" * 60)

    set_seed(config.training.seed)
    device = get_device()

    # Load dataset
    dataset = UCIParkinsonDataset(root=str(RAW_DATA_DIR / "uci_parkinsons"))
    logger.info(f"Loaded {len(dataset)} samples from UCI Parkinson's")

    # Participant-level split
    participant_ids = dataset.get_participant_ids()
    labels = dataset.get_labels()
    splits = participant_split(participant_ids, labels, test_size=0.2, val_size=0.15, stratify=True)

    train_set = Subset(dataset, splits["train"])
    val_set = Subset(dataset, splits["val"])
    test_set = Subset(dataset, splits["test"])

    logger.info(f"Split: {len(train_set)} train | {len(val_set)} val | {len(test_set)} test")
    logger.info(f"Participants: {len(splits['train_participants'])} train | "
                f"{len(splits['val_participants'])} val | {len(splits['test_participants'])} test")

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False)

    # Model — 22 MDVP features → 768-dim embedding → 2 classes
    model = AudioEncoderLite(input_dim=22, output_dim=768, hidden_dim=256)
    model.add_classifier(num_classes=2)
    model = model.to(device)

    # Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

    # MLflow
    try:
        import mlflow
        mlflow.set_experiment("neuroaid_audio_branch")
        mlflow.start_run(run_name="uci_parkinsons_lite")
        use_mlflow = True
    except Exception:
        use_mlflow = False

    # Training loop
    best_val_auc = 0.0
    save_dir = MODELS_DIR / "audio_encoder"
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, 101):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            features = batch["features"].to(device)
            labels_batch = batch["label"].to(device)

            optimizer.zero_grad()
            result = model(features)
            loss = criterion(result["logits"], labels_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        # Validation
        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for batch in val_loader:
                    features = batch["features"].to(device)
                    result = model(features)
                    probs = torch.softmax(result["logits"], dim=1)[:, 1]
                    all_preds.extend(probs.cpu().numpy())
                    all_labels.extend(batch["label"].numpy())

            metrics = compute_binary_metrics(
                np.array(all_labels), np.array(all_preds), threshold=0.5
            )

            logger.info(
                f"Epoch {epoch}/100 | Loss: {train_loss/len(train_loader):.4f} | "
                f"Val AUC: {metrics['auc_roc']:.4f} | F1: {metrics['f1']:.4f} | "
                f"Acc: {metrics['accuracy']:.4f}"
            )

            if use_mlflow:
                mlflow.log_metrics({
                    "train_loss": train_loss / len(train_loader),
                    "val_auc": metrics["auc_roc"],
                    "val_f1": metrics["f1"],
                    "val_accuracy": metrics["accuracy"],
                }, step=epoch)

            if metrics["auc_roc"] > best_val_auc:
                best_val_auc = metrics["auc_roc"]
                ckpt_name = build_checkpoint_name("audio_lite_uci", "mlp", "v1")
                save_checkpoint(save_dir / ckpt_name, {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_auc": best_val_auc,
                    "val_metrics": metrics,
                }, stage="uci_parkinsons", backbone="mlp", version="v1")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_auc": best_val_auc,
                    "val_metrics": metrics,
                }, save_dir / "audio_lite_uci.pt")
                logger.info(f"  ✅ New best model: AUC={best_val_auc:.4f}")

    # Test evaluation
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            features = batch["features"].to(device)
            result = model(features)
            probs = torch.softmax(result["logits"], dim=1)[:, 1]
            all_preds.extend(probs.cpu().numpy())
            all_labels.extend(batch["label"].numpy())

    test_metrics = compute_binary_metrics(np.array(all_labels), np.array(all_preds))
    logger.info(f"\n{'='*40}")
    logger.info(f"TEST RESULTS (UCI Parkinson's)")
    logger.info(f"  AUC-ROC:     {test_metrics['auc_roc']:.4f}")
    logger.info(f"  F1:          {test_metrics['f1']:.4f}")
    logger.info(f"  Accuracy:    {test_metrics['accuracy']:.4f}")
    logger.info(f"  Sensitivity: {test_metrics['sensitivity']:.4f}")
    logger.info(f"  Specificity: {test_metrics['specificity']:.4f}")
    logger.info(f"{'='*40}\n")

    if use_mlflow:
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.end_run()


def train_daic_woz_salr(args):
    """
    Stage B: Train full AudioEncoder on DAIC-WOZ with SALR.

    Uses Speaker-Agnostic Latent Regularisation to prevent
    the model from learning speaker identity instead of depression markers.

    Requires DAIC-WOZ audio data to be available.
    """
    logger.info("=" * 60)
    logger.info("Stage B: DAIC-WOZ — AudioEncoder with SALR")
    logger.info("=" * 60)

    set_seed(config.training.seed)
    device = get_device()

    # Check dataset availability
    daic_path = RAW_DATA_DIR / "daic_woz"
    if not daic_path.exists() or not any(daic_path.iterdir()):
        logger.warning("DAIC-WOZ dataset not available. Skipping Stage B.")
        logger.info("Apply for access at: https://dcapswoz.ict.usc.edu/")
        return

    # Load dataset
    dataset = DAICWOZDataset(root=str(daic_path), modality="audio")
    logger.info(f"Loaded {len(dataset)} sessions from DAIC-WOZ")

    # Participant-level split
    participant_ids = dataset.get_participant_ids()
    labels_array = dataset.get_labels()
    splits = participant_split(participant_ids, labels_array, test_size=0.2, val_size=0.15, stratify=True)

    train_set = Subset(dataset, splits["train"])
    val_set = Subset(dataset, splits["val"])
    test_set = Subset(dataset, splits["test"])

    logger.info(f"Split: {len(train_set)} train | {len(val_set)} val | {len(test_set)} test")

    from src.preprocessing.audio_preprocess import AudioPreprocessor
    preprocessor = AudioPreprocessor()

    # Model
    model = AudioEncoder(
        wav2vec_model=config.audio.wav2vec_model,  # "facebook/wav2vec2-base"
        freeze_layers=config.audio.freeze_layers,
        n_mels=config.audio.n_mels,
        hop_length=config.audio.hop_length,
        sample_rate=config.audio.sample_rate,
        output_dim=768,
        spectral_backbone=config.audio.spectral_backbone,
    )
    model.add_classifier(num_classes=2)
    model = model.to(device)

    # SALR Loss
    salr_criterion = SALRLoss(
        epsilon=config.audio.salr_epsilon,
        gamma=1.0,
        margin=0.3,
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.audio.lr,
        weight_decay=config.audio.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.audio.epochs)
    scaler = torch.amp.GradScaler("cuda")

    save_dir = MODELS_DIR / "audio_encoder"
    best_val_auc = 0.0

    for epoch in range(1, config.audio.epochs + 1):
        model.train()
        epoch_loss = 0.0

        for batch in DataLoader(train_set, batch_size=config.audio.batch_size, shuffle=True):
            if "audio" not in batch:
                continue

            waveform = batch["audio"].to(device)  # (B, N)
            labels_batch = batch["label"].to(device)

            # Create numeric speaker IDs
            pid_list = batch["participant_id"]
            unique_pids = list(set(pid_list))
            speaker_ids = torch.tensor(
                [unique_pids.index(p) for p in pid_list],
                device=device,
            )

            optimizer.zero_grad()

            with torch.amp.autocast("cuda"):
                result = model(waveform, return_features=True)
                losses = salr_criterion(
                    embeddings=result["embedding"],
                    logits=result["logits"],
                    labels=labels_batch,
                    speaker_ids=speaker_ids,
                )

            scaler.scale(losses["total"]).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += losses["total"].item()

        scheduler.step()

        # Validation
        if epoch % 5 == 0:
            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for batch in DataLoader(val_set, batch_size=config.audio.batch_size):
                    if "audio" not in batch:
                        continue
                    waveform = batch["audio"].to(device)
                    result = model(waveform)
                    probs = torch.softmax(result["logits"], dim=1)[:, 1]
                    all_preds.extend(probs.cpu().numpy())
                    all_labels.extend(batch["label"].numpy())

            if all_preds:
                metrics = compute_binary_metrics(np.array(all_labels), np.array(all_preds))
                logger.info(
                    f"Epoch {epoch}/{config.audio.epochs} | "
                    f"Loss: {epoch_loss:.4f} | Val AUC: {metrics['auc_roc']:.4f}"
                )

                if metrics["auc_roc"] > best_val_auc:
                    best_val_auc = metrics["auc_roc"]
                    ckpt_name = build_checkpoint_name("audio_encoder_daic", config.audio.wav2vec_model, "v1")
                    save_checkpoint(save_dir / ckpt_name, {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "val_auc": best_val_auc,
                    }, stage="daic_woz", backbone=config.audio.wav2vec_model, version="v1")
                    torch.save({
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "val_auc": best_val_auc,
                    }, save_dir / "audio_encoder_daic.pt")
                    logger.info(f"  ✅ New best SALR model: AUC={best_val_auc:.4f}")

    logger.info(f"DAIC-WOZ SALR training complete. Best AUC: {best_val_auc:.4f}")


def main():
    parser = argparse.ArgumentParser(description="NeuroAid Audio Branch Training")
    parser.add_argument(
        "--stage",
        choices=["uci_parkinsons", "daic_woz", "all"],
        default="all",
        help="Training stage to run",
    )
    args = parser.parse_args()

    if args.stage in ("uci_parkinsons", "all"):
        train_uci_parkinsons(args)

    if args.stage in ("daic_woz", "all"):
        train_daic_woz_salr(args)


if __name__ == "__main__":
    main()
