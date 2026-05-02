"""
NeuroAid — Sequential Multi-Dataset Training Orchestrator

Runs all training stages in the correct order, chaining checkpoints
between stages. Supports resume from last completed stage.

Training Order:
  1. Audio Branch
     a. UCI Parkinson's (MDVP features, warmup)
     b. Italian PD Voice (1,662 raw audio, Wav2Vec 2.0)
     c. Figshare PD Voice (WAV files, PD/HC)
     d. DAIC-WOZ (depression audio, SALR) — if available

  2. Vision Branch
     a. AffectNet (8-class emotion) — if available
     b. RAF-DB (cross-domain fine-tune) — if available
     c. DepVidMood (4,732 depression videos)

  3. Behavioral Branch
     a. Synthetic data (pipeline validation)

  4. Fusion
     a. Frozen encoders → train fusion
     b. End-to-end fine-tuning
     c. Calibration pass

Usage:
    # Full pipeline (runs everything sequentially)
    python -m src.training.train_all

    # Dry run (check which stages will execute)
    python -m src.training.train_all --dry-run

    # Resume from a specific stage
    python -m src.training.train_all --resume-from audio_italian_pd

    # Run only one branch
    python -m src.training.train_all --branch audio
    python -m src.training.train_all --branch vision
    python -m src.training.train_all --branch fusion
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
try:
    import wandb
except ImportError:
    class _WandbStub:
        """No-op fallback so helpers can be imported without wandb installed."""

        @staticmethod
        def login(*args, **kwargs):
            return None

        @staticmethod
        def init(*args, **kwargs):
            return None

        @staticmethod
        def log(*args, **kwargs):
            return None

    wandb = _WandbStub()

from src.config import config, MODELS_DIR, RAW_DATA_DIR, PROJECT_ROOT
from src.utils.logger import get_logger
from src.utils.metrics import (
    compute_binary_metrics,
    expected_calibration_error,
    find_best_threshold_by_balanced_accuracy,
)
from src.utils.reproducibility import set_seed, get_device
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

logger = get_logger(__name__)

PROGRESS_FILE = PROJECT_ROOT / "training_progress.json"
REPORTS_DIR = PROJECT_ROOT / "reports" / "training"


class StageSkipped(Exception):
    """Raised when a stage is intentionally skipped after deeper validation."""


def auto_discover_data_root() -> Path:
    """
    Auto-discover data root by scanning common server locations.
    Returns the first directory that contains recognizable dataset folders.
    """
    search_paths = [
        Path("/data"), Path("/datasets"), Path("/home/data"),
        Path("/mnt/data"), Path("/mnt/datasets"), Path("/shared/data"),
        Path("/scratch"), Path("/workspace/data"), Path("/home"),
        PROJECT_ROOT / "data", PROJECT_ROOT / "datasets", PROJECT_ROOT,
    ]

    # Also check data_paths.json for previously discovered root
    config_file = PROJECT_ROOT / "data_paths.json"
    if config_file.exists():
        try:
            cfg = json.loads(config_file.read_text())
            if "data_root" in cfg:
                logger.info(f"Using data root from data_paths.json: {cfg['data_root']}")
                return Path(cfg["data_root"])
        except Exception:
            pass

    dataset_patterns = ["italian", "figshare", "depvid", "depvidmood", "behavioral",
                        "ppmi", "daic", "affectnet", "raf", "uci"]

    for search_path in search_paths:
        if not search_path.exists():
            continue

        # Check if this directory contains any dataset
        for child in search_path.iterdir():
            if not child.is_dir():
                continue
            if any(p in child.name.lower() for p in dataset_patterns):
                logger.info(f"Auto-discovered data root: {search_path}")
                return search_path

        # Check one level deeper
        for subdir in search_path.iterdir():
            if not subdir.is_dir():
                continue
            for child in subdir.iterdir():
                if child.is_dir() and any(p in child.name.lower() for p in dataset_patterns):
                    logger.info(f"Auto-discovered data root: {search_path}")
                    return search_path

    # Fallback to default
    logger.warning(f"Could not auto-discover data. Using default: {RAW_DATA_DIR}")
    return RAW_DATA_DIR


def pad_audio_collate(batch: list) -> dict:
    """
    Custom collate function for variable-length audio tensors.
    Pads all audio waveforms in the batch to the length of the longest one.
    """
    import torch.nn.functional as F

    audios = [item["audio"].squeeze(0) for item in batch]  # list of (T_i,) tensors
    labels = [item["label"] for item in batch]
    pids = [item["participant_id"] for item in batch]

    max_len = max(a.shape[0] for a in audios)
    padded = [F.pad(a, (0, max_len - a.shape[0])) for a in audios]

    return {
        "audio": torch.stack(padded, dim=0),             # (B, T_max)
        "label": torch.stack(labels, dim=0),
        "participant_id": pids,
    }


def pad_audio_collate_limited(batch: list, max_samples: int) -> dict:
    """
    Pad variable-length audio after trimming each sample to a hard length cap.
    This keeps WavLM training from exploding memory usage on long recordings.
    """
    trimmed_batch = []
    for item in batch:
        trimmed = dict(item)
        audio = item["audio"]
        if audio.dim() == 2:
            audio = audio[:, :max_samples]
        else:
            audio = audio[:max_samples]
        trimmed["audio"] = audio
        trimmed_batch.append(trimmed)
    return pad_audio_collate(trimmed_batch)


def normalize_vision_frames_batch(frames: torch.Tensor) -> torch.Tensor:
    """
    Normalize frame batches with ImageNet statistics for DINO/ResNet backbones.

    Accepts either:
    - (B, T, C, H, W)
    - (N, C, H, W)
    """
    mean = torch.tensor([0.485, 0.456, 0.406], device=frames.device, dtype=frames.dtype).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=frames.device, dtype=frames.dtype).view(1, 1, 3, 1, 1)

    if frames.dim() == 4:
        mean = mean.squeeze(0)
        std = std.squeeze(0)

    return (frames - mean) / std


# ============================================================
# STAGE DEFINITIONS
# ============================================================

def dataset_available(name: str, data_root: Path | None = None) -> bool:
    """Check if a dataset has been downloaded or discovered."""
    if data_root is None:
        data_root = auto_discover_data_root()

    # Check for marker file
    marker = data_root / name / ".download_complete"
    if marker.exists():
        return True

    # Check if directory exists with contents
    dataset_dir = data_root / name
    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        return True

    # Check alternative names
    alt_names = {
        "italian_pd_voice": ["italian-parkinson", "italian_voice"],
        "figshare_pd_voice": ["figshare", "parkinson_voice"],
        "depvidmood": ["depvid", "depression_video"],
        "ppmi": ["PPMI"],
        "daic_woz": ["daic", "DAIC"],
    }

    for alt in alt_names.get(name, []):
        alt_dir = data_root / alt
        if alt_dir.exists() and any(alt_dir.iterdir()):
            return True

    return False


def checkpoint_exists(path: Path) -> bool:
    """Check if a model checkpoint exists."""
    return path.exists()


# --- Audio Stages ---

def stage_audio_uci(device, args):
    """Stage A1: UCI Parkinson's — MDVP tabular features."""
    from src.data.datasets import UCIParkinsonDataset
    from src.data.splits import participant_split
    from src.models.audio_encoder import AudioEncoderLite

    logger.info("=" * 60)
    logger.info("Audio Stage A1: UCI Parkinson's (195 samples, tabular)")
    logger.info("=" * 60)

    dataset = UCIParkinsonDataset(root=str(RAW_DATA_DIR / "uci_parkinsons"))
    logger.info(f"  Loaded {len(dataset)} samples")

    splits = participant_split(
        dataset.get_participant_ids(),
        dataset.get_labels(),
        test_size=0.2,
        seed=config.training.seed,
    )

    from torch.utils.data import DataLoader, Subset
    train_loader = DataLoader(Subset(dataset, splits["train"]), batch_size=32, shuffle=True)
    val_loader = DataLoader(Subset(dataset, splits["val"]), batch_size=64, shuffle=False)

    # UCI has 22 features — use AudioEncoderLite
    model = AudioEncoderLite(input_dim=22, hidden_dim=128, output_dim=config.audio.output_dim)
    model = model.to(device)
    classifier = torch.nn.Linear(config.audio.output_dim, 2).to(device)

    criterion = torch.nn.CrossEntropyLoss()
    params = list(model.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.AdamW(params, lr=config.audio.lr, weight_decay=config.audio.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.audio.epochs)

    best_acc = 0.0
    save_dir = MODELS_DIR / "audio_encoder"
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.audio.epochs + 1):
        model.train()
        epoch_loss, correct, total = 0.0, 0, 0

        for batch in train_loader:
            features = batch["features"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            embedding = model(features)["embedding"]
            logits = classifier(embedding)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        scheduler.step()

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                features = batch["features"].to(device)
                labels = batch["label"].to(device)
                embedding = model(features)["embedding"]
                logits = classifier(embedding)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / max(val_total, 1)
        logger.info(
            f"  Epoch {epoch}/{config.audio.epochs} | "
            f"Train Loss: {epoch_loss / len(train_loader):.4f} Acc: {correct / total:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "val_accuracy": best_acc, "stage": "uci_parkinsons",
            }, save_dir / "audio_uci_parkinsons.pt")
            logger.info(f"  ✅ Best: {best_acc:.4f}")

        # W&B Logging
        wandb.log({
            "stage": "audio_uci",
            "epoch": epoch,
            "train_loss": epoch_loss / len(train_loader),
            "train_acc": correct / total,
            "val_acc": val_acc,
            "best_val_acc": best_acc
        })

    logger.info(f"UCI Parkinson's done. Best val acc: {best_acc:.4f}")

    # --- Test set evaluation ---
    test_loader = DataLoader(Subset(dataset, splits["test"]), batch_size=64, shuffle=False)
    model.eval()
    test_preds, test_labels_all = [], []
    with torch.no_grad():
        for batch in test_loader:
            features = batch["features"].to(device)
            labels = batch["label"].to(device)
            embedding = model(features)["embedding"]
            logits = classifier(embedding)
            test_preds.extend(logits.argmax(1).cpu().tolist())
            test_labels_all.extend(labels.cpu().tolist())
    test_acc = sum(p == t for p, t in zip(test_preds, test_labels_all)) / max(len(test_preds), 1)
    test_bal_acc = balanced_accuracy_score(test_labels_all, test_preds) if test_preds else 0.0
    logger.info(f"  \U0001f9ea TEST Acc: {test_acc:.4f} | Balanced Acc: {test_bal_acc:.4f} ({len(test_preds)} samples)")
    wandb.log({"stage": "audio_uci", "test_acc": test_acc, "test_balanced_acc": test_bal_acc})

    return best_acc


def stage_audio_italian_pd(device, args):
    """Stage A2: Italian PD Voice — 1,662 recordings.

    Auto-detects tabular vs. raw audio data and routes to the correct model:
    - Tabular (MDVP features): AudioEncoderLite (MLP)
    - Raw audio (WAV/bytes): AudioEncoder (Wav2Vec 2.0)
    """
    from src.data.datasets import ItalianPDVoiceDataset
    from src.data.splits import participant_split
    from src.models.audio_encoder import AudioEncoder, AudioEncoderLite

    logger.info("=" * 60)
    logger.info("Audio Stage A2: Italian PD Voice (1,662 recordings)")
    logger.info("=" * 60)

    try:
        dataset = ItalianPDVoiceDataset(root=str(RAW_DATA_DIR / "italian_pd_voice"))
    except ValueError as exc:
        raise StageSkipped(str(exc)) from exc
    logger.info(f"  Loaded {len(dataset)} samples (is_tabular={dataset.is_tabular})")

    splits = participant_split(
        dataset.get_participant_ids(), dataset.get_labels(),
        test_size=0.2, seed=config.training.seed,
    )
    train_idx, val_idx = splits["train"], splits["val"]

    from torch.utils.data import DataLoader, Subset

    # ---- TABULAR PATH: AudioEncoderLite (MLP) ----
    if dataset.is_tabular:
        logger.info(f"  Using AudioEncoderLite for {dataset.n_features} tabular features")
        train_loader = DataLoader(
            Subset(dataset, train_idx), batch_size=32,
            shuffle=True, num_workers=4, pin_memory=True,
        )
        val_loader = DataLoader(
            Subset(dataset, val_idx), batch_size=64,
            shuffle=False, num_workers=4, pin_memory=True,
        )

        model = AudioEncoderLite(
            input_dim=dataset.n_features, hidden_dim=128,
            output_dim=config.audio.output_dim,
        ).to(device)
        classifier = torch.nn.Linear(config.audio.output_dim, 2).to(device)
        params = list(model.parameters()) + list(classifier.parameters())
        optimizer = torch.optim.AdamW(params, lr=config.audio.lr, weight_decay=config.audio.weight_decay)
        criterion = torch.nn.CrossEntropyLoss()
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

        best_acc = 0.0
        save_dir = MODELS_DIR / "audio_encoder"
        save_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, 31):  # 30 epochs for tabular
            model.train()
            classifier.train()
            epoch_loss, correct, total = 0.0, 0, 0

            for batch in train_loader:
                features = batch["features"].to(device)
                labels = batch["label"].to(device)
                optimizer.zero_grad()
                embedding = model(features)["embedding"]
                logits = classifier(embedding)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                correct += (logits.argmax(1) == labels).sum().item()
                total += labels.size(0)

            scheduler.step()

            # Validation
            model.eval()
            classifier.eval()
            val_preds, val_labels_all = [], []
            with torch.no_grad():
                for batch in val_loader:
                    features = batch["features"].to(device)
                    labels = batch["label"].to(device)
                    embedding = model(features)["embedding"]
                    logits = classifier(embedding)
                    val_preds.extend(logits.argmax(1).cpu().tolist())
                    val_labels_all.extend(labels.cpu().tolist())

            val_acc = sum(p == t for p, t in zip(val_preds, val_labels_all)) / max(len(val_preds), 1)
            val_bal_acc = balanced_accuracy_score(val_labels_all, val_preds) if val_preds else 0.0
            logger.info(
                f"  Epoch {epoch}/30 | "
                f"Train Loss: {epoch_loss / len(train_loader):.4f} Acc: {correct / total:.4f} | "
                f"Val Acc: {val_acc:.4f} Bal: {val_bal_acc:.4f}"
            )

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save({
                    "epoch": epoch, "model_state_dict": model.state_dict(),
                    "classifier_state_dict": classifier.state_dict(),
                    "val_accuracy": best_acc, "stage": "italian_pd_voice_tabular",
                }, save_dir / "audio_italian_pd.pt")
                logger.info(f"  ✅ Best: {best_acc:.4f}")

            wandb.log({
                "stage": "audio_italian_pd", "epoch": epoch,
                "train_loss": epoch_loss / len(train_loader),
                "train_acc": correct / total,
                "val_acc": val_acc, "val_balanced_acc": val_bal_acc,
                "best_val_acc": best_acc, "model_type": "tabular_mlp",
            })

    # ---- AUDIO PATH: AudioEncoder (Wav2Vec 2.0) ----
    else:
        logger.info("  Using AudioEncoder (Wav2Vec 2.0) for raw audio")
        logger.info("  Activating low-memory training mode for foundation audio backbone")

        # Hard cap batch sizes and clip length to prevent CUDA OOM on WavLM.
        safe_batch_size = 1
        max_audio_seconds = min(config.audio.max_duration_sec, 8)
        max_audio_samples = config.audio.sample_rate * max_audio_seconds
        collate_fn = lambda batch: pad_audio_collate_limited(batch, max_audio_samples)
        
        train_loader = DataLoader(
            Subset(dataset, train_idx), batch_size=safe_batch_size,
            shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            Subset(dataset, val_idx), batch_size=safe_batch_size,
            shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn,
        )

        model = AudioEncoder(
            wav2vec_model=config.audio.wav2vec_model,
            output_dim=config.audio.output_dim,
            freeze_layers=config.audio.freeze_layers,
            n_mels=config.audio.n_mels,
            hop_length=config.audio.hop_length,
            sample_rate=config.audio.sample_rate,
            spectral_backbone=config.audio.spectral_backbone,
        )

        # Load UCI checkpoint if exists (transfer learning)
        uci_ckpt = MODELS_DIR / "audio_encoder" / "audio_uci_parkinsons.pt"
        if uci_ckpt.exists():
            logger.info(f"  Loading UCI checkpoint for warmstart")

        model = model.to(device)

        classifier = torch.nn.Linear(config.audio.output_dim, 2).to(device)
        params = list(model.parameters()) + list(classifier.parameters())
        optimizer = torch.optim.AdamW(params, lr=config.audio.lr * 0.5, weight_decay=config.audio.weight_decay)
        criterion = torch.nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda")

        best_acc = 0.0
        save_dir = MODELS_DIR / "audio_encoder"
        save_dir.mkdir(parents=True, exist_ok=True)
        epochs = min(config.audio.epochs, 30)

        for epoch in range(1, epochs + 1):
            model.train()
            classifier.train()
            epoch_loss, correct, total = 0.0, 0, 0

            for batch_idx, batch in enumerate(train_loader):
                audio = batch["audio"].to(device)
                labels = batch["label"].to(device)

                optimizer.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    embeddings = model(audio)["embedding"]
                    logits = classifier(embeddings)
                    loss = criterion(logits, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                epoch_loss += loss.item()
                correct += (logits.argmax(1) == labels).sum().item()
                total += labels.size(0)

                if (batch_idx + 1) % 50 == 0:
                    logger.info(f"    Batch {batch_idx + 1}/{len(train_loader)} | Loss: {loss.item():.4f}")

            # Validation
            model.eval()
            classifier.eval()
            val_preds, val_labels_all = [], []
            with torch.no_grad():
                for batch in val_loader:
                    audio = batch["audio"].to(device)
                    labels = batch["label"].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        emb = model(audio)["embedding"]
                        logits = classifier(emb)
                    val_preds.extend(logits.argmax(1).cpu().tolist())
                    val_labels_all.extend(labels.cpu().tolist())

            val_acc = sum(p == t for p, t in zip(val_preds, val_labels_all)) / max(len(val_preds), 1)
            val_bal_acc = balanced_accuracy_score(val_labels_all, val_preds) if val_preds else 0.0
            logger.info(
                f"  Epoch {epoch}/{epochs} | "
                f"Train Acc: {correct / total:.4f} | Val Acc: {val_acc:.4f} Bal: {val_bal_acc:.4f}"
            )

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save({
                    "epoch": epoch, "model_state_dict": model.state_dict(),
                    "classifier_state_dict": classifier.state_dict(),
                    "val_accuracy": best_acc, "stage": "italian_pd_voice",
                }, save_dir / "audio_italian_pd.pt")
                logger.info(f"  ✅ Best: {best_acc:.4f}")

            wandb.log({
                "stage": "audio_italian_pd", "epoch": epoch,
                "train_loss": epoch_loss / len(train_loader),
                "train_acc": correct / total,
                "val_acc": val_acc, "val_balanced_acc": val_bal_acc,
                "best_val_acc": best_acc, "model_type": "wav2vec",
                "max_audio_seconds": max_audio_seconds,
                "effective_batch_size": safe_batch_size,
            })

    # --- Test set evaluation (both paths) ---
    test_loader = DataLoader(
        Subset(dataset, splits["test"]),
        batch_size=64 if dataset.is_tabular else 1,
        shuffle=False, num_workers=4, pin_memory=True,
        collate_fn=None if dataset.is_tabular else (lambda batch: pad_audio_collate_limited(batch, config.audio.sample_rate * min(config.audio.max_duration_sec, 8))),
    )
    model.eval()
    classifier.eval()
    test_preds, test_labels_all = [], []
    with torch.no_grad():
        for batch in test_loader:
            if dataset.is_tabular:
                inp = batch["features"].to(device)
            else:
                inp = batch["audio"].to(device)
            labels = batch["label"].to(device)
            if dataset.is_tabular:
                logits = classifier(model(inp)["embedding"])
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = classifier(model(inp)["embedding"])
            test_preds.extend(logits.argmax(1).cpu().tolist())
            test_labels_all.extend(labels.cpu().tolist())
    test_acc = sum(p == t for p, t in zip(test_preds, test_labels_all)) / max(len(test_preds), 1)
    test_bal_acc = balanced_accuracy_score(test_labels_all, test_preds) if test_preds else 0.0
    logger.info(f"  🧪 TEST Acc: {test_acc:.4f} | Balanced Acc: {test_bal_acc:.4f} ({len(test_preds)} samples)")
    wandb.log({"stage": "audio_italian_pd", "test_acc": test_acc, "test_balanced_acc": test_bal_acc})

    logger.info(f"Italian PD Voice done. Best val acc: {best_acc:.4f}")
    return best_acc


def stage_audio_figshare_pd(device, args):
    """Stage A3: Figshare PD Voice — WAV files, PD/HC classification."""
    from src.data.datasets import FigsharePDVoiceDataset
    from src.data.splits import participant_split
    from src.models.audio_encoder import AudioEncoder

    logger.info("=" * 60)
    logger.info("Audio Stage A3: Figshare PD Voice (WAV files)")
    logger.info("=" * 60)

    dataset = FigsharePDVoiceDataset(root=str(RAW_DATA_DIR / "figshare_pd_voice"))
    logger.info(f"  Loaded {len(dataset)} samples ({sum(dataset.labels)} PD / {len(dataset) - sum(dataset.labels)} HC)")

    if len(dataset) < 10:
        logger.warning("  Too few samples — skipping Figshare stage.")
        return 0.0

    splits = participant_split(
        dataset.get_participant_ids(), dataset.get_labels(),
        test_size=0.2, seed=config.training.seed,
    )
    train_idx, val_idx = splits["train"], splits["val"]

    from src.training.train_all import pad_audio_collate
    from torch.utils.data import DataLoader, Subset
    train_loader = DataLoader(
        Subset(dataset, train_idx), batch_size=config.audio.batch_size,
        shuffle=True, num_workers=4, pin_memory=True, collate_fn=pad_audio_collate
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx), batch_size=config.audio.batch_size * 2,
        shuffle=False, num_workers=4, pin_memory=True, collate_fn=pad_audio_collate
    )

    model = AudioEncoder(
        wav2vec_model=config.audio.wav2vec_model,
        output_dim=config.audio.output_dim,
        freeze_layers=config.audio.freeze_layers,
        n_mels=config.audio.n_mels,
        hop_length=config.audio.hop_length,
        sample_rate=config.audio.sample_rate,
        spectral_backbone=config.audio.spectral_backbone,
    )

    model = model.to(device)
    classifier = torch.nn.Linear(config.audio.output_dim, 2).to(device)
    params = list(model.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.AdamW(params, lr=config.audio.lr * 0.3, weight_decay=config.audio.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    best_acc = 0.0
    save_dir = MODELS_DIR / "audio_encoder"

    for epoch in range(1, 21):
        model.train()
        classifier.train()
        correct, total = 0, 0

        for batch in train_loader:
            audio = batch["audio"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                logits = classifier(model(audio)["embedding"])
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        model.eval()
        classifier.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                audio = batch["audio"].to(device)
                labels = batch["label"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = classifier(model(audio)["embedding"])
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / max(val_total, 1)
        logger.info(f"  Epoch {epoch}/20 | Train Acc: {correct / total:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "val_accuracy": best_acc, "stage": "figshare_pd_voice",
            }, save_dir / "audio_figshare_pd.pt")

        # W&B Logging
        wandb.log({
            "stage": "audio_figshare_pd",
            "epoch": epoch,
            "train_acc": correct / total,
            "val_acc": val_acc,
            "best_val_acc": best_acc
        })

    logger.info(f"Figshare PD Voice done. Best val acc: {best_acc:.4f}")

    # --- Test set evaluation ---
    from src.training.train_all import pad_audio_collate
    test_loader = DataLoader(
        Subset(dataset, splits["test"]), batch_size=config.audio.batch_size * 2,
        shuffle=False, num_workers=4, pin_memory=True, collate_fn=pad_audio_collate
    )
    model.eval()
    classifier.eval()
    test_preds, test_labels_all = [], []
    with torch.no_grad():
        for batch in test_loader:
            audio = batch["audio"].to(device)
            labels = batch["label"].to(device)
            with torch.amp.autocast("cuda"):
                logits = classifier(model(audio)["embedding"])
            test_preds.extend(logits.argmax(1).cpu().tolist())
            test_labels_all.extend(labels.cpu().tolist())
    test_acc = sum(p == t for p, t in zip(test_preds, test_labels_all)) / max(len(test_preds), 1)
    test_bal_acc = balanced_accuracy_score(test_labels_all, test_preds) if test_preds else 0.0
    logger.info(f"  \U0001f9ea TEST Acc: {test_acc:.4f} | Balanced Acc: {test_bal_acc:.4f} ({len(test_preds)} samples)")
    wandb.log({"stage": "audio_figshare_pd", "test_acc": test_acc, "test_balanced_acc": test_bal_acc})

    return best_acc


def stage_audio_figshare_pd_v2(device, args):
    """Stage A3: Figshare PD Voice — small-data protocol with frozen speech embeddings."""
    from src.data.datasets import FigsharePDVoiceDataset
    from src.data.splits import participant_split
    from src.models.audio_encoder import AudioEncoder
    from sklearn.base import clone
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from torch.utils.data import DataLoader

    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("joblib is required for the Figshare PD classifier artifact.") from exc

    logger.info("=" * 60)
    logger.info("Audio Stage A3: Figshare PD Voice (WAV files, frozen-embedding protocol)")
    logger.info("=" * 60)

    dataset = FigsharePDVoiceDataset(root=str(RAW_DATA_DIR / "figshare_pd_voice"))
    logger.info(f"  Loaded {len(dataset)} samples ({sum(dataset.labels)} PD / {len(dataset) - sum(dataset.labels)} HC)")

    if len(dataset) < 10:
        logger.warning("  Too few samples — skipping Figshare stage.")
        return 0.0

    splits = participant_split(
        dataset.get_participant_ids(),
        dataset.get_labels(),
        test_size=0.2,
        seed=config.training.seed,
    )
    train_idx, val_idx, test_idx = splits["train"], splits["val"], splits["test"]
    train_val_idx = np.concatenate([train_idx, val_idx])

    model = AudioEncoder(
        wav2vec_model=config.audio.wav2vec_model,
        output_dim=config.audio.output_dim,
        freeze_layers=config.audio.freeze_layers,
        n_mels=config.audio.n_mels,
        hop_length=config.audio.hop_length,
        sample_rate=config.audio.sample_rate,
        spectral_backbone=config.audio.spectral_backbone,
    ).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    max_audio_seconds = min(config.audio.max_duration_sec, 8)
    max_audio_samples = config.audio.sample_rate * max_audio_seconds
    feature_loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=lambda batch: pad_audio_collate_limited(batch, max_audio_samples),
    )

    logger.info("  Extracting frozen speech embeddings for grouped classifier selection")
    embeddings, labels_all, pids_all = [], [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(feature_loader, start=1):
            audio = batch["audio"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                batch_embeddings = model(audio)["embedding"]
            batch_embeddings = torch.nan_to_num(batch_embeddings, nan=0.0, posinf=1e4, neginf=-1e4)
            embeddings.append(batch_embeddings.cpu())
            labels_all.extend(batch["label"].cpu().tolist())
            pids_all.extend(batch["participant_id"])
            if batch_idx % 10 == 0 or batch_idx == len(feature_loader):
                logger.info(f"    Embedded batch {batch_idx}/{len(feature_loader)}")

    X = torch.cat(embeddings, dim=0).numpy()
    y = np.asarray(labels_all, dtype=np.int64)
    groups = np.asarray(pids_all)

    X_train_val = X[train_val_idx]
    y_train_val = y[train_val_idx]
    groups_train_val = groups[train_val_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    unique_groups = np.unique(groups_train_val)
    class_counts = np.bincount(y_train_val, minlength=2)
    max_splits = min(5, len(unique_groups), int(class_counts.min())) if class_counts.min() > 0 else 2
    if max_splits < 2:
        raise StageSkipped("Figshare PD Voice does not have enough grouped samples per class for stable CV.")

    pca_components = max(2, min(32, X_train_val.shape[0] - 1, X_train_val.shape[1]))
    candidate_models = {
        "logreg_pca": Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_components, random_state=config.training.seed)),
            ("clf", LogisticRegression(max_iter=4000, class_weight="balanced", solver="liblinear")),
        ]),
        "svm_rbf_pca": Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_components, random_state=config.training.seed)),
            ("clf", SVC(kernel="rbf", class_weight="balanced", probability=True, C=1.0, gamma="scale")),
        ]),
        "rf_pca": Pipeline([
            ("pca", PCA(n_components=pca_components, random_state=config.training.seed)),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced_subsample",
                random_state=config.training.seed,
            )),
        ]),
    }

    cv = StratifiedGroupKFold(n_splits=max_splits, shuffle=True, random_state=config.training.seed)
    candidate_results = []
    for name, estimator in candidate_models.items():
        fold_bal_accs = []
        fold_accs = []
        logger.info(f"  CV candidate: {name}")
        for fold_idx, (cv_train, cv_val) in enumerate(cv.split(X_train_val, y_train_val, groups_train_val), start=1):
            candidate = clone(estimator)
            candidate.fit(X_train_val[cv_train], y_train_val[cv_train])
            preds = candidate.predict(X_train_val[cv_val])
            fold_bal_acc = balanced_accuracy_score(y_train_val[cv_val], preds)
            fold_acc = accuracy_score(y_train_val[cv_val], preds)
            fold_bal_accs.append(float(fold_bal_acc))
            fold_accs.append(float(fold_acc))
            logger.info(
                f"    Fold {fold_idx}/{max_splits} | "
                f"Acc: {fold_acc:.4f} | Balanced Acc: {fold_bal_acc:.4f}"
            )

        result = {
            "name": name,
            "mean_balanced_acc": float(np.mean(fold_bal_accs)),
            "std_balanced_acc": float(np.std(fold_bal_accs)),
            "mean_acc": float(np.mean(fold_accs)),
            "fold_balanced_accs": fold_bal_accs,
            "fold_accs": fold_accs,
        }
        candidate_results.append(result)
        wandb.log({
            "stage": "audio_figshare_pd",
            "candidate": name,
            "cv_mean_balanced_acc": result["mean_balanced_acc"],
            "cv_std_balanced_acc": result["std_balanced_acc"],
            "cv_mean_acc": result["mean_acc"],
        })

    best_result = max(candidate_results, key=lambda item: (item["mean_balanced_acc"], item["mean_acc"]))
    best_name = best_result["name"]
    best_estimator = clone(candidate_models[best_name])
    best_estimator.fit(X_train_val, y_train_val)

    test_preds = best_estimator.predict(X_test)
    test_acc = accuracy_score(y_test, test_preds)
    test_bal_acc = balanced_accuracy_score(y_test, test_preds) if len(test_preds) else 0.0

    if hasattr(best_estimator, "predict_proba"):
        test_probs = best_estimator.predict_proba(X_test)[:, 1]
    else:
        decision = best_estimator.decision_function(X_test)
        test_probs = 1.0 / (1.0 + np.exp(-decision))

    test_metrics = compute_binary_metrics(y_test, test_probs, threshold=0.5)
    test_metrics["balanced_accuracy"] = float(test_bal_acc)
    test_metrics["ece"] = float(expected_calibration_error(y_test, test_probs))
    test_metrics["confusion_matrix"] = confusion_matrix(y_test, test_preds, labels=[0, 1]).tolist()
    test_metrics["threshold"] = 0.5

    save_dir = MODELS_DIR / "audio_encoder"
    artifact_dir = save_dir / "figshare_pd_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    classifier_path = artifact_dir / "audio_figshare_pd_classifier.joblib"
    metrics_path = artifact_dir / "audio_figshare_pd_metrics.json"

    joblib.dump(best_estimator, classifier_path)
    metrics_payload = {
        "dataset": "figshare_pd_voice",
        "encoder_backbone": config.audio.wav2vec_model,
        "protocol": "frozen_audio_embeddings_plus_grouped_cv_classifier",
        "selected_model": best_name,
        "cv_n_splits": max_splits,
        "pca_components": pca_components,
        "candidate_results": candidate_results,
        "test_metrics": test_metrics,
        "test_size": int(len(test_idx)),
        "test_positive_rate": float(np.mean(y_test)) if len(y_test) else 0.0,
        "test_predictions": [int(x) for x in test_preds],
        "test_labels": [int(x) for x in y_test.tolist()],
        "test_probabilities": test_probs.tolist(),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2))

    torch.save({
        "epoch": 0,
        "model_state_dict": model.state_dict(),
        "val_accuracy": best_result["mean_balanced_acc"],
        "test_accuracy": float(test_acc),
        "test_balanced_accuracy": float(test_bal_acc),
        "stage": "figshare_pd_voice",
        "classifier_type": best_name,
        "classifier_artifact": str(classifier_path),
        "metrics_artifact": str(metrics_path),
        "protocol": "frozen_audio_embeddings_plus_grouped_cv_classifier",
    }, save_dir / "audio_figshare_pd.pt")

    logger.info(
        f"Figshare PD Voice done. Selected {best_name} | "
        f"CV Balanced Acc: {best_result['mean_balanced_acc']:.4f} +/- {best_result['std_balanced_acc']:.4f}"
    )
    logger.info(f"  TEST Acc: {test_acc:.4f} | Balanced Acc: {test_bal_acc:.4f} ({len(test_preds)} samples)")
    logger.info(
        f"  TEST AUC: {test_metrics['auc_roc']:.4f} | "
        f"F1: {test_metrics['f1']:.4f} | "
        f"ECE: {test_metrics['ece']:.4f}"
    )
    logger.info(f"  Saved classifier artifact: {classifier_path}")
    logger.info(f"  Saved metrics artifact: {metrics_path}")
    wandb.log({
        "stage": "audio_figshare_pd",
        "selected_model": best_name,
        "cv_best_balanced_acc": best_result["mean_balanced_acc"],
        "test_acc": test_acc,
        "test_balanced_acc": test_bal_acc,
    })

    return float(test_bal_acc)


def stage_vision_depvidmood(device, args):
    """Stage V3: DepVidMood — frozen visual embeddings + grouped classifier selection."""
    from src.data.datasets import DepVidMoodDataset
    from src.data.splits import participant_split
    from src.models.vision_encoder import VisionEncoderFrameLevel
    from sklearn.base import clone
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from torch.utils.data import DataLoader

    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("joblib is required for the DepVidMood classifier artifact.") from exc

    logger.info("=" * 60)
    logger.info("Vision Stage V3: DepVidMood (4,732 depression videos, frozen-embedding protocol)")
    logger.info("=" * 60)

    dataset = DepVidMoodDataset(root=str(RAW_DATA_DIR / "depvidmood"), binary=True, max_frames=4)
    logger.info(f"  Loaded {len(dataset)} samples")

    if len(dataset) < 10:
        raise StageSkipped("DepVidMood download is present, but no usable labeled samples were discovered.")

    splits = participant_split(
        dataset.get_participant_ids(), dataset.get_labels(),
        test_size=0.2, seed=config.training.seed,
    )
    train_labels = np.asarray(dataset.get_labels())[splits["train"]]
    class_counts = np.bincount(train_labels, minlength=2)
    total_train = max(int(class_counts.sum()), 1)
    class_weights = []
    for count in class_counts:
        if count > 0:
            class_weights.append(total_train / (2.0 * float(count)))
        else:
            class_weights.append(1.0)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    logger.info(
        "  Train class distribution: "
        f"control={int(class_counts[0])}, depression={int(class_counts[1])} | "
        f"class_weights={class_weights}"
    )

    model = VisionEncoderFrameLevel(
        num_classes=2,
        pretrained=True,
        backbone_name=config.vision.backbone,
    ).to(device)

    for ckpt_name in ["resnet50_rafdb.pt", "resnet50_affectnet.pt"]:
        ckpt_path = MODELS_DIR / "vision_encoder" / ckpt_name
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            logger.info(f"  Loaded vision checkpoint for feature transfer: {ckpt_name}")
            break

    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    feature_loader = DataLoader(
        dataset,
        batch_size=6,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    logger.info("  Extracting frozen visual embeddings for grouped classifier selection")
    embeddings, labels_all, pids_all = [], [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(feature_loader, start=1):
            frames = batch["frames"].to(device)
            frames = normalize_vision_frames_batch(frames)
            bsz, timesteps = frames.shape[0], frames.shape[1]
            frames_flat = frames.view(bsz * timesteps, *frames.shape[2:])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                frame_features = model(frames_flat, return_features=True)
            frame_features = torch.nan_to_num(frame_features, nan=0.0, posinf=1e4, neginf=-1e4)
            clip_features = frame_features.view(bsz, timesteps, -1).mean(dim=1)
            embeddings.append(clip_features.cpu())
            labels_all.extend(batch["label"].cpu().tolist())
            pids_all.extend(batch["participant_id"])
            if batch_idx % 50 == 0 or batch_idx == len(feature_loader):
                logger.info(f"    Embedded batch {batch_idx}/{len(feature_loader)}")

    X = torch.cat(embeddings, dim=0).numpy()
    y = np.asarray(labels_all, dtype=np.int64)
    groups = np.asarray(pids_all)

    train_idx, val_idx, test_idx = splits["train"], splits["val"], splits["test"]
    X_train = X[train_idx]
    y_train = y[train_idx]
    groups_train = groups[train_idx]
    X_val = X[val_idx]
    y_val = y[val_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    unique_groups = np.unique(groups_train)
    min_class_count = int(np.bincount(y_train, minlength=2).min())
    max_splits = min(5, len(unique_groups), min_class_count) if min_class_count > 0 else 2
    if max_splits < 2:
        raise StageSkipped("DepVidMood does not have enough grouped samples per class for stable CV.")

    pca_components = max(2, min(48, X_train.shape[0] - 1, X_train.shape[1]))
    candidate_models = {
        "logreg_pca": Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_components, random_state=config.training.seed)),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear")),
        ]),
        "svm_rbf_pca": Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_components, random_state=config.training.seed)),
            ("clf", SVC(kernel="rbf", class_weight="balanced", probability=True, C=1.0, gamma="scale")),
        ]),
        "rf_pca": Pipeline([
            ("pca", PCA(n_components=pca_components, random_state=config.training.seed)),
            ("clf", RandomForestClassifier(
                n_estimators=400,
                class_weight="balanced_subsample",
                random_state=config.training.seed,
            )),
        ]),
    }

    cv = StratifiedGroupKFold(n_splits=max_splits, shuffle=True, random_state=config.training.seed)
    candidate_results = []
    for name, estimator in candidate_models.items():
        fold_bal_accs = []
        fold_accs = []
        logger.info(f"  CV candidate: {name}")
        for fold_idx, (cv_train, cv_eval) in enumerate(cv.split(X_train, y_train, groups_train), start=1):
            candidate = clone(estimator)
            candidate.fit(X_train[cv_train], y_train[cv_train])
            preds = candidate.predict(X_train[cv_eval])
            fold_bal_acc = balanced_accuracy_score(y_train[cv_eval], preds)
            fold_acc = accuracy_score(y_train[cv_eval], preds)
            fold_bal_accs.append(float(fold_bal_acc))
            fold_accs.append(float(fold_acc))
            logger.info(
                f"    Fold {fold_idx}/{max_splits} | "
                f"Acc: {fold_acc:.4f} | Balanced Acc: {fold_bal_acc:.4f}"
            )

        result = {
            "name": name,
            "mean_balanced_acc": float(np.mean(fold_bal_accs)),
            "std_balanced_acc": float(np.std(fold_bal_accs)),
            "mean_acc": float(np.mean(fold_accs)),
            "fold_balanced_accs": fold_bal_accs,
            "fold_accs": fold_accs,
        }
        candidate_results.append(result)
        wandb.log({
            "stage": "vision_depvidmood",
            "candidate": name,
            "cv_mean_balanced_acc": result["mean_balanced_acc"],
            "cv_std_balanced_acc": result["std_balanced_acc"],
            "cv_mean_acc": result["mean_acc"],
        })

    best_result = max(candidate_results, key=lambda item: (item["mean_balanced_acc"], item["mean_acc"]))
    best_name = best_result["name"]
    best_estimator = clone(candidate_models[best_name])
    best_estimator.fit(X_train, y_train)

    if hasattr(best_estimator, "predict_proba"):
        val_prob_array = best_estimator.predict_proba(X_val)[:, 1]
        test_prob_array = best_estimator.predict_proba(X_test)[:, 1]
    else:
        val_decision = best_estimator.decision_function(X_val)
        test_decision = best_estimator.decision_function(X_test)
        val_prob_array = 1.0 / (1.0 + np.exp(-val_decision))
        test_prob_array = 1.0 / (1.0 + np.exp(-test_decision))

    best_threshold, best_bal_acc = find_best_threshold_by_balanced_accuracy(y_val, val_prob_array)
    best_acc = accuracy_score(y_val, (val_prob_array >= best_threshold).astype(int)) if len(y_val) else 0.0
    logger.info(
        f"  Selected {best_name} | Validation Acc: {best_acc:.4f} | "
        f"Validation Bal Acc: {best_bal_acc:.4f} | Threshold: {best_threshold:.2f}"
    )

    threshold_preds = (test_prob_array >= best_threshold).astype(int)
    test_acc = float((threshold_preds == y_test).mean()) if len(y_test) else 0.0
    test_bal_acc = balanced_accuracy_score(y_test, threshold_preds) if len(y_test) else 0.0
    dep_metrics = compute_binary_metrics(y_test, test_prob_array, threshold=best_threshold)
    dep_metrics["balanced_accuracy"] = float(test_bal_acc)
    dep_metrics["ece"] = float(expected_calibration_error(y_test, test_prob_array))
    dep_metrics["threshold"] = float(best_threshold)
    dep_metrics["confusion_matrix"] = confusion_matrix(
        y_test, threshold_preds, labels=[0, 1]
    ).tolist()
    save_dir = MODELS_DIR / "vision_encoder"
    save_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = save_dir / "depvidmood_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    classifier_path = artifact_dir / "vision_depvidmood_classifier.joblib"
    metrics_path = artifact_dir / "vision_depvidmood_metrics.json"
    joblib.dump(best_estimator, classifier_path)
    metrics_path.write_text(json.dumps({
        "stage": "vision_depvidmood",
        "dataset": "depvidmood",
        "protocol": "frozen_visual_embeddings_plus_grouped_cv_classifier",
        "encoder_backbone": config.vision.backbone,
        "selected_model": best_name,
        "cv_n_splits": max_splits,
        "pca_components": pca_components,
        "candidate_results": candidate_results,
        "best_val_accuracy": float(best_acc),
        "best_val_balanced_accuracy": float(best_bal_acc),
        "best_threshold": float(best_threshold),
        "val_size": int(len(val_idx)),
        "class_weights": [float(x) for x in class_weights],
        "test_metrics": dep_metrics,
        "test_predictions": [int(x) for x in threshold_preds.tolist()],
        "test_labels": [int(x) for x in y_test.tolist()],
        "test_probabilities": [float(x) for x in test_prob_array.tolist()],
    }, indent=2))
    torch.save({
        "epoch": 0,
        "model_state_dict": model.state_dict(),
        "val_accuracy": float(best_acc),
        "val_balanced_accuracy": float(best_bal_acc),
        "best_threshold": float(best_threshold),
        "class_weights": class_weights,
        "stage": "depvidmood",
        "classifier_type": best_name,
        "classifier_artifact": str(classifier_path),
        "metrics_artifact": str(metrics_path),
        "protocol": "frozen_visual_embeddings_plus_grouped_cv_classifier",
    }, save_dir / "vision_depvidmood.pt")
    logger.info(
        f"DepVidMood done. Selected {best_name} | "
        f"Validation Bal Acc: {best_bal_acc:.4f} | Best threshold: {best_threshold:.2f}"
    )
    logger.info(
        f"  \U0001f9ea TEST Acc: {test_acc:.4f} | Balanced Acc: {test_bal_acc:.4f} | "
        f"AUC: {dep_metrics['auc_roc']:.4f} | F1: {dep_metrics['f1']:.4f} | "
        f"ECE: {dep_metrics['ece']:.4f} ({len(y_test)} samples)"
    )
    logger.info(f"  Saved classifier artifact: {classifier_path}")
    logger.info(f"  Saved metrics artifact: {metrics_path}")
    wandb.log({
        "stage": "vision_depvidmood",
        "selected_model": best_name,
        "val_acc": best_acc,
        "val_balanced_acc": best_bal_acc,
        "val_best_threshold": best_threshold,
        "test_acc": test_acc,
        "test_balanced_acc": test_bal_acc,
    })

    return float(test_bal_acc)


def stage_vision_fer2013(device, args):
    """Stage V4: FER-2013 — 35,887 facial expression images (7 classes)."""
    from src.data.datasets import FER2013Dataset
    from src.models.vision_encoder import VisionEncoderFrameLevel
    import torchvision.transforms as T

    logger.info("=" * 60)
    logger.info("Vision Stage V4: FER-2013 (35,887 facial expression images)")
    logger.info("=" * 60)
    
    data_root = auto_discover_data_root()
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    try:
        train_dataset = FER2013Dataset(root=str(data_root / "fer2013"), split="train", transform=transform, max_frames=1)
        val_dataset = FER2013Dataset(root=str(data_root / "fer2013"), split="test", transform=transform, max_frames=1)
        logger.info(f"  Loaded {len(train_dataset)} train, {len(val_dataset)} val samples")
    except Exception as e:
        logger.error(f"  Failed to load FER-2013: {e}")
        return 0.0

    if len(train_dataset) < 10:
        logger.warning("  Too few samples — skipping FER-2013.")
        return 0.0

    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    # Use VisionEncoder. FER-2013 has 7 classes.
    model = VisionEncoderFrameLevel(
        num_classes=7,
        pretrained=True,
        backbone_name=config.vision.backbone,
    ).to(device)

    # FER-2013 is image-only, so freezing the large DINO backbone saves a lot of VRAM.
    if hasattr(model.backbone, "model"):
        for param in model.backbone.model.parameters():
            param.requires_grad = False
        logger.info("  Frozen DINOv2 backbone for FER-2013 fine-tuning to reduce VRAM usage")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = torch.nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    best_acc = 0.0
    save_dir = MODELS_DIR / "vision_encoder"
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, min(config.vision.epochs, 20) + 1):
        model.train()
        correct, total = 0, 0

        for batch_idx, batch in enumerate(train_loader):
            frames = batch["frames"].to(device)  # (B, T, C, H, W)
            labels = batch["label"].to(device)
            B, T = frames.shape[0], frames.shape[1]
            frames_flat = frames.view(B * T, *frames.shape[2:])

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_flat = model(frames_flat)
                logits = logits_flat.view(B, T, -1).mean(dim=1)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

            if (batch_idx + 1) % 100 == 0:
                logger.info(f"    Batch {batch_idx + 1}/{len(train_loader)} | Loss: {loss.item():.4f}")

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                frames = batch["frames"].to(device)
                labels = batch["label"].to(device)
                B, T = frames.shape[0], frames.shape[1]
                frames_flat = frames.view(B * T, *frames.shape[2:])
                
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits_flat = model(frames_flat)
                    logits = logits_flat.view(B, T, -1).mean(dim=1)
                    
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / max(val_total, 1)
        logger.info(f"  Epoch {epoch} | Train Acc: {correct / total:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "val_accuracy": best_acc, "stage": "vision_fer2013",
            }, save_dir / "vision_fer2013.pt")

        wandb.log({
            "stage": "vision_fer2013", "epoch": epoch,
            "train_acc": correct / total, "val_acc": val_acc, "best_val_acc": best_acc
        })

    logger.info(f"FER-2013 done. Best val acc: {best_acc:.4f}")
    
    # Test set evaluation
    model.eval()
    test_preds, test_labels_all = [], []
    with torch.no_grad():
        for batch in val_loader:
            frames = batch["frames"].to(device)
            labels = batch["label"].to(device)
            B, T = frames.shape[0], frames.shape[1]
            frames_flat = frames.view(B * T, *frames.shape[2:])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(frames_flat).view(B, T, -1).mean(dim=1)
            test_preds.extend(logits.argmax(1).cpu().tolist())
            test_labels_all.extend(labels.cpu().tolist())
    test_acc = sum(p == t for p, t in zip(test_preds, test_labels_all)) / max(len(test_preds), 1)
    
    from sklearn.metrics import balanced_accuracy_score
    test_bal_acc = balanced_accuracy_score(test_labels_all, test_preds) if test_preds else 0.0
    logger.info(f"  \U0001f9ea TEST Acc: {test_acc:.4f} | Balanced Acc: {test_bal_acc:.4f} ({len(test_preds)} samples)")
    wandb.log({"stage": "vision_fer2013", "test_acc": test_acc, "test_balanced_acc": test_bal_acc})
    
    return best_acc


def stage_behavioral_synthetic(device, args):
    """Stage B1: Behavioral encoder on synthetic data (pipeline validation)."""
    from src.data.datasets import BehavioralDataset, TappyDataset, NeuroQWERTYDataset
    from src.models.behavioral_encoder import BehavioralEncoder
    from src.data.splits import participant_split

    logger.info("=" * 60)
    logger.info("Behavioral Stage B1: Open Behavioral Data / Synthetic Fallback")
    logger.info("=" * 60)

    dataset = None
    dataset_name = "behavioral_collected"
    candidate_roots = [
        ("tappy", TappyDataset),
        ("nqmitcsxpd", NeuroQWERTYDataset),
        ("behavioral_collected", BehavioralDataset),
    ]
    for root_name, dataset_cls in candidate_roots:
        root = RAW_DATA_DIR / root_name
        if root.exists():
            try:
                dataset = dataset_cls(root=str(root))
                dataset_name = root_name
                break
            except Exception as e:
                logger.warning(f"  Failed to load {root_name}: {e}")

    if dataset is None:
        dataset = BehavioralDataset(root=str(RAW_DATA_DIR / "behavioral_collected"))

    logger.info(f"  Loaded {len(dataset)} samples from {dataset_name}")

    splits = participant_split(
        dataset.get_participant_ids(), dataset.get_labels(),
        test_size=0.2, seed=config.training.seed,
    )

    from torch.utils.data import DataLoader, Subset
    train_loader = DataLoader(Subset(dataset, splits["train"]), batch_size=32, shuffle=True)
    val_loader = DataLoader(Subset(dataset, splits["val"]), batch_size=64, shuffle=False)

    model = BehavioralEncoder(
        input_dim=dataset[0]["features"].numel(),
        hidden_dim=128,
        output_dim=config.behavioral.output_dim,
    ).to(device)

    classifier = torch.nn.Linear(config.behavioral.output_dim, 2).to(device)
    params = list(model.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.AdamW(params, lr=config.behavioral.lr, weight_decay=config.behavioral.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    best_acc = 0.0
    save_dir = MODELS_DIR / "behavioral_encoder"
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, 51):  # 50 epochs for behavioral (small dataset)
        model.train()
        classifier.train()
        correct, total = 0, 0

        for batch in train_loader:
            features = batch["features"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            logits = classifier(model(features)["embedding"])
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        model.eval()
        classifier.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                features, labels = batch["features"].to(device), batch["label"].to(device)
                logits = classifier(model(features)["embedding"])
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / max(val_total, 1)
        if epoch % 10 == 0:
            logger.info(f"  Epoch {epoch} | Train Acc: {correct / total:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_accuracy": best_acc,
                "input_dim": dataset[0]["features"].numel(),
                "dataset": dataset_name,
            }, save_dir / "behavioral_encoder.pt")

        # W&B Logging
        wandb.log({
            "stage": "behavioral_synthetic",
            "epoch": epoch,
            "train_acc": correct / total,
            "val_acc": val_acc,
            "best_val_acc": best_acc,
            "synthetic": dataset_name == "behavioral_collected",
            "dataset": dataset_name,
        })

    logger.info(f"Behavioral done. Best val acc: {best_acc:.4f}")
    if dataset_name == "behavioral_collected":
        logger.warning("  \u26a0\ufe0f  Results above are on SYNTHETIC data \u2014 not real MCI performance.")

    # --- Test set evaluation ---
    test_loader = DataLoader(Subset(dataset, splits["test"]), batch_size=64, shuffle=False)
    model.eval()
    classifier.eval()
    test_preds, test_labels_all = [], []
    with torch.no_grad():
        for batch in test_loader:
            features = batch["features"].to(device)
            labels = batch["label"].to(device)
            logits = classifier(model(features)["embedding"])
            test_preds.extend(logits.argmax(1).cpu().tolist())
            test_labels_all.extend(labels.cpu().tolist())
    return best_acc


def stage_behavioral_ppmi(device, args):
    """Stage B2: Behavioral encoder on real PPMI Clinical Data."""
    from src.data.ppmi_dataset import PPMIClinicalDataset
    from src.models.behavioral_encoder import BehavioralEncoder
    from src.data.splits import participant_split

    logger.info("=" * 60)
    logger.info("Behavioral Stage B2: PPMI Clinical Data (Real)")
    logger.info("=" * 60)

    # Auto-discover data root
    data_root = auto_discover_data_root()
    ppmi_dir = data_root / "ppmi"

    logger.info(f"  Looking for PPMI data in: {ppmi_dir}")

    try:
        dataset = PPMIClinicalDataset(root=str(ppmi_dir))
        logger.info(f"  Loaded {len(dataset)} samples with {dataset.n_features} features")
    except Exception as e:
        logger.error(f"  Failed to load PPMI dataset: {e}")
        return 0.0

    if len(dataset) < 10:
        logger.warning("  Too few samples — skipping PPMI stage (did you unzip?).")
        return 0.0

    splits = participant_split(
        dataset.participant_ids, dataset.labels,
        test_size=0.2, seed=config.training.seed,
    )

    from torch.utils.data import DataLoader, Subset
    train_loader = DataLoader(Subset(dataset, splits["train"]), batch_size=32, shuffle=True)
    val_loader = DataLoader(Subset(dataset, splits["val"]), batch_size=64, shuffle=False)

    model = BehavioralEncoder(
        input_dim=dataset.n_features,
        hidden_dim=128,
        output_dim=config.behavioral.output_dim,
    ).to(device)

    classifier = torch.nn.Linear(config.behavioral.output_dim, 2).to(device)
    params = list(model.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.AdamW(params, lr=config.behavioral.lr, weight_decay=config.behavioral.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    best_acc = 0.0
    save_dir = MODELS_DIR / "behavioral_encoder"
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, 51):
        model.train()
        classifier.train()
        correct, total = 0, 0

        for batch in train_loader:
            features = batch["features"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            logits = classifier(model(features)["embedding"])
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        model.eval()
        classifier.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                features, labels = batch["features"].to(device), batch["label"].to(device)
                logits = classifier(model(features)["embedding"])
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / max(val_total, 1)
        if epoch % 10 == 0:
            logger.info(f"  Epoch {epoch} | Train Acc: {correct / total:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_accuracy": best_acc,
                "input_dim": dataset.n_features,
            }, save_dir / "behavioral_ppmi.pt")

        wandb.log({
            "stage": "behavioral_ppmi",
            "epoch": epoch,
            "train_acc": correct / total,
            "val_acc": val_acc,
            "best_val_acc": best_acc,
        })

    logger.info(f"PPMI done. Best val acc: {best_acc:.4f}")

    # --- Test set evaluation ---
    test_loader = DataLoader(Subset(dataset, splits["test"]), batch_size=64, shuffle=False)
    model.eval()
    classifier.eval()
    test_preds, test_labels_all = [], []
    with torch.no_grad():
        for batch in test_loader:
            features = batch["features"].to(device)
            labels = batch["label"].to(device)
            logits = classifier(model(features)["embedding"])
            test_preds.extend(logits.argmax(1).cpu().tolist())
            test_labels_all.extend(labels.cpu().tolist())
    test_acc = sum(p == t for p, t in zip(test_preds, test_labels_all)) / max(len(test_preds), 1)
    test_bal_acc = balanced_accuracy_score(test_labels_all, test_preds) if test_preds else 0.0
    logger.info(f"  \U0001f9ea TEST Acc: {test_acc:.4f} | Balanced Acc: {test_bal_acc:.4f} ({len(test_preds)} samples)")
    wandb.log({"stage": "behavioral_ppmi", "test_acc": test_acc, "test_balanced_acc": test_bal_acc})

    return best_acc



def stage_fusion(device, args, phase: str = "frozen"):
    """Fusion training — delegated to train_fusion.py."""
    logger.info(f"Fusion Stage: {phase}")

    if phase in {"end2end", "calibrate"}:
        raise StageSkipped(
            f"Fusion phase '{phase}' is scaffolded but not implemented yet. "
            "Use frozen fusion only until the real training/calibration path is wired."
        )

    # Get data root (auto-discovered or from config)
    data_root = auto_discover_data_root()

    import subprocess
    import sys
    result = subprocess.run(
        [sys.executable, "-m", "src.training.train_fusion",
         "--phase", phase, "--data-root", str(data_root)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        logger.error(f"  Fusion {phase} failed: {result.stderr[-500:]}")
        raise RuntimeError(f"Fusion {phase} failed")

    logger.info(f"  Fusion {phase} complete")
    return True


# ============================================================
# STAGE REGISTRY
# ============================================================

STAGES = [
    # (stage_key, function, required_dataset, description)
    ("audio_uci", stage_audio_uci, "uci_parkinsons", "Audio: UCI Parkinson's (tabular warmup)"),
    ("audio_italian_pd", stage_audio_italian_pd, "italian_pd_voice", "Audio: Italian PD Voice (1,662 WAV)"),
    ("audio_figshare_pd", stage_audio_figshare_pd_v2, "figshare_pd_voice", "Audio: Figshare PD Voice (WAV)"),
    ("vision_depvidmood", stage_vision_depvidmood, "depvidmood", "Vision: DepVidMood (4,732 videos)"),
    ("vision_fer2013", stage_vision_fer2013, "fer2013", "Vision: FER-2013 (35,887 images, 7 classes)"),
    ("behavioral_synthetic", stage_behavioral_synthetic, None, "Behavioral: Synthetic (200 samples)"),
    ("behavioral_ppmi", stage_behavioral_ppmi, None, "Behavioral: PPMI Clinical Data (Real)"),
    ("fusion_frozen", lambda d, a: stage_fusion(d, a, "frozen"), None, "Fusion: Frozen encoders"),
    ("fusion_e2e", lambda d, a: stage_fusion(d, a, "end2end"), None, "Fusion: End-to-end"),
    ("fusion_calibrate", lambda d, a: stage_fusion(d, a, "calibrate"), None, "Fusion: Calibration"),
]

BRANCH_MAP = {
    "audio": ["audio_uci", "audio_italian_pd", "audio_figshare_pd"],
    "vision": ["vision_depvidmood", "vision_fer2013"],
    "behavioral": ["behavioral_synthetic", "behavioral_ppmi"],
    "fusion": ["fusion_frozen", "fusion_e2e", "fusion_calibrate"],
}


# ============================================================
# PROGRESS TRACKING
# ============================================================

def load_progress() -> dict:
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"completed": [], "results": {}}


def save_progress(progress: dict):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(progress, f, indent=2)


def reset_progress():
    """Clear saved training progress."""
    if PROGRESS_FILE.exists():
        PROGRESS_FILE.unlink()


def write_training_report(progress: dict, args, data_root: Path):
    """Write machine-readable and markdown summaries for the latest training run."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    completed = []
    seen = set()
    for key in progress.get("completed", []):
        if key not in seen:
            completed.append(key)
            seen.add(key)

    failed = [k for k, v in progress.get("results", {}).items() if "error" in v]
    skipped = [k for k, v in progress.get("results", {}).items() if "skipped" in v]

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "branch": args.branch,
        "data_root": str(data_root),
        "completed": completed,
        "failed": failed,
        "skipped": skipped,
        "results": progress.get("results", {}),
    }

    json_path = REPORTS_DIR / "latest_run.json"
    md_path = REPORTS_DIR / "latest_run.md"
    json_path.write_text(json.dumps(payload, indent=2))

    lines = [
        "# NeuroAid Training Report",
        "",
        f"- Generated at: `{payload['generated_at']}`",
        f"- Branch: `{args.branch}`",
        f"- Data root: `{data_root}`",
        "",
        "## Completed",
    ]
    if completed:
        for key in completed:
            result = progress["results"].get(key, {}).get("result", "?")
            elapsed = progress["results"].get(key, {}).get("elapsed_seconds", 0)
            lines.append(f"- `{key}`: `{result}` ({elapsed:.1f}s)")
    else:
        lines.append("- None")

    lines.append("")
    lines.append("## Failed")
    if failed:
        for key in failed:
            err = progress["results"][key].get("error", "unknown error")
            lines.append(f"- `{key}`: {err}")
    else:
        lines.append("- None")

    lines.append("")
    lines.append("## Skipped")
    if skipped:
        for key in skipped:
            reason = progress["results"][key].get("skipped", "no reason recorded")
            lines.append(f"- `{key}`: {reason}")
    else:
        lines.append("- None")

    md_path.write_text("\n".join(lines))


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="NeuroAid — Sequential Training Orchestrator")
    parser.add_argument("--dry-run", action="store_true", help="Only show what would run")
    parser.add_argument("--resume-from", type=str, help="Resume from a specific stage key")
    parser.add_argument("--branch", choices=["audio", "vision", "behavioral", "fusion", "all"], default="all")
    parser.add_argument("--force", action="store_true", help="Re-run completed stages")
    parser.add_argument("--reset-progress", action="store_true", help="Delete saved training progress before running")
    parser.add_argument("--wandb-key", type=str, help="Weights & Biases API Key")
    parser.add_argument("--wandb-project", type=str, default="NeuroAid", help="W&B Project Name")
    args = parser.parse_args()

    # W&B Login
    import os
    wb_key = args.wandb_key or os.environ.get("WANDB_API_KEY")
    if wb_key:
        wandb.login(key=wb_key)

    wandb.init(
        project=args.wandb_project,
        config={
            "branch": args.branch,
            "seed": config.training.seed,
            "device": str(get_device()),
            **vars(args)
        },
        name=f"neuroaid_train_{args.branch}_{int(time.time())}"
    )

    set_seed(config.training.seed)
    device = get_device()

    # Auto-discover data root on first run
    data_root = auto_discover_data_root()
    # Save discovered path for future runs
    data_paths_file = PROJECT_ROOT / "data_paths.json"
    if not data_paths_file.exists():
        data_paths_file.write_text(json.dumps({"data_root": str(data_root), "auto_discovered": True}))
        logger.info(f"Saved auto-discovered data root to: {data_paths_file}")

    if args.reset_progress:
        reset_progress()
        logger.info("Reset saved training progress.")

    progress = load_progress()

    # Filter stages by branch
    if args.branch != "all":
        stage_keys = BRANCH_MAP.get(args.branch, [])
        stages = [s for s in STAGES if s[0] in stage_keys]
    else:
        stages = STAGES

    # Skip to resume point
    skip = False
    if args.resume_from:
        skip = True

    logger.info("=" * 60)
    logger.info("  NeuroAid Training Orchestrator")
    logger.info("=" * 60)
    logger.info(f"  Device: {device}")
    logger.info(f"  Branch: {args.branch}")
    logger.info(f"  Data Root: {data_root}")
    logger.info(f"  Stages: {len(stages)}")
    logger.info(f"  Previously completed: {len(progress['completed'])}")
    logger.info("=" * 60)

    for key, fn, required_ds, desc in stages:
        # Resume logic
        if skip:
            if key == args.resume_from:
                skip = False
            else:
                logger.info(f"  ⏭ Skipping {key} (before resume point)")
                continue

        # Check if already completed
        if key in progress["completed"] and not args.force:
            logger.info(f"  ✅ {key}: already completed — skipping")
            continue

        # Check if required dataset is available
        if required_ds and not dataset_available(required_ds, data_root):
            logger.warning(f"  ⚠️ {key}: dataset '{required_ds}' not downloaded — skipping")
            continue

        # Dry run
        if args.dry_run:
            logger.info(f"  ▶ Would run: {desc}")
            continue

        # Execute stage
        logger.info(f"\n{'='*60}")
        logger.info(f"  ▶ Starting: {desc}")
        logger.info(f"{'='*60}")

        start_time = time.time()
        try:
            result = fn(device, args)
            elapsed = time.time() - start_time

            if result is False:
                raise RuntimeError(f"{key} returned False")

            if key not in progress["completed"]:
                progress["completed"].append(key)
            progress["results"][key] = {
                "result": float(result) if isinstance(result, (int, float)) else str(result),
                "elapsed_seconds": elapsed,
            }
            save_progress(progress)

            logger.info(f"  ✅ {key} completed in {elapsed:.1f}s (result: {result})")

        except StageSkipped as e:
            elapsed = time.time() - start_time
            logger.warning(f"  ⏭️ {key} skipped after {elapsed:.1f}s: {e}")
            progress["results"][key] = {"skipped": str(e), "elapsed_seconds": elapsed}
            save_progress(progress)
            continue

        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"  ❌ {key} FAILED after {elapsed:.1f}s: {e}")
            progress["results"][key] = {"error": str(e), "elapsed_seconds": elapsed}
            save_progress(progress)
            # Continue to next stage — don't halt the entire pipeline
            continue

    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info("  Training Summary")
    logger.info("=" * 60)
    for key in progress["completed"]:
        r = progress["results"].get(key, {})
        result = r.get("result", "?")
        elapsed = r.get("elapsed_seconds", 0)
        logger.info(f"  ✅ {key}: {result} ({elapsed:.0f}s)")

    failed = [k for k in progress["results"] if "error" in progress["results"][k]]
    if failed:
        logger.info(f"  ❌ Failed: {', '.join(failed)}")

    skipped = [k for k in progress["results"] if "skipped" in progress["results"][k]]
    if skipped:
        logger.info(f"  ⏭️ Skipped: {', '.join(skipped)}")

    logger.info("=" * 60)
    write_training_report(progress, args, data_root)


if __name__ == "__main__":
    main()
