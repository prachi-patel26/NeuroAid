"""
NeuroAid — PyTorch Dataset Classes

Each dataset class handles loading, preprocessing, and returning
samples in a format ready for NeuroAid's modality encoders.

All datasets enforce participant-level grouping for splitting.
"""

import csv
import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
import pandas as pd

logger = logging.getLogger(__name__)


# ============================================================
# BASE DATASET
# ============================================================

class NeuroAidBaseDataset(Dataset):
    """
    Base class for NeuroAid datasets.
    Enforces participant ID tracking for no-leakage splitting.
    """

    def __init__(self, root: str, split: str = "train", transform: Callable | None = None):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.samples: list[dict] = []
        self.participant_ids: list[str] = []
        self.labels: list[int] = []

    def __len__(self) -> int:
        return len(self.samples)

    def get_participant_ids(self) -> np.ndarray:
        """Return participant IDs for all samples (used for splitting)."""
        return np.array(self.participant_ids)

    def get_labels(self) -> np.ndarray:
        """Return labels for all samples (used for stratified splitting)."""
        return np.array(self.labels)


# ============================================================
# AUDIO DATASETS
# ============================================================

class UCIParkinsonDataset(NeuroAidBaseDataset):
    """
    UCI Parkinson's Disease Dataset.
    195 samples, 31 subjects, 22 MDVP acoustic features.

    Features include: MDVP:Fo(Hz), MDVP:Fhi(Hz), MDVP:Flo(Hz),
    MDVP:Jitter(%), MDVP:Jitter(Abs), MDVP:RAP, MDVP:PPQ,
    Jitter:DDP, MDVP:Shimmer, MDVP:Shimmer(dB), Shimmer:APQ3,
    Shimmer:APQ5, MDVP:APQ, Shimmer:DDA, NHR, HNR, RPDE, DFA,
    spread1, spread2, D2, PPE

    Label: 'status' (1 = PD, 0 = healthy)
    Participant: 'name' column
    """

    def __init__(self, root: str, split: str = "train", transform: Callable | None = None):
        super().__init__(root, split, transform)
        self._load_data()

    def _load_data(self):
        """Load the UCI Parkinson's CSV file."""
        # Find the CSV (may be in a subdirectory depending on download method)
        csv_files = list(self.root.rglob("parkinsons.data")) + list(self.root.rglob("*.csv"))

        if not csv_files:
            raise FileNotFoundError(
                f"No data files found in {self.root}. "
                f"Run: python -m src.data.download --dataset uci_parkinsons"
            )

        data_path = csv_files[0]
        df = pd.read_csv(data_path)

        # Extract participant IDs from 'name' column (e.g., 'phon_R01_S01_1' → 'S01')
        if "name" in df.columns:
            df["participant_id"] = df["name"].apply(lambda x: x.split("_")[2] if "_" in x else x)
        else:
            df["participant_id"] = [f"P{i:03d}" for i in range(len(df))]

        # Feature columns (all except name and status)
        feature_cols = [
            col for col in df.columns
            if col not in ["name", "status", "participant_id"]
        ]

        for _, row in df.iterrows():
            features = row[feature_cols].values.astype(np.float32)
            label = int(row["status"]) if "status" in df.columns else 0
            pid = row["participant_id"]

            self.samples.append({
                "features": features,
                "label": label,
                "participant_id": pid,
            })
            self.participant_ids.append(pid)
            self.labels.append(label)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        features = torch.tensor(sample["features"], dtype=torch.float32)

        if self.transform:
            features = self.transform(features)

        return {
            "features": features,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "participant_id": sample["participant_id"],
        }


class DAICWOZDataset(NeuroAidBaseDataset):
    """
    DAIC-WOZ: Distress Analysis Interview Corpus.
    189 sessions with audio, video, and transcripts.
    Ground truth: PHQ-8 depression scores.

    Expects data structured as:
        daic_woz/
        ├── <session_id>/
        │   ├── audio.wav
        │   ├── video.mp4 (if available)
        │   └── transcript.csv
        └── metadata.csv (participant ID, PHQ-8 score, split)
    """

    DEPRESSION_THRESHOLD = 10  # PHQ-8 >= 10 = depressed

    def __init__(
        self,
        root: str,
        split: str = "train",
        modality: str = "audio",
        transform: Callable | None = None,
    ):
        super().__init__(root, split, transform)
        self.modality = modality
        self._load_data()

    def _load_data(self):
        """Load DAIC-WOZ metadata and index sessions."""
        metadata_path = self.root / "metadata.csv"

        if not metadata_path.exists():
            # Try alternative metadata locations
            alt_paths = list(self.root.rglob("*_labels*.csv")) + list(self.root.rglob("*metadata*.csv"))
            if alt_paths:
                metadata_path = alt_paths[0]
            else:
                raise FileNotFoundError(
                    f"No metadata found in {self.root}. "
                    f"Place DAIC-WOZ data with a metadata.csv (columns: participant_id, phq8_score)"
                )

        df = pd.read_csv(metadata_path)

        # Normalize column names
        df.columns = df.columns.str.lower().str.strip()

        # Try to find relevant columns
        pid_col = next((c for c in df.columns if "participant" in c or "id" in c), df.columns[0])
        score_col = next((c for c in df.columns if "phq" in c or "score" in c or "label" in c), None)

        for _, row in df.iterrows():
            pid = str(row[pid_col])

            # Determine label
            if score_col and pd.notna(row[score_col]):
                phq_score = float(row[score_col])
                label = 1 if phq_score >= self.DEPRESSION_THRESHOLD else 0
            else:
                label = 0

            # Find session data
            session_dir = self.root / pid
            if not session_dir.exists():
                # Try numeric padding
                session_dir = self.root / f"{int(pid):03d}" if pid.isdigit() else session_dir
                if not session_dir.exists():
                    continue

            self.samples.append({
                "session_dir": session_dir,
                "participant_id": pid,
                "label": label,
                "phq_score": phq_score if score_col and pd.notna(row[score_col]) else None,
            })
            self.participant_ids.append(pid)
            self.labels.append(label)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        result = {
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "participant_id": sample["participant_id"],
        }

        session_dir = sample["session_dir"]

        # Load audio if requested
        if self.modality in ("audio", "multimodal"):
            audio_files = list(session_dir.glob("*.wav")) + list(session_dir.glob("*.flac"))
            if audio_files:
                import torchaudio
                waveform, sr = torchaudio.load(str(audio_files[0]))
                if self.transform:
                    waveform = self.transform(waveform)
                result["audio"] = waveform
                result["sample_rate"] = sr

        # Load video path if requested
        if self.modality in ("video", "multimodal"):
            video_files = list(session_dir.glob("*.mp4")) + list(session_dir.glob("*.avi"))
            if video_files:
                result["video_path"] = str(video_files[0])

        return result


class BehavioralDataset(NeuroAidBaseDataset):
    """
    Behavioral Digital Biomarkers Dataset.
    Loads pre-extracted keystroke, reaction time, clock drawing,
    and digit span features.

    Expects data structured as:
        behavioral_collected/
        ├── features.csv  (columns: participant_id, label, ht_mean, ht_std, ...)
        └── raw_logs/     (optional raw event logs)
    """

    def __init__(self, root: str, split: str = "train", transform: Callable | None = None):
        super().__init__(root, split, transform)
        self._load_data()

    def _load_data(self):
        """Load behavioral features."""
        features_path = self.root / "features.csv"

        if not features_path.exists():
            # Generate synthetic data for pipeline validation
            self._generate_synthetic()
            return

        df = pd.read_csv(features_path)

        pid_col = next((c for c in df.columns if "participant" in c or "id" in c), "participant_id")
        label_col = next((c for c in df.columns if "label" in c or "mci" in c), "label")
        feature_cols = [c for c in df.columns if c not in [pid_col, label_col]]

        for _, row in df.iterrows():
            pid = str(row[pid_col])
            label = int(row[label_col])
            features = row[feature_cols].values.astype(np.float32)

            self.samples.append({
                "features": features,
                "label": label,
                "participant_id": pid,
            })
            self.participant_ids.append(pid)
            self.labels.append(label)

    def _generate_synthetic(self, n_samples: int = 200, n_features: int = 20):
        """
        Generate synthetic behavioral data for pipeline validation.
        MCI samples have higher hold times, flight times, and RT variance.
        """
        rng = np.random.RandomState(42)

        for i in range(n_samples):
            is_mci = i >= n_samples // 2
            pid = f"SYN_{i:04d}"

            if is_mci:
                # MCI: slightly elevated, realistic overlap with healthy
                # (loc=0.15, scale=0.4 → ~65-70% separability, not 100%)
                features = rng.normal(loc=0.15, scale=0.4, size=n_features).astype(np.float32)
            else:
                # Healthy: slightly lower, wide overlap with MCI
                features = rng.normal(loc=-0.05, scale=0.35, size=n_features).astype(np.float32)

            self.samples.append({
                "features": features,
                "label": int(is_mci),
                "participant_id": pid,
            })
            self.participant_ids.append(pid)
            self.labels.append(int(is_mci))

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        features = torch.tensor(sample["features"], dtype=torch.float32)

        if self.transform:
            features = self.transform(features)

        return {
            "features": features,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "participant_id": sample["participant_id"],
        }


class TappyDataset(NeuroAidBaseDataset):
    """
    PhysioNet Tappy keystroke dataset.

    Builds participant-level behavioral feature vectors by aggregating numeric
    columns from one or more CSV/TSV files.
    """

    def __init__(self, root: str, split: str = "train", transform: Callable | None = None):
        super().__init__(root, split, transform)
        self.feature_names: list[str] = []
        self._load_data()

    def _load_data(self):
        files = list(self.root.rglob("*.csv")) + list(self.root.rglob("*.tsv")) + list(self.root.rglob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No CSV/TSV files found in {self.root}")

        frames = []
        for path in files:
            if path.suffix.lower() == ".txt":
                parsed = self._parse_tappy_text(path)
                if parsed is not None and not parsed.empty:
                    frames.append(parsed)
                continue

            sep = "\t" if path.suffix.lower() == ".tsv" else ","
            try:
                frames.append(pd.read_csv(path, sep=sep))
            except Exception:
                continue

        if not frames:
            raise RuntimeError(f"Could not parse any files under {self.root}")

        df = pd.concat(frames, ignore_index=True)
        df.columns = [str(c).strip().lower() for c in df.columns]

        pid_col = next((c for c in df.columns if "subject" in c or "participant" in c or c == "id"), df.columns[0])
        label_col = next((c for c in df.columns if "parkinson" in c or "status" in c or "label" in c or "class" in c), None)

        numeric_cols = [c for c in df.columns if c != pid_col and pd.api.types.is_numeric_dtype(df[c])]
        if label_col in numeric_cols:
            numeric_cols.remove(label_col)
        self.feature_names = []

        grouped = df.groupby(pid_col, dropna=True)
        stats_frames = []
        labels = {}
        for pid, g in grouped:
            stats = {}
            for col in numeric_cols:
                values = pd.to_numeric(g[col], errors="coerce").dropna()
                if values.empty:
                    continue
                stats[f"{col}_mean"] = float(values.mean())
                stats[f"{col}_std"] = float(values.std(ddof=0) if len(values) > 1 else 0.0)
            if not stats:
                continue
            stats["participant_id"] = str(pid)
            if label_col is not None:
                raw = g[label_col].iloc[0]
                raw_str = str(raw).lower()
                labels[str(pid)] = 1 if any(k in raw_str for k in ["1", "true", "yes", "pd", "park"]) else int(float(raw)) if str(raw).replace(".", "", 1).isdigit() else 0
            else:
                labels[str(pid)] = 0
            stats_frames.append(stats)

        feature_df = pd.DataFrame(stats_frames).fillna(0.0)
        self.feature_names = [c for c in feature_df.columns if c != "participant_id"]

        for _, row in feature_df.iterrows():
            pid = str(row["participant_id"])
            features = row[self.feature_names].values.astype(np.float32)
            label = int(labels.get(pid, 0))
            self.samples.append({"features": features, "label": label, "participant_id": pid})
            self.participant_ids.append(pid)
            self.labels.append(label)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        features = torch.tensor(sample["features"], dtype=torch.float32)
        if self.transform:
            features = self.transform(features)
        return {
            "features": features,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "participant_id": sample["participant_id"],
        }

    def _parse_tappy_text(self, path: Path) -> pd.DataFrame | None:
        """
        Parse Tappy text files.

        The PhysioNet Tappy release contains plain-text event files and user
        metadata text files, so we aggregate them into a numeric row per file.
        """
        try:
            text = path.read_text(errors="ignore").strip()
        except Exception:
            return None

        if not text:
            return None

        # User metadata files
        if path.name.lower().startswith("user_"):
            pid = path.stem.replace("User_", "").replace("user_", "")
            lower = text.lower()
            label = 1 if "parkinson" in lower or "pd" in lower else 0
            age = self._extract_first_number(lower, default=0.0)
            return pd.DataFrame([{
                "participant_id": pid,
                "label": label,
                "age": age,
            }])

        # Archived per-session typing logs
        pid = path.stem.split("_")[0]
        rows = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parts = [p for p in re.split(r"[,\t; ]+", stripped) if p]
            numeric = []
            for part in parts:
                try:
                    numeric.append(float(part))
                except ValueError:
                    continue
            if numeric:
                rows.append(numeric)

        if not rows:
            return None

        width = max(len(r) for r in rows)
        padded = [r + [0.0] * (width - len(r)) for r in rows]
        arr = np.asarray(padded, dtype=np.float32)
        summary = {
            "participant_id": pid,
            "label": 0,
            "session_length": float(arr.shape[0]),
        }
        for idx in range(min(width, 8)):
            col = arr[:, idx]
            summary[f"col{idx}_mean"] = float(col.mean())
            summary[f"col{idx}_std"] = float(col.std())
            summary[f"col{idx}_min"] = float(col.min())
            summary[f"col{idx}_max"] = float(col.max())
        return pd.DataFrame([summary])

    @staticmethod
    def _extract_first_number(text: str, default: float = 0.0) -> float:
        match = re.search(r"[-+]?\d*\.?\d+", text)
        return float(match.group()) if match else default


class NeuroQWERTYDataset(TappyDataset):
    """PhysioNet neuroQWERTY dataset using the same participant-level aggregation strategy."""


class LMVDDataset(NeuroAidBaseDataset):
    """
    LMVD public release loader.

    The open release may contain processed audio and visual features rather than
    raw media. This loader exposes participant-level aggregated features for
    multimodal baselines and future adapter training.
    """

    def __init__(self, root: str, split: str = "train", transform: Callable | None = None):
        super().__init__(root, split, transform)
        self.audio_feature_names: list[str] = []
        self.vision_feature_names: list[str] = []
        self._load_data()

    def _infer_pid(self, row: pd.Series, fallback_idx: int) -> str:
        for key in row.index:
            key_l = str(key).lower()
            if any(token in key_l for token in ["participant", "subject", "speaker", "id", "video"]):
                value = row[key]
                if pd.notna(value):
                    return Path(str(value)).stem
        return f"lmvd_{fallback_idx:05d}"

    def _infer_label(self, row: pd.Series) -> int:
        for key in row.index:
            key_l = str(key).lower()
            if any(token in key_l for token in ["label", "depress", "phq", "diagnosis", "class"]):
                value = row[key]
                if pd.isna(value):
                    continue
                value_str = str(value).lower()
                if any(token in value_str for token in ["depress", "positive", "case", "1"]):
                    return 1
                if str(value).replace(".", "", 1).isdigit():
                    return 1 if float(value) > 0 else 0
        return 0

    def _load_data(self):
        files = list(self.root.rglob("*.csv")) + list(self.root.rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No LMVD feature files found in {self.root}")

        rows: list[dict[str, Any]] = []
        for path in files:
            df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
            df.columns = [str(c).strip().lower() for c in df.columns]
            for idx, row in df.iterrows():
                pid = self._infer_pid(row, idx)
                label = self._infer_label(row)
                numeric = {k: float(v) for k, v in row.items() if pd.notna(v) and pd.api.types.is_number(v)}
                if not numeric:
                    continue
                prefixed = {}
                for key, value in numeric.items():
                    prefix = "audio" if any(token in key for token in ["audio", "mfcc", "wav", "pitch", "speech"]) else "vision"
                    prefixed[f"{prefix}_{key}"] = value
                prefixed["participant_id"] = pid
                prefixed["label"] = label
                rows.append(prefixed)

        if not rows:
            raise RuntimeError(f"No numeric LMVD features could be extracted from {self.root}")

        feature_df = pd.DataFrame(rows).fillna(0.0)
        grouped = feature_df.groupby("participant_id", dropna=True).mean(numeric_only=True).reset_index()

        self.audio_feature_names = [c for c in grouped.columns if c.startswith("audio_")]
        self.vision_feature_names = [c for c in grouped.columns if c.startswith("vision_")]

        for _, row in grouped.iterrows():
            pid = str(row["participant_id"])
            label = int(round(float(row.get("label", 0))))
            audio_features = row[self.audio_feature_names].values.astype(np.float32) if self.audio_feature_names else np.zeros(1, dtype=np.float32)
            vision_features = row[self.vision_feature_names].values.astype(np.float32) if self.vision_feature_names else np.zeros(1, dtype=np.float32)
            self.samples.append({
                "audio_features": audio_features,
                "vision_features": vision_features,
                "label": label,
                "participant_id": pid,
            })
            self.participant_ids.append(pid)
            self.labels.append(label)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        audio_features = torch.tensor(sample["audio_features"], dtype=torch.float32)
        vision_features = torch.tensor(sample["vision_features"], dtype=torch.float32)
        if self.transform:
            audio_features = self.transform(audio_features)
            vision_features = self.transform(vision_features)
        return {
            "audio_features": audio_features,
            "vision_features": vision_features,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "participant_id": sample["participant_id"],
        }


# ============================================================
# VISION DATASETS (for pre-training encoders)
# ============================================================

class AffectNetDataset(NeuroAidBaseDataset):
    """
    AffectNet Facial Expression Dataset.
    450K annotated images, 8 emotion classes.
    Used for pre-training the ResNet50 vision backbone.

    Expects data structured as:
        affectnet/
        ├── train/
        │   ├── 0/  (Neutral)
        │   ├── 1/  (Happy)
        │   ├── 2/  (Sad)
        │   ├── 3/  (Surprise)
        │   ├── 4/  (Fear)
        │   ├── 5/  (Disgust)
        │   ├── 6/  (Anger)
        │   └── 7/  (Contempt)
        └── val/
            └── (same structure)
    """

    EMOTION_LABELS = ["Neutral", "Happy", "Sad", "Surprise", "Fear", "Disgust", "Anger", "Contempt"]

    def __init__(self, root: str, split: str = "train", transform: Callable | None = None):
        super().__init__(root, split, transform)
        self._load_data()

    def _load_data(self):
        """Load AffectNet images from folder structure."""
        split_dir = self.root / self.split

        if not split_dir.exists():
            # Try without split subdirectory
            split_dir = self.root

        if not split_dir.exists():
            raise FileNotFoundError(
                f"AffectNet data not found at {self.root}. "
                f"Register at: http://mohammadmahoor.com/affectnet/"
            )

        image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

        for class_idx in range(8):
            class_dir = split_dir / str(class_idx)
            if not class_dir.exists():
                continue

            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in image_extensions:
                    # Generate a pseudo participant ID from filename
                    pid = img_path.stem

                    self.samples.append({
                        "image_path": str(img_path),
                        "label": class_idx,
                        "participant_id": pid,
                    })
                    self.participant_ids.append(pid)
                    self.labels.append(class_idx)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        from PIL import Image
        image = Image.open(sample["image_path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "participant_id": sample["participant_id"],
        }


class RAFDBDataset(NeuroAidBaseDataset):
    """
    RAF-DB: Real-world Affective Faces Database.
    ~30K images, 7 emotion classes (basic emotions).
    Used for cross-domain fine-tuning of the vision backbone.

    Expects data structured as:
        raf_db/
        ├── Image/aligned/
        │   ├── train_00001_aligned.jpg
        │   └── ...
        └── EmoLabel/
            └── list_patition_label.txt
    """

    EMOTION_LABELS = ["Surprise", "Fear", "Disgust", "Happy", "Sad", "Anger", "Neutral"]

    def __init__(self, root: str, split: str = "train", transform: Callable | None = None):
        super().__init__(root, split, transform)
        self._load_data()

    def _load_data(self):
        """Load RAF-DB images and labels."""
        label_file = self.root / "EmoLabel" / "list_patition_label.txt"
        image_dir = self.root / "Image" / "aligned"

        if not label_file.exists():
            # Try alternative structure
            label_files = list(self.root.rglob("*label*"))
            if label_files:
                label_file = label_files[0]
            else:
                raise FileNotFoundError(
                    f"RAF-DB labels not found at {self.root}. "
                    f"Register at: http://www.whdeng.cn/RAF/model1.html"
                )

        if not image_dir.exists():
            image_dirs = list(self.root.rglob("aligned"))
            image_dir = image_dirs[0] if image_dirs else self.root

        # Parse label file
        with open(label_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    img_name = parts[0]
                    label = int(parts[1]) - 1  # RAF-DB labels are 1-indexed

                    # Filter by split
                    if self.split == "train" and not img_name.startswith("train"):
                        continue
                    if self.split == "test" and not img_name.startswith("test"):
                        continue

                    # Build aligned image path
                    aligned_name = img_name.replace(".jpg", "_aligned.jpg")
                    img_path = image_dir / aligned_name

                    if not img_path.exists():
                        img_path = image_dir / img_name
                        if not img_path.exists():
                            continue

                    pid = img_name.split("_")[1] if "_" in img_name else img_name

                    self.samples.append({
                        "image_path": str(img_path),
                        "label": label,
                        "participant_id": pid,
                    })
                    self.participant_ids.append(pid)
                    self.labels.append(label)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        from PIL import Image
        image = Image.open(sample["image_path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "participant_id": sample["participant_id"],
        }


# ============================================================
# NEW DATASETS — Downloaded via download.py v2
# ============================================================


class ItalianPDVoiceDataset(NeuroAidBaseDataset):
    """
    Italian Parkinson's Voice & Speech — 1,662 recordings.
    Loaded from HuggingFace Parquet shards.

    Detects whether the data is raw audio (dict with 'array'/'bytes')
    or pre-extracted tabular acoustic features (numeric columns).
    Sets self.is_tabular accordingly so the training stage can
    route to the correct model (AudioEncoderLite vs AudioEncoder).
    """

    # Columns that are metadata, not numeric features
    _META_COLS = {
        "audio", "label", "labels", "status", "class", "target", "diagnosis",
        "speaker_id", "participant_id", "id", "speaker", "subject",
        "path", "file", "filename", "gender", "sex", "age", "name",
    }

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Callable | None = None,
        target_sr: int = 16000,
        allow_unlabeled: bool = False,
    ):
        super().__init__(root, split, transform)
        self.target_sr = target_sr
        self.allow_unlabeled = allow_unlabeled
        self.is_tabular: bool = False
        self.n_features: int = 0
        self._feature_cols: list[str] = []
        self.has_labels: bool = False
        self._load_data()

    def _load_data(self):
        """Load all Parquet shards from the dataset directory."""
        parquet_files = sorted(self.root.glob("*.parquet"))

        if not parquet_files:
            raise FileNotFoundError(
                f"No parquet files found in {self.root}. "
                f"Run: python -m src.data.download --dataset italian_pd_voice"
            )

        schema_logged = False
        found_any_label_signal = False

        for pf in parquet_files:
            df = pd.read_parquet(pf)

            # --- Schema introspection (once) ---
            if not schema_logged:
                logger.info(f"  [ItalianPD] Parquet columns ({len(df.columns)}): {list(df.columns)}")
                logger.info(f"  [ItalianPD] Dtypes: {dict(df.dtypes)}")
                logger.info(f"  [ItalianPD] Shape: {df.shape}, first file: {pf.name}")

                # Detect if data is tabular (no audio column with dict/bytes)
                has_audio_col = "audio" in df.columns
                if has_audio_col:
                    sample_audio = df.iloc[0]["audio"]
                    has_real_audio = isinstance(sample_audio, dict) and (
                        "array" in sample_audio or "bytes" in sample_audio
                    )
                else:
                    has_real_audio = False

                self.is_tabular = not has_real_audio

                if self.is_tabular:
                    # Identify numeric feature columns
                    self._feature_cols = [
                        c for c in df.columns
                        if c.lower() not in self._META_COLS
                        and df[c].dtype in [np.float64, np.float32, np.int64, np.int32, float, int]
                    ]
                    self.n_features = len(self._feature_cols)
                    logger.warning(
                        f"  [ItalianPD] ⚠️  Detected TABULAR dataset ({self.n_features} features). "
                        f"Will use AudioEncoderLite, NOT Wav2Vec 2.0."
                    )
                    logger.info(f"  [ItalianPD] Feature columns: {self._feature_cols[:10]}{'...' if self.n_features > 10 else ''}")
                else:
                    logger.info(f"  [ItalianPD] Detected RAW AUDIO dataset. Will use Wav2Vec 2.0.")

                schema_logged = True

            # Detect label column
            label_col = None
            for candidate in ["label", "labels", "status", "class", "target", "diagnosis"]:
                if candidate in df.columns:
                    label_col = candidate
                    break
            if label_col is not None:
                found_any_label_signal = True

            # Detect participant ID column — try explicit columns first
            pid_col = None
            for candidate in ["speaker_id", "participant_id", "id", "speaker", "subject"]:
                if candidate in df.columns:
                    pid_col = candidate
                    break

            # Fallback: try to extract speaker ID from a filename/path column
            path_col = None
            if pid_col is None:
                for candidate in ["path", "file", "filename", "name"]:
                    if candidate in df.columns:
                        path_col = candidate
                        break

            if pid_col is None and path_col is None:
                # Use unique row index as pseudo-speaker ID (each recording = unique speaker)
                logger.info(
                    f"  [ItalianPD] No speaker ID or path column found. "
                    f"Using row index as unique participant ID to prevent crashes."
                )

            for row_idx in range(len(df)):
                row = df.iloc[row_idx]

                # Extract label (PD=1, HC=0)
                if label_col and pd.notna(row[label_col]):
                    raw_label = row[label_col]
                    if isinstance(raw_label, str):
                        label = 1 if "pd" in raw_label.lower() or "parkinson" in raw_label.lower() else 0
                    else:
                        label = int(raw_label)
                else:
                    label = 0

                # Determine participant ID
                if pid_col:
                    pid = str(row[pid_col])
                elif path_col:
                    fname = str(row[path_col])
                    pid = Path(fname).stem
                else:
                    # Make it globally unique across parquets
                    pid = f"IPD_{pf.stem}_{row_idx:05d}"

                self.samples.append({
                    "parquet_file": str(pf),
                    "row_idx": row_idx,
                    "label": label,
                    "participant_id": pid,
                })
                self.participant_ids.append(pid)
                self.labels.append(label)

        self.has_labels = found_any_label_signal and len(set(self.labels)) > 1

        if not self.has_labels and not self.allow_unlabeled:
            raise ValueError(
                "ItalianPDVoiceDataset appears unlabeled in the current parquet export. "
                "The Hugging Face shard only exposes audio bytes/hash paths, so supervised "
                "PD training should be skipped until a labeled release is available."
            )

        n_unique_pids = len(set(self.participant_ids))
        logger.info(
            f"  [ItalianPD] Loaded {len(self.samples)} samples, "
            f"{n_unique_pids} unique participants, "
            f"{sum(self.labels)} PD / {len(self.labels) - sum(self.labels)} HC"
        )

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        # Lazy-load from parquet
        df = pd.read_parquet(sample["parquet_file"])
        row = df.iloc[sample["row_idx"]]

        # --- Tabular path: return numeric features directly ---
        if self.is_tabular:
            features = row[self._feature_cols].values.astype(np.float32)
            feat_tensor = torch.tensor(features, dtype=torch.float32)
            if self.transform:
                feat_tensor = self.transform(feat_tensor)
            return {
                "features": feat_tensor,
                "label": torch.tensor(sample["label"], dtype=torch.long),
                "participant_id": sample["participant_id"],
            }

        # --- Audio path: extract waveform ---
        audio_data = row.get("audio", None)

        if audio_data is not None and isinstance(audio_data, dict):
            if "array" in audio_data:
                waveform = torch.tensor(audio_data["array"], dtype=torch.float32).unsqueeze(0)
            elif "bytes" in audio_data and audio_data["bytes"] is not None:
                import io
                import soundfile as sf
                data, sr = sf.read(io.BytesIO(audio_data["bytes"]))
                waveform = torch.tensor(data, dtype=torch.float32)
                if waveform.dim() == 1:
                    waveform = waveform.unsqueeze(0)
            else:
                waveform = torch.randn(1, self.target_sr * 3)
        else:
            waveform = torch.randn(1, self.target_sr * 3)

        if self.transform:
            waveform = self.transform(waveform)

        return {
            "audio": waveform,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "participant_id": sample["participant_id"],
        }


class DepVidMoodDataset(NeuroAidBaseDataset):
    """
    DepVidMood: Facial Expression Video Dataset — 4,732 videos.
    Labels: depression severity (not/mild/moderate/severe).
    Folder-organized or CSV-based label discovery.
    """

    SEVERITY_MAP = {
        "not_depressed": 0, "not depressed": 0, "normal": 0, "healthy": 0,
        "mildly_depressed": 1, "mildly depressed": 1, "mild": 1,
        "moderately_depressed": 2, "moderately depressed": 2, "moderate": 2,
        "severely_depressed": 3, "severely depressed": 3, "severe": 3,
        "sad": 1,
        "neutral": 0,
        "happy": 0,
        "angry": 0,
        "anger": 0,
        "fear": 0,
        "fearful": 0,
        "disgust": 0,
        "surprise": 0,
        "surprised": 0,
        "calm": 0,
    }

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Callable | None = None,
        max_frames: int = 30,
        binary: bool = True,
    ):
        super().__init__(root, split, transform)
        self.max_frames = max_frames
        self.binary = binary
        self._load_data()

    def _load_data(self):
        """Discover video files and their labels."""
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm"}
        image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

        # Strategy 1: Folder-organized (class_name/video.mp4)
        found_folders = False
        for search_dir in [self.root / self.split, self.root]:
            if not search_dir.exists():
                continue

            # Recursively find all subdirectories in case Kaggle nested the folders
            all_dirs = [d for d in search_dir.rglob("*") if d.is_dir()]
            for class_dir in sorted(all_dirs):
                if not class_dir.is_dir():
                    continue

                folder_name = class_dir.name.lower().strip()
                severity = self.SEVERITY_MAP.get(folder_name)

                if severity is None:
                    for key, val in self.SEVERITY_MAP.items():
                        if key in folder_name or folder_name in key:
                            severity = val
                            break

                if severity is None:
                    continue

                found_folders = True
                label = (1 if severity > 0 else 0) if self.binary else severity

                for vpath in sorted(class_dir.iterdir()):
                    suffix = vpath.suffix.lower()
                    if suffix in video_exts:
                        # Extract participant prefix: 'subj001_clip02.mp4' -> 'subj001'
                        parts = vpath.stem.split("_")
                        pid = parts[0] if len(parts) >= 2 else vpath.stem
                        self.samples.append({
                            "video_path": str(vpath),
                            "label": label,
                            "severity": severity,
                            "participant_id": pid,
                        })
                        self.participant_ids.append(pid)
                        self.labels.append(label)
                    elif suffix in image_exts:
                        pid = vpath.stem
                        self.samples.append({
                            "image_path": str(vpath),
                            "label": label,
                            "severity": severity,
                            "participant_id": pid,
                        })
                        self.participant_ids.append(pid)
                        self.labels.append(label)

            if found_folders:
                break

        # Strategy 2: CSV-based labels (fallback)
        if not found_folders:
            csv_files = list(self.root.rglob("*.csv"))
            if csv_files:
                df = pd.read_csv(csv_files[0])
                vid_col = next((c for c in df.columns if "file" in c.lower() or "video" in c.lower()), df.columns[0])
                lab_col = next((c for c in df.columns if "label" in c.lower() or "depress" in c.lower()), None)

                if lab_col:
                    for _, row in df.iterrows():
                        vpath = self.root / str(row[vid_col])
                        if not vpath.exists():
                            continue
                        raw_label = str(row[lab_col]).lower().strip()
                        severity = self.SEVERITY_MAP.get(raw_label, 0)
                        label = (1 if severity > 0 else 0) if self.binary else severity
                        # Extract participant prefix from filename
                        parts = vpath.stem.split("_")
                        pid = parts[0] if len(parts) >= 2 else vpath.stem
                        self.samples.append({
                            "video_path": str(vpath),
                            "label": label,
                            "severity": severity,
                            "participant_id": pid,
                        })
                        self.participant_ids.append(pid)
                        self.labels.append(label)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        if "image_path" in sample:
            from PIL import Image

            image = Image.open(sample["image_path"]).convert("RGB")
            if self.transform:
                frame = self.transform(image)
            else:
                import torchvision.transforms as T

                frame = T.ToTensor()(image)
            frames = torch.stack([frame.clone() for _ in range(self.max_frames)], dim=0)
        else:
            frames = self._extract_frames(sample["video_path"])

        if self.transform and not isinstance(frames, torch.Tensor):
            frames = torch.stack([self.transform(f) for f in frames])

        return {
            "frames": frames,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "participant_id": sample["participant_id"],
        }

    def _extract_frames(self, video_path: str) -> list:
        """Extract evenly-spaced frames from a video."""
        try:
            import cv2
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if total_frames <= 0:
                cap.release()
                return [torch.randn(3, 224, 224) for _ in range(self.max_frames)]

            indices = np.linspace(0, total_frames - 1, self.max_frames, dtype=int)
            frames = []

            for fi in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ret, frame = cap.read()
                if ret:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = cv2.resize(frame, (224, 224))
                    frame_t = torch.tensor(frame, dtype=torch.float32).permute(2, 0, 1) / 255.0
                    frames.append(frame_t)
                else:
                    frames.append(torch.randn(3, 224, 224))

            cap.release()
            while len(frames) < self.max_frames:
                frames.append(frames[-1] if frames else torch.randn(3, 224, 224))
            return frames[:self.max_frames]

        except ImportError:
            return [torch.randn(3, 224, 224) for _ in range(self.max_frames)]


class FigsharePDVoiceDataset(NeuroAidBaseDataset):
    """
    Figshare PD Voice Samples — WAV files in PD_AH/ and HC_AH/ dirs.
    Returns raw waveform ready for Wav2Vec 2.0.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Callable | None = None,
        target_sr: int = 16000,
    ):
        super().__init__(root, split, transform)
        self.target_sr = target_sr
        self._load_data()

    def _load_data(self):
        """Discover WAV files in PD and HC directories."""
        audio_exts = {".wav", ".flac", ".mp3", ".ogg"}

        # PD subjects
        for pd_dir in [self.root / "PD_AH", self.root / "PD"]:
            if pd_dir.exists():
                for af in sorted(pd_dir.rglob("*")):
                    if af.suffix.lower() in audio_exts:
                        # Group by speaker prefix: 'PD_001_task1.wav' -> 'PD_001'
                        parts = af.stem.split("_")
                        pid = f"PD_{'_'.join(parts[:2])}" if len(parts) >= 2 else f"PD_{af.stem}"
                        self.samples.append({"audio_path": str(af), "label": 1, "participant_id": pid})
                        self.participant_ids.append(pid)
                        self.labels.append(1)

        # HC subjects
        for hc_dir in [self.root / "HC_AH", self.root / "HC"]:
            if hc_dir.exists():
                for af in sorted(hc_dir.rglob("*")):
                    if af.suffix.lower() in audio_exts:
                        # Group by speaker prefix: 'HC_001_task1.wav' -> 'HC_001'
                        parts = af.stem.split("_")
                        pid = f"HC_{'_'.join(parts[:2])}" if len(parts) >= 2 else f"HC_{af.stem}"
                        self.samples.append({"audio_path": str(af), "label": 0, "participant_id": pid})
                        self.participant_ids.append(pid)
                        self.labels.append(0)

        n_unique = len(set(self.participant_ids))
        logger.info(
            f"  [FigsharePD] Loaded {len(self.samples)} files, {n_unique} unique speakers, "
            f"{sum(self.labels)} PD / {len(self.labels) - sum(self.labels)} HC"
        )

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        try:
            import torchaudio
            waveform, sr = torchaudio.load(sample["audio_path"])
            if sr != self.target_sr:
                waveform = torchaudio.transforms.Resample(sr, self.target_sr)(waveform)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
        except Exception:
            waveform = torch.randn(1, self.target_sr * 3)

        if self.transform:
            waveform = self.transform(waveform)

        return {
            "audio": waveform,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "participant_id": sample["participant_id"],
        }


class OpenNeuroEEGDataset(NeuroAidBaseDataset):
    """
    Generic BIDS-format EEG Dataset for any OpenNeuro download.
    Handles EDF, BrainVision, EEGLAB, FIF formats via MNE.

    Reads participants.tsv for group labels (PD/HC, dep/HC, AD/HC).
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Callable | None = None,
        segment_seconds: float = 10.0,
        target_sfreq: float = 256.0,
    ):
        super().__init__(root, split, transform)
        self.segment_seconds = segment_seconds
        self.target_sfreq = target_sfreq
        self._load_data()

    def _load_data(self):
        """Parse BIDS structure, index EEG files with labels from participants.tsv."""
        participants_file = self.root / "participants.tsv"
        group_map = {}

        if participants_file.exists():
            df = pd.read_csv(participants_file, sep="\t")
            group_col = next((c for c in df.columns if c.lower() in [
                "group", "diagnosis", "condition", "status", "label",
            ]), None)
            pid_col = "participant_id" if "participant_id" in df.columns else df.columns[0]

            if group_col:
                for _, row in df.iterrows():
                    pid = str(row[pid_col]).replace("sub-", "")
                    group_str = str(row[group_col]).lower().strip()
                    if any(k in group_str for k in ["pd", "parkinson", "patient", "depress", "ad", "alzheimer", "ftd", "mci"]):
                        group_map[pid] = 1
                    else:
                        group_map[pid] = 0

        # Find all EEG data files
        eeg_files = []
        for ext in [".edf", ".bdf", ".vhdr", ".set", ".fif"]:
            eeg_files.extend(self.root.rglob(f"*{ext}"))

        for eeg_path in sorted(eeg_files):
            pid = None
            for part in eeg_path.parts:
                if part.startswith("sub-"):
                    pid = part.replace("sub-", "")
                    break
            if pid is None:
                pid = eeg_path.stem

            label = group_map.get(pid, 0)

            self.samples.append({
                "eeg_path": str(eeg_path),
                "label": label,
                "participant_id": pid,
            })
            self.participant_ids.append(pid)
            self.labels.append(label)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        try:
            eeg_tensor = self._load_eeg(sample["eeg_path"])
        except Exception:
            n_channels = 64
            n_samples = int(self.segment_seconds * self.target_sfreq)
            eeg_tensor = torch.randn(n_channels, n_samples)

        if self.transform:
            eeg_tensor = self.transform(eeg_tensor)

        return {
            "eeg": eeg_tensor,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "participant_id": sample["participant_id"],
        }

    def _load_eeg(self, eeg_path: str) -> torch.Tensor:
        """Load and segment EEG data using MNE."""
        import mne
        mne.set_log_level("ERROR")

        path = Path(eeg_path)
        loaders = {
            ".edf": mne.io.read_raw_edf, ".bdf": mne.io.read_raw_edf,
            ".vhdr": mne.io.read_raw_brainvision,
            ".set": mne.io.read_raw_eeglab, ".fif": mne.io.read_raw_fif,
        }
        raw = loaders[path.suffix](str(path), preload=True)
        raw.pick_types(eeg=True)

        if raw.info["sfreq"] != self.target_sfreq:
            raw.resample(self.target_sfreq)

        data = raw.get_data()
        n_needed = int(self.segment_seconds * self.target_sfreq)

        if data.shape[1] >= n_needed:
            start = (data.shape[1] - n_needed) // 2
            segment = data[:, start:start + n_needed]
        else:
            segment = np.zeros((data.shape[0], n_needed), dtype=np.float32)
            segment[:, :data.shape[1]] = data

        # Z-score normalize per channel
        mean = segment.mean(axis=1, keepdims=True)
        std = segment.std(axis=1, keepdims=True) + 1e-8
        segment = (segment - mean) / std

        return torch.tensor(segment, dtype=torch.float32)


# ============================================================
# NEW VISION: FER-2013
# ============================================================

class FER2013Dataset(Dataset):
    """
    FER-2013: Facial Expression Recognition 2013.
    35,887 images, 48x48 pixels, 7 classes.
    Classes: 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral
    """
    def __init__(self, root: str, split: str = "train", transform=None, max_frames: int = 30):
        super().__init__()
        from torchvision.datasets import ImageFolder
        
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.max_frames = max_frames
        
        target_dir = self.root / split
        if not target_dir.exists():
            target_dir = self.root / ("train" if split == "train" else "test")
            
        self.dataset = ImageFolder(root=str(target_dir), transform=self.transform)
        
    def __len__(self):
        return len(self.dataset)
        
    def __getitem__(self, idx: int) -> dict:
        img, label = self.dataset[idx]
        
        # Expand single image across time dimension (max_frames, C, H, W)
        # to perfectly mimic the R(2+1)D or VideoMAE video input formats!
        frames = img.unsqueeze(0).repeat(self.max_frames, 1, 1, 1)
        
        return {
            "frames": frames,
            "label": torch.tensor(label, dtype=torch.long),
            "participant_id": f"fer_{self.split}_{idx:05d}"
        }
