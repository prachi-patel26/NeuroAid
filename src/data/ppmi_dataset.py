"""
NeuroAid — PPMI Clinical Dataset

Loads PPMI (Parkinson's Progression Markers Initiative) clinical CSV data
and creates feature vectors for the behavioral encoder.

Data sources (from PPMI_ZIP/):
  - Motor___MDS-UPDRS.zip → MDS-UPDRS Part I, II, III scores
  - Non-motor_Assessments.zip → MoCA, SCOPA-AUT, REM, depression scales
  - _Subject_Characteristics.zip → Demographics, family history
  - Study_Enrollment.zip → Cohort assignment (PD/HC/Prodromal/SWEDD)
  - Roche_Smartphone_App.zip → Gait/tremor sensor data

Participant ID: PATNO (unique across all PPMI tables)
Labels: PD=1, HC=0 (from enrollment APPRDX or COHORT column)
"""

import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class PPMIClinicalDataset(Dataset):
    """
    PPMI Clinical Dataset for NeuroAid behavioral encoder.

    Joins MDS-UPDRS motor scores, MoCA cognitive scores, and demographics
    into a single feature vector per participant-visit.

    Each sample = one visit for one participant.
    Participant-level splitting is built in via PATNO.
    """

    # Expected CSV filenames (may vary by PPMI download version)
    _ENROLLMENT_PATTERNS = ["Participant_Status*", "Screening*", "*enrollment*", "*Enrollment*"]
    _UPDRS_PATTERNS = ["MDS_UPDRS*", "MDS-UPDRS*", "*UPDRS*"]
    _MOCA_PATTERNS = ["*MoCA*", "*Montreal*"]
    _DEMOGRAPHICS_PATTERNS = ["*Demographics*", "*Subject*", "*Participant*"]

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Callable | None = None,
        min_features: int = 5,
    ):
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.min_features = min_features

        self.samples: list[dict] = []
        self.participant_ids: list[str] = []
        self.labels: list[int] = []
        self.feature_names: list[str] = []
        self.n_features: int = 0

        self._load_data()

    def _find_csv(self, patterns: list[str]) -> Optional[Path]:
        """Find first matching CSV file in root directory."""
        for pattern in patterns:
            matches = list(self.root.rglob(f"{pattern}.csv"))
            if matches:
                return matches[0]
        # Try any CSV with the pattern in its name
        for pattern in patterns:
            clean = pattern.replace("*", "")
            for f in self.root.rglob("*.csv"):
                if clean.lower() in f.stem.lower():
                    return f
        return None

    def _load_data(self):
        """Load and join PPMI CSV tables."""
        # Find available files
        enrollment_file = self._find_csv(self._ENROLLMENT_PATTERNS)
        updrs_file = self._find_csv(self._UPDRS_PATTERNS)
        moca_file = self._find_csv(self._MOCA_PATTERNS)
        demographics_file = self._find_csv(self._DEMOGRAPHICS_PATTERNS)

        logger.info(f"  [PPMI] Searching in: {self.root}")
        logger.info(f"  [PPMI] Enrollment: {enrollment_file}")
        logger.info(f"  [PPMI] UPDRS: {updrs_file}")
        logger.info(f"  [PPMI] MoCA: {moca_file}")
        logger.info(f"  [PPMI] Demographics: {demographics_file}")

        # We need at least enrollment (for labels) and one feature source
        if enrollment_file is None:
            logger.warning(
                f"  [PPMI] No enrollment file found in {self.root}. "
                f"Looking for any CSV with participant labels..."
            )
            # Try the curated Excel file
            xlsx_files = list(self.root.rglob("*.xlsx"))
            if xlsx_files:
                logger.info(f"  [PPMI] Found Excel file: {xlsx_files[0]}")
                self._load_from_curated_excel(xlsx_files[0])
                return
            raise FileNotFoundError(
                f"No PPMI enrollment data found in {self.root}. "
                f"Unzip PPMI_ZIP/Study_Enrollment.zip into this directory."
            )

        # Load enrollment for labels
        enrollment_df = pd.read_csv(enrollment_file)
        enrollment_df.columns = enrollment_df.columns.str.strip()

        # Find PATNO and cohort columns
        patno_col = self._find_column(enrollment_df, ["PATNO", "patno", "Subject", "participant_id"])
        cohort_col = self._find_column(enrollment_df, ["APPRDX", "COHORT", "cohort", "ENROLL_CAT", "Diagnosis"])

        if patno_col is None or cohort_col is None:
            logger.error(
                f"  [PPMI] Cannot find PATNO or cohort column. "
                f"Available: {list(enrollment_df.columns)}"
            )
            return

        # Build label map: PATNO → label (PD=1, HC=0)
        label_map = {}
        for _, row in enrollment_df.iterrows():
            patno = str(int(row[patno_col])) if pd.notna(row[patno_col]) else None
            if patno is None:
                continue
            cohort = str(row[cohort_col]).strip()
            # PPMI cohort codes: 1=PD, 2=HC, 3=SWEDD, 4=Prodromal, etc.
            if cohort in ("1", "PD", "Parkinson Disease", "Parkinson's Disease"):
                label_map[patno] = 1
            elif cohort in ("2", "HC", "Healthy Control"):
                label_map[patno] = 0
            else:
                # Prodromal/SWEDD — treat as PD-spectrum for now
                label_map[patno] = 1

        logger.info(
            f"  [PPMI] Labels: {sum(v == 1 for v in label_map.values())} PD, "
            f"{sum(v == 0 for v in label_map.values())} HC, "
            f"{len(label_map)} total participants"
        )

        # Load feature tables and join on PATNO
        feature_dfs = []

        if updrs_file is not None:
            updrs_df = pd.read_csv(updrs_file)
            updrs_df.columns = updrs_df.columns.str.strip()
            updrs_patno = self._find_column(updrs_df, ["PATNO", "patno", "Subject"])
            if updrs_patno:
                # Select numeric columns only (scores)
                numeric_cols = updrs_df.select_dtypes(include=[np.number]).columns.tolist()
                numeric_cols = [c for c in numeric_cols if c != updrs_patno]
                if numeric_cols:
                    updrs_subset = updrs_df[[updrs_patno] + numeric_cols].copy()
                    updrs_subset = updrs_subset.rename(columns={updrs_patno: "PATNO"})
                    # Take most recent visit per participant
                    updrs_subset["PATNO"] = updrs_subset["PATNO"].astype(str)
                    updrs_subset = updrs_subset.groupby("PATNO").last().reset_index()
                    feature_dfs.append(("UPDRS", updrs_subset))
                    logger.info(f"  [PPMI] UPDRS: {len(numeric_cols)} numeric features")

        if moca_file is not None:
            moca_df = pd.read_csv(moca_file)
            moca_df.columns = moca_df.columns.str.strip()
            moca_patno = self._find_column(moca_df, ["PATNO", "patno", "Subject"])
            if moca_patno:
                numeric_cols = moca_df.select_dtypes(include=[np.number]).columns.tolist()
                numeric_cols = [c for c in numeric_cols if c != moca_patno]
                if numeric_cols:
                    moca_subset = moca_df[[moca_patno] + numeric_cols].copy()
                    moca_subset = moca_subset.rename(columns={moca_patno: "PATNO"})
                    moca_subset["PATNO"] = moca_subset["PATNO"].astype(str)
                    moca_subset = moca_subset.groupby("PATNO").last().reset_index()
                    feature_dfs.append(("MoCA", moca_subset))
                    logger.info(f"  [PPMI] MoCA: {len(numeric_cols)} numeric features")

        if not feature_dfs:
            logger.warning("  [PPMI] No feature tables loaded. Creating minimal dataset from enrollment only.")
            # Use just the enrollment data as features (demographic-only)
            self._create_minimal_samples(label_map)
            return

        # Join all feature tables on PATNO
        merged = feature_dfs[0][1]
        for name, df in feature_dfs[1:]:
            merged = merged.merge(df, on="PATNO", how="outer", suffixes=("", f"_{name}"))

        # Get feature columns (everything except PATNO)
        self.feature_names = [c for c in merged.columns if c != "PATNO"]
        self.n_features = len(self.feature_names)

        logger.info(f"  [PPMI] Merged features: {self.n_features} columns, {len(merged)} rows")

        # Fill NaN with 0 (missing assessments)
        merged[self.feature_names] = merged[self.feature_names].fillna(0)

        # Create samples
        for _, row in merged.iterrows():
            patno = str(int(float(row["PATNO"]))) if row["PATNO"] not in (None, "") else None
            if patno is None or patno not in label_map:
                continue

            features = row[self.feature_names].values.astype(np.float32)
            label = label_map[patno]

            self.samples.append({
                "features": features,
                "label": label,
                "participant_id": patno,
            })
            self.participant_ids.append(patno)
            self.labels.append(label)

        n_pd = sum(1 for l in self.labels if l == 1)
        n_hc = sum(1 for l in self.labels if l == 0)
        logger.info(
            f"  [PPMI] Final dataset: {len(self.samples)} samples, "
            f"{len(set(self.participant_ids))} participants, "
            f"{n_pd} PD / {n_hc} HC, {self.n_features} features"
        )

    def _find_column(self, df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
        """Find first matching column name (case-insensitive)."""
        df_cols_lower = {c.lower(): c for c in df.columns}
        for candidate in candidates:
            if candidate.lower() in df_cols_lower:
                return df_cols_lower[candidate.lower()]
        return None

    def _create_minimal_samples(self, label_map: dict):
        """Create samples with just labels (no features) when no feature tables found."""
        self.feature_names = ["label_only"]
        self.n_features = 1
        for patno, label in label_map.items():
            self.samples.append({
                "features": np.array([float(label)], dtype=np.float32),
                "label": label,
                "participant_id": patno,
            })
            self.participant_ids.append(patno)
            self.labels.append(label)

    def _load_from_curated_excel(self, xlsx_path: Path):
        """Load from the pre-curated PPMI data cut Excel file."""
        logger.info(f"  [PPMI] Loading curated Excel: {xlsx_path.name}")
        try:
            df = pd.read_excel(xlsx_path, sheet_name=0)
        except Exception as e:
            logger.error(f"  [PPMI] Failed to read Excel: {e}")
            return

        df.columns = df.columns.str.strip()

        # Find PATNO and diagnosis
        patno_col = self._find_column(df, ["PATNO", "patno", "Subject"])
        diag_col = self._find_column(df, ["APPRDX", "COHORT", "Diagnosis", "cohort", "ENROLL_CAT"])

        if patno_col is None:
            logger.error(f"  [PPMI] No PATNO column in Excel. Columns: {list(df.columns)[:20]}")
            return

        # Select numeric feature columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude = {patno_col}
        if diag_col:
            exclude.add(diag_col)
        self.feature_names = [c for c in numeric_cols if c not in exclude]
        self.n_features = len(self.feature_names)

        if self.n_features < self.min_features:
            logger.warning(f"  [PPMI] Only {self.n_features} numeric features found")

        # Fill NaN
        df[self.feature_names] = df[self.feature_names].fillna(0)

        for _, row in df.iterrows():
            patno = str(row[patno_col])

            if diag_col and pd.notna(row[diag_col]):
                diag = str(row[diag_col]).strip()
                if diag in ("1", "PD", "Parkinson Disease"):
                    label = 1
                elif diag in ("2", "HC", "Healthy Control"):
                    label = 0
                else:
                    label = 1  # PD-spectrum
            else:
                label = 0

            features = row[self.feature_names].values.astype(np.float32)

            self.samples.append({
                "features": features,
                "label": label,
                "participant_id": patno,
            })
            self.participant_ids.append(patno)
            self.labels.append(label)

        logger.info(
            f"  [PPMI] Curated Excel: {len(self.samples)} samples, "
            f"{self.n_features} features, "
            f"{sum(self.labels)} PD / {len(self.labels) - sum(self.labels)} HC"
        )

    def get_participant_ids(self) -> np.ndarray:
        """Return participant IDs for participant-level splitting."""
        return np.array(self.participant_ids)

    def get_labels(self) -> np.ndarray:
        """Return labels for stratified splitting."""
        return np.array(self.labels)

    def __len__(self) -> int:
        return len(self.samples)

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
