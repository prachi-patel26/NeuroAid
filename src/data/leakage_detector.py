"""
NeuroAid — Data Leakage Detector

Comprehensive leakage detection for clinical multimodal datasets:
  - Participant leakage (same subject in train and test)
  - Feature leakage (future information in training features)
  - Temporal leakage (test samples temporally before train samples)
  - Label leakage (test labels used in train preprocessing)
  - Modality leakage (cross-contamination between modalities)

Usage:
    detector = DataLeakageDetector()
    detector.check_participant_leakage(participant_ids, splits)
    detector.check_temporal_leakage(timestamps, splits)
    detector.check_feature_leakage(train_features, test_features)

    report = detector.generate_report()
"""

import numpy as np
from collections import defaultdict
from typing import Optional, Dict, List, Tuple, Any
from dataclasses import dataclass, field
import warnings


@dataclass
class LeakageFinding:
    """Represents a single leakage finding."""
    leakage_type: str
    severity: str  # "critical", "warning", "info"
    description: str
    affected_samples: int
    recommendation: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LeakageReport:
    """Complete leakage detection report."""
    findings: List[LeakageFinding] = field(default_factory=list)
    is_safe: bool = True
    critical_count: int = 0
    warning_count: int = 0

    def add_finding(self, finding: LeakageFinding):
        """Add a finding and update safety status."""
        self.findings.append(finding)
        if finding.severity == "critical":
            self.critical_count += 1
            self.is_safe = False
        elif finding.severity == "warning":
            self.warning_count += 1

    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = []
        lines.append("=" * 60)
        lines.append("DATA LEAKAGE DETECTION REPORT")
        lines.append("=" * 60)

        if self.is_safe:
            lines.append("STATUS: SAFE - No critical leakage detected")
        else:
            lines.append("STATUS: CRITICAL - Data leakage detected!")

        lines.append(f"Critical findings: {self.critical_count}")
        lines.append(f"Warnings: {self.warning_count}")
        lines.append("")

        for i, finding in enumerate(self.findings, 1):
            lines.append(f"[{i}] {finding.leakage_type} ({finding.severity})")
            lines.append(f"    {finding.description}")
            lines.append(f"    Affected: {finding.affected_samples} samples")
            lines.append(f"    Fix: {finding.recommendation}")
            lines.append("")

        lines.append("=" * 60)
        return "\n".join(lines)


class DataLeakageDetector:
    """
    Comprehensive data leakage detector for clinical ML datasets.

    Detects:
    1. Participant leakage - same subject appears in train and test
    2. Temporal leakage - test data collected before train data
    3. Feature leakage - test statistics used in train preprocessing
    4. Label leakage - test labels influence train preprocessing
    5. Modality leakage - cross-contamination between modalities
    """

    def __init__(self, verbose: bool = True):
        """
        Args:
            verbose: Print detailed findings.
        """
        self.verbose = verbose
        self.findings: List[LeakageFinding] = []
        self.report: Optional[LeakageReport] = None

    def check_participant_leakage(
        self,
        participant_ids: np.ndarray,
        splits: Dict[str, np.ndarray],
        tolerance: float = 0.0,
    ) -> LeakageFinding:
        """
        Check for participant-level data leakage.

        This is the MOST COMMON and MOST DANGEROUS leakage in clinical ML.
        Even 1% participant leakage can inflate metrics by 10-30%.

        Args:
            participant_ids: Array of participant IDs (one per sample).
            splits: Dictionary with 'train', 'val', 'test' keys containing indices.
            tolerance: Acceptable leakage fraction (default: 0 - zero tolerance).

        Returns:
            LeakageFinding with severity based on leakage fraction.
        """
        train_idx = set(splits.get("train", []))
        val_idx = set(splits.get("val", []))
        test_idx = set(splits.get("test", []))

        # Get participant IDs in each split
        train_pids = set(participant_ids[list(train_idx)])
        val_pids = set(participant_ids[list(val_idx)])
        test_pids = set(participant_ids[list(test_idx)])

        # Check overlaps
        train_val_overlap = train_pids & val_pids
        train_test_overlap = train_pids & test_pids
        val_test_overlap = val_pids & test_pids

        overlapping_participants = train_val_overlap | train_test_overlap | val_test_overlap
        total_overlap = len(overlapping_participants)
        total_participants = len(train_pids | val_pids | test_pids)
        leakage_fraction = total_overlap / total_participants if total_participants > 0 else 0

        if leakage_fraction > tolerance:
            severity = "critical" if leakage_fraction > 0.01 else "warning"

            finding = LeakageFinding(
                leakage_type="Participant Leakage",
                severity=severity,
                description=f"{total_overlap} participants appear in multiple splits "
                           f"({leakage_fraction:.2%} leakage)",
                affected_samples=len(train_val_overlap) + len(train_test_overlap) + len(val_test_overlap),
                recommendation="Use participant-level splitting (GroupKFold) to ensure "
                              "all samples from each participant are in the same split.",
                details={
                    "train_val_overlap": len(train_val_overlap),
                    "train_test_overlap": len(train_test_overlap),
                    "val_test_overlap": len(val_test_overlap),
                    "leakage_fraction": leakage_fraction,
                    "overlapping_pids": list(overlapping_participants)[:10],
                }
            )
        else:
            finding = LeakageFinding(
                leakage_type="Participant Leakage",
                severity="info",
                description="No participant leakage detected",
                affected_samples=0,
                recommendation="Continue using participant-level splitting",
                details={"leakage_fraction": leakage_fraction}
            )

        if self.verbose:
            print(f"Participant Leakage: {finding.severity} - {finding.description}")

        return finding

    def check_temporal_leakage(
        self,
        timestamps: np.ndarray,
        splits: Dict[str, np.ndarray],
        allow_backward_leakage: bool = False,
    ) -> LeakageFinding:
        """
        Check for temporal data leakage.

        In longitudinal studies, test data should be temporally AFTER train data.
        If test samples are from earlier timepoints, the model is learning from future data.

        Args:
            timestamps: Array of timestamps (datetime or numeric) per sample.
            splits: Dictionary with train/val/test indices.
            allow_backward_leakage: If True, only warn (don't fail) on backward leakage.

        Returns:
            LeakageFinding with temporal analysis.
        """
        train_idx = splits.get("train", [])
        val_idx = splits.get("val", [])
        test_idx = splits.get("test", [])

        if len(train_idx) == 0 or len(test_idx) == 0:
            return LeakageFinding(
                leakage_type="Temporal Leakage",
                severity="info",
                description="Cannot check - train or test split is empty",
                affected_samples=0,
                recommendation="Provide non-empty splits for temporal analysis"
            )

        train_times = timestamps[train_idx]
        test_times = timestamps[test_idx]

        train_median = np.median(train_times)
        test_median = np.median(test_times)
        train_max = np.max(train_times)
        test_min = np.min(test_times)

        # Check if test data is temporally before train data
        backward_leakage = test_min < train_median
        leakage_fraction = np.sum(test_times < train_median) / len(test_times) if len(test_times) > 0 else 0

        if backward_leakage or leakage_fraction > 0.1:
            severity = "critical" if leakage_fraction > 0.3 else "warning"

            finding = LeakageFinding(
                leakage_type="Temporal Leakage",
                severity=severity,
                description=f"Test data contains samples from before training period "
                           f"(median: test={test_median:.2f} vs train={train_median:.2f}). "
                           f"{leakage_fraction:.2%} of test samples are temporally before train median.",
                affected_samples=int(leakage_fraction * len(test_times)),
                recommendation="Use time-based splitting: ensure all test samples are collected "
                              "after the latest training sample. For longitudinal studies, use "
                              "forward-chaining validation (expand training window over time).",
                details={
                    "train_median_time": float(train_median),
                    "test_median_time": float(test_median),
                    "train_max_time": float(train_max),
                    "test_min_time": float(test_min),
                    "backward_leakage_fraction": leakage_fraction,
                }
            )
        else:
            finding = LeakageFinding(
                leakage_type="Temporal Leakage",
                severity="info",
                description="Temporal ordering is correct (test after train)",
                affected_samples=0,
                recommendation="Maintain temporal splitting for time-series data",
                details={
                    "train_median_time": float(train_median),
                    "test_median_time": float(test_median),
                }
            )

        if self.verbose:
            print(f"Temporal Leakage: {finding.severity} - {finding.description}")

        return finding

    def check_feature_leakage(
        self,
        train_features: np.ndarray,
        test_features: np.ndarray,
        train_stats: Optional[Dict[str, np.ndarray]] = None,
        test_stats: Optional[Dict[str, np.ndarray]] = None,
        similarity_threshold: float = 0.95,
    ) -> LeakageFinding:
        """
        Check for feature-level data leakage.

        Detects if test statistics (mean, std, etc.) were used in train preprocessing,
        or if train and test feature distributions are suspiciously similar.

        Args:
            train_features: Training feature matrix (N_train, D).
            test_features: Test feature matrix (N_test, D).
            train_stats: Pre-computed training statistics (mean, std per feature).
            test_stats: Pre-computed test statistics.
            similarity_threshold: Distribution similarity threshold for warning.

        Returns:
            LeakageFinding with feature analysis.
        """
        findings = []

        # Check distribution similarity
        train_mean = np.mean(train_features, axis=0)
        test_mean = np.mean(test_features, axis=0)
        train_std = np.std(train_features, axis=0)
        test_std = np.std(test_features, axis=0)

        # Correlation between train and test distributions
        mean_corr = np.corrcoef(train_mean, test_mean)[0, 1] if len(train_mean) > 1 else 1.0

        if np.abs(mean_corr) > similarity_threshold:
            severity = "warning"
            finding = LeakageFinding(
                leakage_type="Feature Distribution Leakage",
                severity=severity,
                description=f"Train and test feature distributions are highly correlated "
                           f"(r={mean_corr:.3f}). This may indicate test data influenced "
                           "train preprocessing (e.g., normalization using global statistics).",
                affected_samples=train_features.shape[0] + test_features.shape[0],
                recommendation="Compute normalization statistics ONLY from training data. "
                              "Apply these statistics to test data without recomputing.",
                details={
                    "mean_correlation": float(mean_corr),
                    "mean_diff": float(np.mean(np.abs(train_mean - test_mean))),
                    "std_diff": float(np.mean(np.abs(train_std - test_std))),
                }
            )
        else:
            finding = LeakageFinding(
                leakage_type="Feature Distribution Leakage",
                severity="info",
                description="Train and test feature distributions are appropriately distinct",
                affected_samples=0,
                recommendation="Continue computing normalization statistics from train only",
                details={"mean_correlation": float(mean_corr)}
            )

        if self.verbose:
            print(f"Feature Leakage: {finding.severity} - r={mean_corr:.3f}")

        return finding

    def check_label_leakage(
        self,
        train_labels: np.ndarray,
        test_labels: np.ndarray,
        preprocessing_stats: Optional[Dict] = None,
    ) -> LeakageFinding:
        """
        Check for label leakage - test labels influencing train preprocessing.

        This occurs when:
        - Class weights computed from full dataset (train + test)
        - Threshold selection using test performance
        - Feature selection using test labels

        Args:
            train_labels: Training labels.
            test_labels: Test labels.
            preprocessing_stats: Optional stats that may reveal leakage.

        Returns:
            LeakageFinding with label leakage analysis.
        """
        train_pos_ratio = np.mean(train_labels) if len(train_labels) > 0 else 0
        test_pos_ratio = np.mean(test_labels) if len(test_labels) > 0 else 0
        global_pos_ratio = np.mean(np.concatenate([train_labels, test_labels])) if (len(train_labels) + len(test_labels)) > 0 else 0

        # Check if train ratio is suspiciously close to global ratio
        # (may indicate train was selected/weighted using global info)
        if len(train_labels) > 0 and len(test_labels) > 0:
            train_global_diff = np.abs(train_pos_ratio - global_pos_ratio)

            if train_global_diff < 0.01 and len(train_labels) < len(test_labels):
                severity = "warning"
                finding = LeakageFinding(
                    leakage_type="Label Leakage",
                    severity=severity,
                    description="Training label distribution is suspiciously close to global "
                               "distribution, suggesting train may have been selected/weighted "
                               "using full dataset information.",
                    affected_samples=len(train_labels),
                    recommendation="Compute class weights, thresholds, and feature selection "
                                  "criteria using ONLY training labels.",
                    details={
                        "train_pos_ratio": float(train_pos_ratio),
                        "test_pos_ratio": float(test_pos_ratio),
                        "global_pos_ratio": float(global_pos_ratio),
                    }
                )
            else:
                finding = LeakageFinding(
                    leakage_type="Label Leakage",
                    severity="info",
                    description="No obvious label leakage detected",
                    affected_samples=0,
                    recommendation="Ensure all preprocessing uses only training labels",
                    details={
                        "train_pos_ratio": float(train_pos_ratio),
                        "test_pos_ratio": float(test_pos_ratio),
                    }
                )
        else:
            finding = LeakageFinding(
                leakage_type="Label Leakage",
                severity="info",
                description="Insufficient data for label leakage check",
                affected_samples=0,
                recommendation="Provide non-empty train and test labels"
            )

        if self.verbose:
            print(f"Label Leakage: {finding.severity}")

        return finding

    def check_modality_leakage(
        self,
        modality_a_features: np.ndarray,
        modality_b_features: np.ndarray,
        splits: Dict[str, np.ndarray],
    ) -> LeakageFinding:
        """
        Check for cross-modality leakage in multimodal datasets.

        Detects if features from one modality (e.g., audio) have been
        contaminated with information from another modality (e.g., vision).

        Args:
            modality_a_features: Features from modality A (N, D_a).
            modality_b_features: Features from modality B (N, D_b).
            splits: Train/test split indices.

        Returns:
            LeakageFinding with modality leakage analysis.
        """
        train_idx = splits.get("train", [])
        test_idx = splits.get("test", [])

        if len(train_idx) == 0 or len(test_idx) == 0:
            return LeakageFinding(
                leakage_type="Modality Leakage",
                severity="info",
                description="Cannot check - splits are empty",
                affected_samples=0,
                recommendation="Provide non-empty splits"
            )

        # Check if modalities have suspiciously high correlation
        # (may indicate shared preprocessing or feature engineering)
        train_a = modality_a_features[train_idx]
        train_b = modality_b_features[train_idx]

        # Flatten for correlation check
        train_a_flat = train_a.reshape(train_a.shape[0], -1)
        train_b_flat = train_b.reshape(train_b.shape[0], -1)

        # Compute cross-modality correlation
        if train_a_flat.shape[1] > 1 and train_b_flat.shape[1] > 1:
            # Sample-wise correlation (check if same samples have similar patterns)
            mean_a = np.mean(train_a_flat, axis=1)
            mean_b = np.mean(train_b_flat, axis=1)

            cross_corr = np.corrcoef(mean_a, mean_b)[0, 1]

            if np.abs(cross_corr) > 0.9:
                severity = "warning"
                finding = LeakageFinding(
                    leakage_type="Modality Leakage",
                    severity=severity,
                    description=f"Modalities A and B have high cross-correlation (r={cross_corr:.3f}). "
                               "This may indicate improper feature fusion or shared preprocessing.",
                    affected_samples=len(train_idx),
                    recommendation="Ensure modalities are processed independently until fusion layer. "
                                  "Check for shared normalization or feature selection.",
                    details={"cross_modality_correlation": float(cross_corr)}
                )
            else:
                finding = LeakageFinding(
                    leakage_type="Modality Leakage",
                    severity="info",
                    description="Modalities are appropriately independent",
                    affected_samples=0,
                    recommendation="Maintain separate preprocessing pipelines per modality",
                    details={"cross_modality_correlation": float(cross_corr)}
                )
        else:
            finding = LeakageFinding(
                leakage_type="Modality Leakage",
                severity="info",
                description="Cannot compute - feature dimensions too small",
                affected_samples=0,
                recommendation="Ensure sufficient feature dimensions for analysis"
            )

        if self.verbose:
            print(f"Modality Leakage: {finding.severity}")

        return finding

    def run_full_check(
        self,
        participant_ids: np.ndarray,
        labels: np.ndarray,
        splits: Dict[str, np.ndarray],
        timestamps: Optional[np.ndarray] = None,
        train_features: Optional[np.ndarray] = None,
        test_features: Optional[np.ndarray] = None,
    ) -> LeakageReport:
        """
        Run comprehensive leakage detection suite.

        Args:
            participant_ids: Participant IDs per sample.
            labels: Binary labels per sample.
            splits: Train/val/test split indices.
            timestamps: Optional timestamps for temporal check.
            train_features: Optional training features.
            test_features: Optional test features.

        Returns:
            Complete LeakageReport with all findings.
        """
        report = LeakageReport()

        # 1. Participant leakage (CRITICAL - always check)
        finding = self.check_participant_leakage(participant_ids, splits)
        report.add_finding(finding)

        # 2. Temporal leakage (if timestamps available)
        if timestamps is not None:
            finding = self.check_temporal_leakage(timestamps, splits)
            report.add_finding(finding)

        # 3. Feature leakage (if features available)
        if train_features is not None and test_features is not None:
            finding = self.check_feature_leakage(train_features, test_features)
            report.add_finding(finding)

        # 4. Label leakage
        train_labels = labels[splits.get("train", [])]
        test_labels = labels[splits.get("test", [])]
        finding = self.check_label_leakage(train_labels, test_labels)
        report.add_finding(finding)

        self.report = report
        return report

    def generate_report(self) -> str:
        """Generate human-readable leakage report."""
        if self.report is None:
            return "No leakage check has been run yet."
        return self.report.summary()


def validate_no_leakage(
    participant_ids: np.ndarray,
    labels: np.ndarray,
    splits: Dict[str, np.ndarray],
    raise_on_leakage: bool = True,
) -> bool:
    """
    Quick validation check - asserts no critical leakage.

    Usage:
        assert validate_no_leakage(pids, labels, splits)

    Args:
        participant_ids: Participant IDs per sample.
        labels: Labels per sample.
        splits: Train/val/test split indices.
        raise_on_leakage: If True, raise exception on leakage.

    Returns:
        True if no critical leakage detected.

    Raises:
        ValueError if leakage detected and raise_on_leakage=True.
    """
    detector = DataLeakageDetector(verbose=False)
    finding = detector.check_participant_leakage(participant_ids, splits)

    if finding.severity == "critical":
        if raise_on_leakage:
            raise ValueError(f"Critical data leakage detected: {finding.description}")
        return False

    return True
