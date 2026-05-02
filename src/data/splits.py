"""
NeuroAid — Participant-Level Data Splitting

This module implements strict participant-level splits to prevent
subject leakage — the most common catastrophic methodological flaw
in multimodal depression/PD detection papers.

Key guarantee: If participant 007 has 5 video clips, all 5 go to
the same fold — either all train or all validation, never both.
"""

import numpy as np
from collections import defaultdict
from typing import Optional

from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


def participant_split(
    participant_ids: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
    stratify: bool = True,
) -> dict[str, np.ndarray]:
    """
    Split data by participant ID, ensuring no participant appears in
    more than one of train/val/test.

    Args:
        participant_ids: Array of participant IDs (one per sample).
        labels: Array of labels (for stratification).
        test_size: Fraction of participants for test set.
        val_size: Fraction of participants for validation set.
        seed: Random seed.
        stratify: If True, stratify by label (majority label per participant).

    Returns:
        Dictionary with keys 'train', 'val', 'test', each containing
        an array of sample indices.
    """
    rng = np.random.RandomState(seed)

    # Get unique participants and their majority label (for stratification)
    unique_participants = np.unique(participant_ids)
    n_participants = len(unique_participants)

    if stratify:
        # Assign each participant their majority label
        participant_labels = {}
        for pid in unique_participants:
            mask = participant_ids == pid
            pid_labels = labels[mask]
            # Majority vote
            participant_labels[pid] = int(np.round(np.mean(pid_labels)))

        participant_label_array = np.array([participant_labels[pid] for pid in unique_participants])
    else:
        participant_label_array = np.zeros(n_participants)

    # Shuffle participants
    shuffled_idx = rng.permutation(n_participants)
    unique_participants = unique_participants[shuffled_idx]
    participant_label_array = participant_label_array[shuffled_idx]

    # Calculate split sizes
    n_test = max(1, int(n_participants * test_size))
    n_val = max(1, int(n_participants * val_size))
    n_train = n_participants - n_test - n_val

    if n_train < 1:
        raise ValueError(
            f"Not enough participants ({n_participants}) for the requested "
            f"split ({test_size=}, {val_size=}). Need at least 3."
        )

    if stratify:
        # Stratified split: balance labels across splits
        from sklearn.model_selection import train_test_split

        # First split: train+val vs test
        train_val_pids, test_pids = train_test_split(
            unique_participants,
            test_size=n_test,
            random_state=seed,
            stratify=participant_label_array,
        )

        # Get labels for train_val participants
        tv_labels = np.array([participant_labels[pid] for pid in train_val_pids])

        # Second split: train vs val
        adjusted_val_size = n_val / len(train_val_pids)
        train_pids, val_pids = train_test_split(
            train_val_pids,
            test_size=adjusted_val_size,
            random_state=seed,
            stratify=tv_labels,
        )
    else:
        test_pids = unique_participants[:n_test]
        val_pids = unique_participants[n_test : n_test + n_val]
        train_pids = unique_participants[n_test + n_val :]

    # Convert participant IDs back to sample indices
    train_pids_set = set(train_pids)
    val_pids_set = set(val_pids)
    test_pids_set = set(test_pids)

    train_indices = np.where(np.isin(participant_ids, list(train_pids_set)))[0]
    val_indices = np.where(np.isin(participant_ids, list(val_pids_set)))[0]
    test_indices = np.where(np.isin(participant_ids, list(test_pids_set)))[0]

    # Verify no leakage
    assert len(set(train_indices) & set(val_indices)) == 0, "Leakage: train ∩ val"
    assert len(set(train_indices) & set(test_indices)) == 0, "Leakage: train ∩ test"
    assert len(set(val_indices) & set(test_indices)) == 0, "Leakage: val ∩ test"
    assert len(train_indices) + len(val_indices) + len(test_indices) == len(participant_ids)

    return {
        "train": train_indices,
        "val": val_indices,
        "test": test_indices,
        "train_participants": np.array(list(train_pids_set)),
        "val_participants": np.array(list(val_pids_set)),
        "test_participants": np.array(list(test_pids_set)),
    }


def leave_one_speaker_out_cv(
    participant_ids: np.ndarray,
    labels: np.ndarray,
):
    """
    Generate leave-one-speaker-out cross-validation folds.
    Used for audio models (SALR training) to ensure the model
    generalizes to speakers it has never heard.

    Args:
        participant_ids: Array of participant/speaker IDs.
        labels: Array of labels.

    Yields:
        Tuples of (train_indices, val_indices, speaker_id).
    """
    unique_speakers = np.unique(participant_ids)

    for speaker_id in unique_speakers:
        val_mask = participant_ids == speaker_id
        train_mask = ~val_mask

        train_indices = np.where(train_mask)[0]
        val_indices = np.where(val_mask)[0]

        yield train_indices, val_indices, speaker_id


def grouped_kfold(
    participant_ids: np.ndarray,
    labels: np.ndarray,
    n_folds: int = 5,
    stratify: bool = True,
):
    """
    K-fold cross-validation with participant-level grouping.
    No participant appears in more than one fold.

    Args:
        participant_ids: Array of participant IDs.
        labels: Array of labels.
        n_folds: Number of folds.
        stratify: If True, use StratifiedGroupKFold.

    Yields:
        Tuples of (train_indices, val_indices, fold_number).
    """
    if stratify:
        kfold = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=42)
        for fold, (train_idx, val_idx) in enumerate(kfold.split(participant_ids, labels, groups=participant_ids)):
            yield train_idx, val_idx, fold
    else:
        kfold = GroupKFold(n_splits=n_folds)
        for fold, (train_idx, val_idx) in enumerate(kfold.split(participant_ids, labels, groups=participant_ids)):
            yield train_idx, val_idx, fold


def validate_participant_split(
    participant_ids: np.ndarray,
    labels: np.ndarray,
    splits: dict[str, np.ndarray],
    verbose: bool = True,
) -> tuple[bool, str]:
    """
    Validate that a participant-level split has no data leakage.

    This function performs thorough checks to ensure:
    1. No participant appears in multiple splits
    2. All samples from each participant are in the same split
    3. Splits are non-empty
    4. Label distribution is reasonable (no extreme imbalance)

    Args:
        participant_ids: Array of participant IDs (one per sample).
        labels: Array of labels (for checking label distribution).
        splits: Dictionary with 'train', 'val', 'test' keys containing indices.
        verbose: If True, print detailed validation report.

    Returns:
        Tuple of (is_valid, message).
    """
    errors = []
    warnings = []

    # Check 1: No index overlap between splits
    train_idx = set(splits["train"])
    val_idx = set(splits["val"])
    test_idx = set(splits["test"])

    if train_idx & val_idx:
        errors.append(f"DATA LEAKAGE: {len(train_idx & val_idx)} samples in both train and val")
    if train_idx & test_idx:
        errors.append(f"DATA LEAKAGE: {len(train_idx & test_idx)} samples in both train and test")
    if val_idx & test_idx:
        errors.append(f"DATA LEAKAGE: {len(val_idx & test_idx)} samples in both val and test")

    # Check 2: All samples from each participant are in the same split
    participant_to_splits = defaultdict(set)
    for split_name, indices in splits.items():
        for idx in indices:
            pid = participant_ids[idx]
            participant_to_splits[pid].add(split_name)

    leaking_participants = [
        pid for pid, split_set in participant_to_splits.items()
        if len(split_set) > 1
    ]
    if leaking_participants:
        errors.append(
            f"PARTICIPANT LEAKAGE: {len(leaking_participants)} participants "
            f"split across multiple sets: {leaking_participants[:5]}..."
        )

    # Check 3: Splits are non-empty
    if len(train_idx) == 0:
        errors.append("Train split is empty")
    if len(val_idx) == 0:
        warnings.append("Validation split is empty")
    if len(test_idx) == 0:
        warnings.append("Test split is empty")

    # Check 4: Label distribution
    for split_name, indices in splits.items():
        if len(indices) == 0:
            continue
        split_labels = labels[indices]
        pos_ratio = np.mean(split_labels)
        if pos_ratio < 0.05 or pos_ratio > 0.95:
            warnings.append(
                f"{split_name} split has extreme label imbalance: "
                f"{pos_ratio:.2%} positive"
            )

    # Check 5: Total coverage
    total = len(train_idx) + len(val_idx) + len(test_idx)
    if total != len(participant_ids):
        errors.append(f"Sample count mismatch: {total} vs {len(participant_ids)}")

    # Report
    if verbose:
        print("=" * 60)
        print("Participant Split Validation Report")
        print("=" * 60)
        print(f"  Total samples: {len(participant_ids)}")
        print(f"  Unique participants: {len(np.unique(participant_ids))}")
        print(f"  Train: {len(train_idx)} samples")
        print(f"  Val: {len(val_idx)} samples")
        print(f"  Test: {len(test_idx)} samples")
        print()
        if errors:
            print("ERRORS:")
            for err in errors:
                print(f"  ❌ {err}")
        if warnings:
            print("WARNINGS:")
            for warn in warnings:
                print(f"  ⚠️ {warn}")
        if not errors and not warnings:
            print("✅ All validation checks passed")
        print("=" * 60)

    is_valid = len(errors) == 0
    message = "Validation passed" if is_valid else "; ".join(errors)
    return is_valid, message
