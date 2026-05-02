"""
NeuroAid — Early Stopping with Plateau Detection

Implements robust early stopping for training loops:
  - Tracks validation loss/monitoring metric
  - Detects plateaus (no improvement for N epochs)
  - Supports multiple monitoring modes (min, max, auto)
  - Optional patience warmup (skip early stopping in first K epochs)
  - Delta threshold for minimum improvement required

Usage:
    early_stop = EarlyStopping(
        patience=10,
        min_delta=0.001,
        mode="min",
        warmup_epochs=5,
    )

    for epoch in range(epochs):
        val_loss = validate(...)

        if early_stop(val_loss, epoch):
            logger.info("Early stopping triggered")
            break
"""

import time
from typing import Optional, Callable
from dataclasses import dataclass, field


@dataclass
class EarlyStoppingState:
    """Tracks early stopping metrics and state."""
    best_score: float = float("inf")
    best_epoch: int = 0
    epochs_without_improvement: int = 0
    stopped: bool = False
    stop_epoch: Optional[int] = None
    improvement_history: list = field(default_factory=list)


class EarlyStopping:
    """
    Early stopping with plateau detection.

    Monitors a metric (loss, accuracy, etc.) and stops training
    when no improvement is observed for a specified patience period.

    Features:
    - Configurable patience (epochs to wait)
    - Minimum delta threshold (ignore tiny improvements)
    - Mode selection (min for loss, max for accuracy)
    - Warmup period (skip early stopping for first K epochs)
    - Detailed tracking of improvement history
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.001,
        mode: str = "min",
        warmup_epochs: int = 5,
        verbose: bool = True,
        state_dict_callback: Optional[Callable] = None,
    ):
        """
        Args:
            patience: Number of epochs to wait after last improvement.
            min_delta: Minimum improvement required to count as improvement.
            mode: "min" (loss) or "max" (accuracy/metric).
            warmup_epochs: Skip early stopping for first N epochs.
            verbose: Print early stopping status.
            state_dict_callback: Called when new best model is found (save checkpoint).
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.warmup_epochs = warmup_epochs
        self.verbose = verbose
        self.state_dict_callback = state_dict_callback

        # Validate mode
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got '{mode}'")

        # Initialize state
        self.state = EarlyStoppingState()

        # Set comparison operator based on mode
        self._is_better = (
            lambda new, best: new < best - min_delta
            if mode == "min"
            else new > best + min_delta
        )

        self._init_best_score()

    def _init_best_score(self):
        """Initialize best score based on mode."""
        self.state.best_score = float("inf") if self.mode == "min" else float("-inf")

    def __call__(self, metric: float, epoch: int) -> bool:
        """
        Check if training should stop.

        Args:
            metric: Current validation metric (loss or accuracy).
            epoch: Current epoch number.

        Returns:
            True if training should stop, False otherwise.
        """
        # Skip early stopping during warmup period
        if epoch < self.warmup_epochs:
            if self.verbose:
                print(f"  Early stopping: warmup epoch {epoch}/{self.warmup_epochs}")
            self._record(metric, epoch, improved=False)
            return False

        # Check if improvement
        if self._is_better(metric, self.state.best_score):
            self.state.best_score = metric
            self.state.best_epoch = epoch
            self.state.epochs_without_improvement = 0
            self.state.improvement_history.append((epoch, metric, True))

            if self.verbose:
                print(f"  Early stopping: NEW BEST @ epoch {epoch} | "
                      f"{self.mode}={metric:.6f} (improved by {abs(metric - self.state.best_score):.6f})")

            # Trigger checkpoint save
            if self.state_dict_callback:
                self.state_dict_callback(epoch, metric)

            return False
        else:
            self.state.epochs_without_improvement += 1
            self.state.improvement_history.append((epoch, metric, False))

            if self.verbose:
                print(f"  Early stopping: no improvement ({self.state.epochs_without_improvement}/{self.patience})")

            # Check patience exceeded
            if self.state.epochs_without_improvement >= self.patience:
                self.state.stopped = True
                self.state.stop_epoch = epoch

                if self.verbose:
                    print(f"  EARLY STOPPING TRIGGERED @ epoch {epoch} | "
                          f"no improvement for {self.patience} epochs")
                    print(f"  Best: {self.state.best_score:.6f} @ epoch {self.state.best_epoch}")

                return True

            return False

    def _record(self, metric: float, epoch: int, improved: bool):
        """Record metric without early stopping check (warmup)."""
        self.state.improvement_history.append((epoch, metric, improved))

        # Track best even during warmup
        if self._is_better(metric, self.state.best_score):
            self.state.best_score = metric
            self.state.best_epoch = epoch

    def get_best_score(self) -> float:
        """Return best metric observed."""
        return self.state.best_score

    def get_best_epoch(self) -> int:
        """Return epoch with best metric."""
        return self.state.best_epoch

    def get_summary(self) -> dict:
        """Return early stopping summary."""
        return {
            "best_score": self.state.best_score,
            "best_epoch": self.state.best_epoch,
            "total_epochs": len(self.state.improvement_history),
            "improvements": sum(1 for h in self.state.improvement_history if h[2]),
            "stopped": self.state.stopped,
            "stop_epoch": self.state.stop_epoch,
        }


class MultiMetricEarlyStopping:
    """
    Early stopping based on multiple metrics.

    Useful when you want to monitor both loss AND a metric (e.g., accuracy).
    Stops only if ALL monitored metrics show no improvement.

    Usage:
        early_stop = MultiMetricEarlyStopping([
            ("val_loss", "min", 10),
            ("val_accuracy", "max", 10),
        ])

        for epoch in range(epochs):
            val_loss, val_acc = validate(...)

            if early_stop({"val_loss": val_loss, "val_accuracy": val_acc}, epoch):
                break
    """

    def __init__(
        self,
        metrics: list[tuple[str, str, int]],
        min_delta: float = 0.001,
        warmup_epochs: int = 5,
        verbose: bool = True,
    ):
        """
        Args:
            metrics: List of (metric_name, mode, patience) tuples.
            min_delta: Minimum improvement threshold for all metrics.
            warmup_epochs: Skip early stopping for first N epochs.
            verbose: Print status.
        """
        self.metrics = metrics
        self.min_delta = min_delta
        self.warmup_epochs = warmup_epochs
        self.verbose = verbose

        # Create per-metric early stopping trackers
        self._stoppers = {}
        for name, mode, patience in metrics:
            self._stoppers[name] = EarlyStopping(
                patience=patience,
                min_delta=min_delta,
                mode=mode,
                warmup_epochs=warmup_epochs,
                verbose=False,
            )

    def __call__(self, metrics_dict: dict, epoch: int) -> bool:
        """
        Check if ALL metrics show no improvement.

        Args:
            metrics_dict: Dictionary of metric_name -> metric_value.
            epoch: Current epoch.

        Returns:
            True if ALL metrics have exceeded patience.
        """
        if epoch < self.warmup_epochs:
            return False

        all_stopped = True

        for name, _, _ in self.metrics:
            if name not in metrics_dict:
                if self.verbose:
                    print(f"  Warning: metric '{name}' not provided")
                continue

            metric_value = metrics_dict[name]
            stopped = self._stoppers[name](metric_value, epoch)

            if not stopped:
                all_stopped = False

        if all_stopped and self.verbose:
            print(f"  Multi-metric early stopping: ALL metrics exhausted patience")

        return all_stopped

    def get_summary(self) -> dict:
        """Return per-metric summaries."""
        return {name: stopper.get_summary() for name, stopper in self._stoppers.items()}
