
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.optim import Optimizer


class CheckpointManager:
    """
    Manages model training checkpoints.

    Supports:
    - Model state saving/loading
    - Optimizer state saving/loading
    - Scheduler state saving/loading
    - Epoch and global step tracking
    - Best checkpoint management
    - Atomic checkpoint saving
    - Device-aware checkpoint loading
    """

    CHECKPOINT_VERSION = 1

    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
    ) -> None:

        if not isinstance(checkpoint_dir, str) or not checkpoint_dir.strip():
            raise ValueError(
                "Checkpoint directory must be a non-empty string."
            )

        self.checkpoint_dir = Path(checkpoint_dir)

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.best_metric: Optional[float] = None

    @staticmethod
    def _validate_model(model: nn.Module) -> None:

        if not isinstance(model, nn.Module):
            raise TypeError("Model must be a PyTorch nn.Module.")

    @staticmethod
    def _validate_optimizer(
        optimizer: Optional[Optimizer],
    ) -> None:

        if optimizer is not None and not isinstance(
            optimizer, Optimizer
        ):
            raise TypeError(
                "Optimizer must be a PyTorch optimizer or None."
            )

    @staticmethod
    def _validate_epoch(epoch: int) -> None:

        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise TypeError("Epoch must be an integer.")

        if epoch < 0:
            raise ValueError("Epoch cannot be negative.")

    @staticmethod
    def _validate_global_step(global_step: int) -> None:

        if (
            isinstance(global_step, bool)
            or not isinstance(global_step, int)
        ):
            raise TypeError("Global step must be an integer.")

        if global_step < 0:
            raise ValueError("Global step cannot be negative.")

    def _get_checkpoint_path(
        self,
        filename: str,
    ) -> Path:

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("Checkpoint filename cannot be empty.")

        path = Path(filename)

        if path.is_absolute() or len(path.parts) != 1:
            raise ValueError(
                "Checkpoint filename must be a simple filename."
            )

        if path.name in {".", ".."}:
            raise ValueError("Invalid checkpoint filename.")

        if path.suffix != ".pt":
            raise ValueError(
                "Checkpoint filename must use the .pt extension."
            )

        return self.checkpoint_dir / path

    def save_checkpoint(
        self,
        model: nn.Module,
        filename: str = "latest.pt",
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[Any] = None,
        epoch: int = 0,
        global_step: int = 0,
        metrics: Optional[Dict[str, Any]] = None,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> Path:

        self._validate_model(model)
        self._validate_optimizer(optimizer)
        self._validate_epoch(epoch)
        self._validate_global_step(global_step)

        if scheduler is not None and not callable(
            getattr(scheduler, "state_dict", None)
        ):
            raise TypeError(
                "Scheduler must provide state_dict()."
            )

        if metrics is not None and not isinstance(metrics, dict):
            raise TypeError("Metrics must be a dictionary.")

        if extra_state is not None and not isinstance(
            extra_state, dict
        ):
            raise TypeError("Extra state must be a dictionary.")

        checkpoint_path = self._get_checkpoint_path(filename)

        checkpoint = {
            "checkpoint_version": self.CHECKPOINT_VERSION,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": (
                optimizer.state_dict()
                if optimizer is not None
                else None
            ),
            "scheduler_state_dict": (
                scheduler.state_dict()
                if scheduler is not None
                else None
            ),
            "epoch": epoch,
            "global_step": global_step,
            "metrics": metrics or {},
            "extra_state": extra_state or {},
        }

        temporary_path = None

        try:
            # Save to a temporary file first.
            with tempfile.NamedTemporaryFile(
                dir=self.checkpoint_dir,
                suffix=".tmp",
                delete=False,
            ) as temporary_file:

                temporary_path = Path(temporary_file.name)

            torch.save(checkpoint, temporary_path)

            # Replace destination atomically.
            os.replace(
                temporary_path,
                checkpoint_path,
            )

        except Exception:
            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()

            raise

        return checkpoint_path

    def load_checkpoint(
        self,
        model: nn.Module,
        filename: str = "latest.pt",
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[Any] = None,
        map_location: Any = "cpu",
        strict: bool = True,
    ) -> Dict[str, Any]:

        self._validate_model(model)
        self._validate_optimizer(optimizer)

        checkpoint_path = self._get_checkpoint_path(filename)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=map_location,
                weights_only=True,
            )

        except Exception as exc:
            raise RuntimeError(
                f"Failed to load checkpoint: {checkpoint_path}"
            ) from exc

        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid checkpoint format.")

        required_keys = {
            "checkpoint_version",
            "model_state_dict",
            "optimizer_state_dict",
            "scheduler_state_dict",
            "epoch",
            "global_step",
            "metrics",
            "extra_state",
        }

        missing_keys = required_keys - checkpoint.keys()

        if missing_keys:
            raise ValueError(
                f"Checkpoint missing keys: {missing_keys}"
            )

        if checkpoint["checkpoint_version"] != self.CHECKPOINT_VERSION:
            raise ValueError("Unsupported checkpoint version.")

        if not isinstance(checkpoint["model_state_dict"], dict):
            raise ValueError("Invalid model state dictionary.")

        self._validate_epoch(checkpoint["epoch"])
        self._validate_global_step(checkpoint["global_step"])

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=strict,
        )

        if optimizer is not None:

            optimizer_state = checkpoint["optimizer_state_dict"]

            if optimizer_state is None:
                raise ValueError(
                    "Checkpoint does not contain optimizer state."
                )

            optimizer.load_state_dict(optimizer_state)

        if scheduler is not None:

            scheduler_state = checkpoint["scheduler_state_dict"]

            if scheduler_state is None:
                raise ValueError(
                    "Checkpoint does not contain scheduler state."
                )

            scheduler.load_state_dict(scheduler_state)

        return {
            "epoch": checkpoint["epoch"],
            "global_step": checkpoint["global_step"],
            "metrics": checkpoint["metrics"],
            "extra_state": checkpoint["extra_state"],
        }

    def save_best_checkpoint(
        self,
        model: nn.Module,
        metric_value: float,
        filename: str = "best.pt",
        mode: str = "max",
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[Any] = None,
        epoch: int = 0,
        global_step: int = 0,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> bool:

        if isinstance(metric_value, bool) or not isinstance(
            metric_value, (int, float)
        ):
            raise TypeError("Metric value must be numeric.")

        if not torch.isfinite(torch.tensor(float(metric_value))).item():
            raise ValueError("Metric value must be finite.")

        if mode not in {"min", "max"}:
            raise ValueError("Mode must be either 'min' or 'max'.")

        is_better = (
            self.best_metric is None
            or (
                metric_value > self.best_metric
                if mode == "max"
                else metric_value < self.best_metric
            )
        )

        if not is_better:
            return False

        self.save_checkpoint(
            model=model,
            filename=filename,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            metrics=metrics,
        )

        self.best_metric = float(metric_value)

        return True
