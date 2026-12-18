
import os
import random
from typing import Any, Dict, Optional

import numpy as np
import torch


class ReproducibilityManager:
    """
    Centralized reproducibility manager.

    Controls:
    - Python random seed
    - NumPy random seed
    - PyTorch CPU seed
    - PyTorch CUDA seeds
    - Deterministic algorithms
    - cuDNN settings
    - DataLoader worker seeds
    - RNG state saving and restoration
    """

    def __init__(
        self,
        seed: int = 42,
        deterministic: bool = True,
        warn_only: bool = False,
    ) -> None:

        self._validate_seed(seed)

        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a boolean.")

        if not isinstance(warn_only, bool):
            raise TypeError("warn_only must be a boolean.")

        self.seed = seed
        self.deterministic = deterministic
        self.warn_only = warn_only

        self.set_seed()

    @staticmethod
    def _validate_seed(seed: int) -> None:

        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("Seed must be an integer.")

        if seed < 0:
            raise ValueError("Seed cannot be negative.")

    def set_seed(self) -> None:
        """Set seeds across supported random libraries."""

        random.seed(self.seed)

        np.random.seed(self.seed)

        torch.manual_seed(self.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self._configure_determinism()

    def _configure_determinism(self) -> None:
        """Configure deterministic execution where supported."""

        torch.use_deterministic_algorithms(
            self.deterministic,
            warn_only=self.warn_only,
        )

        if hasattr(torch.backends, "cudnn"):

            torch.backends.cudnn.deterministic = (
                self.deterministic
            )

            torch.backends.cudnn.benchmark = (
                not self.deterministic
            )

    def worker_init_fn(self, worker_id: int) -> None:
        """
        Initialize random seeds for a DataLoader worker.

        Pass this method as DataLoader(worker_init_fn=...).
        """

        if (
            isinstance(worker_id, bool)
            or not isinstance(worker_id, int)
        ):
            raise TypeError("Worker ID must be an integer.")

        if worker_id < 0:
            raise ValueError("Worker ID cannot be negative.")

        worker_seed = torch.initial_seed() % (2 ** 32)

        np.random.seed(worker_seed)
        random.seed(worker_seed)

    def create_generator(
        self,
        device: str = "cpu",
        offset: int = 0,
    ) -> torch.Generator:
        """Create an independently seeded PyTorch generator."""

        if isinstance(offset, bool) or not isinstance(offset, int):
            raise TypeError("Offset must be an integer.")

        if offset < 0:
            raise ValueError("Offset cannot be negative.")

        generator = torch.Generator(device=device)

        generator.manual_seed(self.seed + offset)

        return generator

    def get_rng_state(self) -> Dict[str, Any]:
        """Capture current random number generator states."""

        state = {
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": None,
        }

        if torch.cuda.is_available():
            state["cuda_rng_state_all"] = (
                torch.cuda.get_rng_state_all()
            )

        return state

    def restore_rng_state(
        self,
        state: Dict[str, Any],
    ) -> None:
        """Restore previously captured random states."""

        if not isinstance(state, dict):
            raise TypeError("RNG state must be a dictionary.")

        required_keys = {
            "python_rng_state",
            "numpy_rng_state",
            "torch_rng_state",
            "cuda_rng_state_all",
        }

        missing_keys = required_keys - state.keys()

        if missing_keys:
            raise ValueError(
                f"Missing RNG state keys: {missing_keys}"
            )

        try:
            random.setstate(state["python_rng_state"])

            np.random.set_state(state["numpy_rng_state"])

            torch.set_rng_state(
                state["torch_rng_state"].cpu()
            )

            cuda_state = state["cuda_rng_state_all"]

            if cuda_state is not None:

                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "Checkpoint contains CUDA RNG states, "
                        "but CUDA is unavailable."
                    )

                torch.cuda.set_rng_state_all(cuda_state)

        except Exception as exc:
            raise RuntimeError(
                "Failed to restore RNG states."
            ) from exc

    def get_reproducibility_report(self) -> Dict[str, Any]:
        """Return current reproducibility configuration."""

        cuda_available = torch.cuda.is_available()

        return {
            "seed": self.seed,
            "deterministic": self.deterministic,
            "warn_only": self.warn_only,
            "python_seed_set": True,
            "numpy_seed_set": True,
            "torch_seed_set": True,
            "cuda_available": cuda_available,
            "cuda_seed_set": cuda_available,
            "cudnn_deterministic": (
                torch.backends.cudnn.deterministic
                if hasattr(torch.backends, "cudnn")
                else None
            ),
            "cudnn_benchmark": (
                torch.backends.cudnn.benchmark
                if hasattr(torch.backends, "cudnn")
                else None
            ),
            "deterministic_algorithms_enabled": (
                torch.are_deterministic_algorithms_enabled()
            ),
            "pytorch_version": torch.__version__,
            "numpy_version": np.__version__,
        }


def seed_everything(
    seed: int = 42,
    deterministic: bool = True,
    warn_only: bool = False,
) -> ReproducibilityManager:
    """
    Convenience function for configuring reproducibility.
    """

    return ReproducibilityManager(
        seed=seed,
        deterministic=deterministic,
        warn_only=warn_only,
    )
