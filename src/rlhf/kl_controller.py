
from dataclasses import dataclass


@dataclass
class AdaptiveKLConfig:
    initial_kl_coefficient: float = 0.2
    target_kl: float = 6.0
    adaptation_horizon: int = 10000
    min_coefficient: float = 1e-4
    max_coefficient: float = 10.0


class FixedKLController:
    """
    Maintains a constant KL penalty coefficient.
    """

    def __init__(self, coefficient: float = 0.2) -> None:

        if coefficient < 0:
            raise ValueError(
                "KL coefficient cannot be negative."
            )

        self.coefficient = coefficient

    def update(self, measured_kl: float, n_steps: int = 1) -> float:
        """Keep coefficient unchanged."""

        if measured_kl < 0 or n_steps <= 0:
            raise ValueError("Invalid KL measurement or steps.")

        return self.coefficient

    def value(self) -> float:
        return self.coefficient


class AdaptiveKLController:
    """
    Dynamically adjusts KL coefficient based on
    measured KL divergence.
    """

    def __init__(
        self,
        config: AdaptiveKLConfig = AdaptiveKLConfig(),
    ) -> None:

        if config.initial_kl_coefficient <= 0:
            raise ValueError(
                "Initial KL coefficient must be positive."
            )

        if config.target_kl <= 0:
            raise ValueError("Target KL must be positive.")

        if config.adaptation_horizon <= 0:
            raise ValueError(
                "Adaptation horizon must be positive."
            )

        if config.min_coefficient <= 0:
            raise ValueError(
                "Minimum coefficient must be positive."
            )

        if config.max_coefficient < config.min_coefficient:
            raise ValueError(
                "Maximum coefficient must be >= minimum."
            )

        self.config = config

        self.coefficient = min(
            max(
                config.initial_kl_coefficient,
                config.min_coefficient,
            ),
            config.max_coefficient,
        )

    def update(
        self,
        measured_kl: float,
        n_steps: int = 1,
    ) -> float:
        """
        Adapt coefficient according to target KL.

        KL above target:
            Increase penalty coefficient.

        KL below target:
            Decrease penalty coefficient.
        """

        if measured_kl < 0:
            raise ValueError("Measured KL cannot be negative.")

        if n_steps <= 0:
            raise ValueError("n_steps must be positive.")

        error = (
            measured_kl / self.config.target_kl
        ) - 1.0

        # Limit adjustment to avoid unstable changes.
        proportional_error = max(
            min(error, 0.2),
            -0.2,
        )

        multiplier = (
            1.0
            + proportional_error
            * n_steps
            / self.config.adaptation_horizon
        )

        self.coefficient *= multiplier

        self.coefficient = min(
            max(
                self.coefficient,
                self.config.min_coefficient,
            ),
            self.config.max_coefficient,
        )

        return self.coefficient

    def value(self) -> float:
        """Return current KL coefficient."""

        return self.coefficient
