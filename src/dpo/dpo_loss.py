
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DPOLoss(nn.Module):
    """
    Direct Preference Optimization loss.

    Compares chosen and rejected response probabilities
    between policy and reference models.
    """

    def __init__(
        self,
        beta: float = 0.1,
        label_smoothing: float = 0.0,
        loss_type: str = "sigmoid",
    ) -> None:

        super().__init__()

        if beta <= 0:
            raise ValueError("Beta must be positive.")

        if not 0.0 <= label_smoothing < 0.5:
            raise ValueError(
                "Label smoothing must be between 0 and 0.5."
            )

        supported_losses = {"sigmoid", "ipo"}

        if loss_type not in supported_losses:
            raise ValueError(
                f"Unsupported loss type: {loss_type}. "
                f"Supported types: {supported_losses}"
            )

        self.beta = beta
        self.label_smoothing = label_smoothing
        self.loss_type = loss_type

    @staticmethod
    def _validate_inputs(
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        reference_chosen_logps: torch.Tensor,
        reference_rejected_logps: torch.Tensor,
    ) -> None:

        tensors = [
            policy_chosen_logps,
            policy_rejected_logps,
            reference_chosen_logps,
            reference_rejected_logps,
        ]

        if not all(
            isinstance(tensor, torch.Tensor)
            for tensor in tensors
        ):
            raise TypeError("All log probabilities must be tensors.")

        expected_shape = policy_chosen_logps.shape

        if policy_chosen_logps.ndim != 1:
            raise ValueError(
                "Log probability tensors must have shape [batch_size]."
            )

        for tensor in tensors:

            if tensor.shape != expected_shape:
                raise ValueError(
                    "All log probability tensors must have matching shapes."
                )

            if not torch.isfinite(tensor).all():
                raise ValueError(
                    "Log probabilities must contain finite values."
                )

    def compute_log_ratios(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        reference_chosen_logps: torch.Tensor,
        reference_rejected_logps: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Calculate policy-reference log probability differences.
        """

        self._validate_inputs(
            policy_chosen_logps,
            policy_rejected_logps,
            reference_chosen_logps,
            reference_rejected_logps,
        )

        chosen_log_ratio = (
            policy_chosen_logps
            - reference_chosen_logps
        )

        rejected_log_ratio = (
            policy_rejected_logps
            - reference_rejected_logps
        )

        logits = self.beta * (
            chosen_log_ratio - rejected_log_ratio
        )

        return {
            "chosen_log_ratio": chosen_log_ratio,
            "rejected_log_ratio": rejected_log_ratio,
            "logits": logits,
        }

    def forward(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        reference_chosen_logps: torch.Tensor,
        reference_rejected_logps: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute DPO loss and preference metrics.
        """

        ratios = self.compute_log_ratios(
            policy_chosen_logps,
            policy_rejected_logps,
            reference_chosen_logps,
            reference_rejected_logps,
        )

        logits = ratios["logits"]

        if self.loss_type == "sigmoid":

            # Standard DPO objective with label smoothing.
            losses = (
                -(
                    1.0 - self.label_smoothing
                ) * F.logsigmoid(logits)

                - self.label_smoothing
                * F.logsigmoid(-logits)
            )

        elif self.loss_type == "ipo":

            # IPO objective.
            losses = (
                logits - 1.0 / (2.0 * self.beta)
            ).pow(2)

        chosen_rewards = (
            self.beta * ratios["chosen_log_ratio"]
        )

        rejected_rewards = (
            self.beta * ratios["rejected_log_ratio"]
        )

        reward_margin = (
            chosen_rewards - rejected_rewards
        )

        preference_accuracy = (
            reward_margin > 0
        ).float().mean()

        return {
            "loss": losses.mean(),
            "losses": losses,
            "logits": logits,
            "chosen_rewards": chosen_rewards.detach(),
            "rejected_rewards": rejected_rewards.detach(),
            "reward_margin": reward_margin.detach(),
            "preference_accuracy": preference_accuracy.detach(),
        }
