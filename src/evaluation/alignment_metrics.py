
from typing import Any, Dict, List, Optional

import torch


class AlignmentMetrics:
    """
    Calculates alignment and preference optimization metrics.

    Supported metrics:
    - Preference accuracy
    - Reward margin
    - Reward statistics
    - KL divergence
    - Response length statistics
    - Metric aggregation
    """

    def __init__(self) -> None:
        self.metric_history: List[Dict[str, Any]] = []

    @staticmethod
    def _validate_tensor(
        tensor: torch.Tensor,
        name: str,
    ) -> None:

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a PyTorch tensor.")

        if tensor.numel() == 0:
            raise ValueError(f"{name} cannot be empty.")

        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} contains non-finite values.")

    def calculate_preference_accuracy(
        self,
        chosen_rewards: torch.Tensor,
        rejected_rewards: torch.Tensor,
    ) -> float:
        """
        Calculate percentage of pairs where chosen reward
        is greater than rejected reward.

        Ties receive half credit.
        """

        self._validate_tensor(chosen_rewards, "chosen_rewards")
        self._validate_tensor(rejected_rewards, "rejected_rewards")

        if chosen_rewards.shape != rejected_rewards.shape:
            raise ValueError(
                "Chosen and rejected reward shapes must match."
            )

        differences = chosen_rewards - rejected_rewards

        correct = (
            (differences > 0).float()
            + 0.5 * (differences == 0).float()
        )

        return correct.mean().item()

    def calculate_reward_margin(
        self,
        chosen_rewards: torch.Tensor,
        rejected_rewards: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Calculate the reward difference between chosen
        and rejected responses.
        """

        self._validate_tensor(chosen_rewards, "chosen_rewards")
        self._validate_tensor(rejected_rewards, "rejected_rewards")

        if chosen_rewards.shape != rejected_rewards.shape:
            raise ValueError(
                "Reward tensors must have matching shapes."
            )

        margins = chosen_rewards - rejected_rewards

        return {
            "mean_margin": margins.mean().item(),
            "min_margin": margins.min().item(),
            "max_margin": margins.max().item(),
            "positive_margin_ratio": (
                (margins > 0).float().mean().item()
            ),
        }

    def calculate_reward_statistics(
        self,
        rewards: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Calculate basic reward distribution statistics.
        """

        self._validate_tensor(rewards, "rewards")

        rewards = rewards.float()

        return {
            "mean": rewards.mean().item(),
            "std": rewards.std(unbiased=False).item(),
            "min": rewards.min().item(),
            "max": rewards.max().item(),
            "median": rewards.median().item(),
        }

    def calculate_kl_divergence(
        self,
        policy_log_probs: torch.Tensor,
        reference_log_probs: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Calculate KL divergence between policy and reference
        distributions.

        Inputs must contain normalized log probabilities,
        not raw logits.

        Shape:
            [batch_size, sequence_length, vocabulary_size]
        """

        self._validate_tensor(policy_log_probs, "policy_log_probs")
        self._validate_tensor(
            reference_log_probs,
            "reference_log_probs",
        )

        if policy_log_probs.shape != reference_log_probs.shape:
            raise ValueError(
                "Policy and reference log probabilities "
                "must have matching shapes."
            )

        policy_log_probs = policy_log_probs.float()
        reference_log_probs = reference_log_probs.float()

        policy_probs = policy_log_probs.exp()

        # Forward KL: KL(policy || reference).
        token_kl = (
            policy_probs
            * (policy_log_probs - reference_log_probs)
        ).sum(dim=-1)

        if attention_mask is not None:

            if attention_mask.shape != token_kl.shape:
                raise ValueError(
                    "Attention mask shape must match "
                    "the batch and sequence dimensions."
                )

            mask = attention_mask.to(
                device=token_kl.device,
                dtype=token_kl.dtype,
            )

            if not torch.isfinite(mask).all():
                raise ValueError("Attention mask contains invalid values.")

            if torch.any((mask != 0) & (mask != 1)):
                raise ValueError(
                    "Attention mask must contain only 0 and 1."
                )

            valid_count = mask.sum()

            if valid_count == 0:
                raise ValueError(
                    "Attention mask contains no valid tokens."
                )

            mean_kl = (
                token_kl * mask
            ).sum() / valid_count

        else:
            mean_kl = token_kl.mean()

        return {
            "mean_kl": mean_kl.item(),
            "max_token_kl": token_kl.max().item(),
            "min_token_kl": token_kl.min().item(),
        }

    def calculate_response_length(
        self,
        responses: List[str],
    ) -> Dict[str, float]:
        """
        Calculate character-based response length statistics.

        This measures characters, not tokenizer tokens.
        """

        if not responses:
            raise ValueError("Responses cannot be empty.")

        if not all(isinstance(item, str) for item in responses):
            raise TypeError("All responses must be strings.")

        lengths = torch.tensor(
            [len(response) for response in responses],
            dtype=torch.float32,
        )

        return {
            "mean_length": lengths.mean().item(),
            "min_length": lengths.min().item(),
            "max_length": lengths.max().item(),
            "std_length": lengths.std(unbiased=False).item(),
        }

    def generate_report(
        self,
        chosen_rewards: torch.Tensor,
        rejected_rewards: torch.Tensor,
        responses: Optional[List[str]] = None,
        policy_log_probs: Optional[torch.Tensor] = None,
        reference_log_probs: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Generate a combined alignment evaluation report.
        """

        report = {
            "preference_accuracy": (
                self.calculate_preference_accuracy(
                    chosen_rewards,
                    rejected_rewards,
                )
            ),
            "reward_margin": (
                self.calculate_reward_margin(
                    chosen_rewards,
                    rejected_rewards,
                )
            ),
            "chosen_reward_statistics": (
                self.calculate_reward_statistics(
                    chosen_rewards
                )
            ),
            "rejected_reward_statistics": (
                self.calculate_reward_statistics(
                    rejected_rewards
                )
            ),
        }

        if responses is not None:
            report["response_length"] = (
                self.calculate_response_length(responses)
            )

        if policy_log_probs is not None or reference_log_probs is not None:

            if (
                policy_log_probs is None
                or reference_log_probs is None
            ):
                raise ValueError(
                    "Both policy and reference log probabilities "
                    "must be provided together."
                )

            report["kl_divergence"] = (
                self.calculate_kl_divergence(
                    policy_log_probs,
                    reference_log_probs,
                    attention_mask,
                )
            )

        self.metric_history.append(report.copy())

        return report

    def get_metric_history(self) -> List[Dict[str, Any]]:
        """Return previously generated evaluation reports."""

        return self.metric_history.copy()

    def reset_history(self) -> None:
        """Clear stored evaluation reports."""

        self.metric_history.clear()
