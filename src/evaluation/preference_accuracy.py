
from typing import Any, Dict, List, Optional

import torch


class PreferenceAccuracyEvaluator:
    """
    Evaluates preference prediction performance.

    Measures:
    - Correct predictions
    - Incorrect predictions
    - Tied predictions
    - Preference accuracy
    - Pairwise score margins
    - Detailed evaluation reports
    """

    def __init__(
        self,
        tie_tolerance: float = 0.0,
    ) -> None:

        if tie_tolerance < 0:
            raise ValueError(
                "tie_tolerance cannot be negative."
            )

        self.tie_tolerance = tie_tolerance

        self.evaluation_history: List[Dict[str, Any]] = []

    @staticmethod
    def _validate_scores(
        chosen_scores: torch.Tensor,
        rejected_scores: torch.Tensor,
    ) -> None:

        if not isinstance(chosen_scores, torch.Tensor):
            raise TypeError("chosen_scores must be a tensor.")

        if not isinstance(rejected_scores, torch.Tensor):
            raise TypeError("rejected_scores must be a tensor.")

        if chosen_scores.ndim != 1:
            raise ValueError(
                "chosen_scores must have shape [num_pairs]."
            )

        if rejected_scores.ndim != 1:
            raise ValueError(
                "rejected_scores must have shape [num_pairs]."
            )

        if chosen_scores.shape != rejected_scores.shape:
            raise ValueError(
                "Chosen and rejected scores must have matching shapes."
            )

        if chosen_scores.numel() == 0:
            raise ValueError("Score tensors cannot be empty.")

        if not torch.isfinite(chosen_scores).all():
            raise ValueError(
                "Chosen scores contain non-finite values."
            )

        if not torch.isfinite(rejected_scores).all():
            raise ValueError(
                "Rejected scores contain non-finite values."
            )

    def compare_pairs(
        self,
        chosen_scores: torch.Tensor,
        rejected_scores: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compare chosen and rejected scores pair by pair.
        """

        self._validate_scores(
            chosen_scores,
            rejected_scores,
        )

        differences = (
            chosen_scores - rejected_scores
        )

        correct_mask = (
            differences > self.tie_tolerance
        )

        incorrect_mask = (
            differences < -self.tie_tolerance
        )

        tied_mask = ~(
            correct_mask | incorrect_mask
        )

        return {
            "differences": differences,
            "correct_mask": correct_mask,
            "incorrect_mask": incorrect_mask,
            "tied_mask": tied_mask,
        }

    def calculate_accuracy(
        self,
        chosen_scores: torch.Tensor,
        rejected_scores: torch.Tensor,
    ) -> float:
        """
        Calculate preference accuracy.

        Correct pair = 1
        Incorrect pair = 0
        Tied pair = 0.5
        """

        comparisons = self.compare_pairs(
            chosen_scores,
            rejected_scores,
        )

        correct = comparisons["correct_mask"].float()
        tied = comparisons["tied_mask"].float()

        accuracy = (
            correct + 0.5 * tied
        ).mean()

        return accuracy.item()

    def calculate_statistics(
        self,
        chosen_scores: torch.Tensor,
        rejected_scores: torch.Tensor,
    ) -> Dict[str, Any]:
        """
        Calculate pairwise preference statistics.
        """

        comparisons = self.compare_pairs(
            chosen_scores,
            rejected_scores,
        )

        correct_count = int(
            comparisons["correct_mask"].sum().item()
        )

        incorrect_count = int(
            comparisons["incorrect_mask"].sum().item()
        )

        tied_count = int(
            comparisons["tied_mask"].sum().item()
        )

        total_pairs = chosen_scores.numel()

        accuracy = (
            correct_count + 0.5 * tied_count
        ) / total_pairs

        differences = comparisons["differences"]

        return {
            "total_pairs": total_pairs,
            "correct_pairs": correct_count,
            "incorrect_pairs": incorrect_count,
            "tied_pairs": tied_count,
            "accuracy": accuracy,
            "accuracy_percentage": accuracy * 100.0,
            "mean_score_margin": differences.float().mean().item(),
            "min_score_margin": differences.min().item(),
            "max_score_margin": differences.max().item(),
            "correct_ratio": correct_count / total_pairs,
            "incorrect_ratio": incorrect_count / total_pairs,
            "tie_ratio": tied_count / total_pairs,
        }

    def evaluate(
        self,
        chosen_scores: torch.Tensor,
        rejected_scores: torch.Tensor,
        pair_ids: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate preference predictions and produce
        a detailed report.
        """

        statistics = self.calculate_statistics(
            chosen_scores,
            rejected_scores,
        )

        if pair_ids is not None:

            if len(pair_ids) != statistics["total_pairs"]:
                raise ValueError(
                    "pair_ids length must match number of pairs."
                )

        comparisons = self.compare_pairs(
            chosen_scores,
            rejected_scores,
        )

        pair_results = []

        for index in range(statistics["total_pairs"]):

            if comparisons["correct_mask"][index]:
                status = "correct"

            elif comparisons["incorrect_mask"][index]:
                status = "incorrect"

            else:
                status = "tie"

            pair_results.append({
                "pair_id": (
                    pair_ids[index]
                    if pair_ids is not None
                    else index
                ),
                "chosen_score": chosen_scores[index].item(),
                "rejected_score": rejected_scores[index].item(),
                "score_margin": (
                    comparisons["differences"][index].item()
                ),
                "status": status,
            })

        report = {
            **statistics,
            "pair_results": pair_results,
        }

        self.evaluation_history.append(report.copy())

        return report

    def get_evaluation_history(
        self,
    ) -> List[Dict[str, Any]]:
        """Return previous evaluation reports."""

        return self.evaluation_history.copy()

    def reset_history(self) -> None:
        """Clear evaluation history."""

        self.evaluation_history.clear()
