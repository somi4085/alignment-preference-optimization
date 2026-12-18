
from typing import Any, Dict, List

import torch


class RewardModelEvaluator:
    """
    Evaluates a trained Reward Model using preference pairs.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        max_length: int = 512,
    ) -> None:

        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        if tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must have a pad token.")

        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.device = next(model.parameters()).device

    def _prepare_inputs(
        self,
        records: List[Dict[str, str]],
    ) -> Dict[str, Dict[str, torch.Tensor]]:

        eos_token = self.tokenizer.eos_token or ""

        chosen_texts = []
        rejected_texts = []

        for index, record in enumerate(records):

            for field in ("prompt", "chosen", "rejected"):

                if field not in record:
                    raise ValueError(
                        f"Missing field '{field}' in record {index}."
                    )

                if not isinstance(record[field], str):
                    raise TypeError(
                        f"Field '{field}' must be a string."
                    )

                if not record[field].strip():
                    raise ValueError(
                        f"Field '{field}' cannot be empty."
                    )

            chosen_texts.append(
                f"{record['prompt']}{eos_token}"
                f"{record['chosen']}{eos_token}"
            )

            rejected_texts.append(
                f"{record['prompt']}{eos_token}"
                f"{record['rejected']}{eos_token}"
            )

        chosen_inputs = self.tokenizer(
            chosen_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        rejected_inputs = self.tokenizer(
            rejected_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "chosen": {
                key: value.to(self.device)
                for key, value in chosen_inputs.items()
            },
            "rejected": {
                key: value.to(self.device)
                for key, value in rejected_inputs.items()
            },
        }

    @torch.inference_mode()
    def evaluate_batch(
        self,
        records: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """Evaluate one batch of preference records."""

        if not records:
            raise ValueError("Evaluation batch cannot be empty.")

        self.model.eval()

        inputs = self._prepare_inputs(records)

        chosen_rewards = self.model(
            input_ids=inputs["chosen"]["input_ids"],
            attention_mask=inputs["chosen"]["attention_mask"],
        )

        rejected_rewards = self.model(
            input_ids=inputs["rejected"]["input_ids"],
            attention_mask=inputs["rejected"]["attention_mask"],
        )

        differences = chosen_rewards - rejected_rewards

        accuracy = (
            (differences > 0).float().mean()
            + 0.5 * (differences == 0).float().mean()
        )

        return {
            "preference_accuracy": accuracy.item(),
            "mean_chosen_reward": chosen_rewards.mean().item(),
            "mean_rejected_reward": rejected_rewards.mean().item(),
            "mean_reward_margin": differences.mean().item(),
            "num_pairs": len(records),
        }

    def evaluate(
        self,
        dataset: Any,
        batch_size: int = 4,
    ) -> Dict[str, Any]:
        """Evaluate the complete dataset."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        total_pairs = 0
        correct_pairs = 0
        total_margin = 0.0
        total_chosen_reward = 0.0
        total_rejected_reward = 0.0

        for start in range(0, len(dataset), batch_size):

            batch = [
                dataset[index]
                for index in range(
                    start,
                    min(start + batch_size, len(dataset)),
                )
            ]

            metrics = self.evaluate_batch(batch)

            count = metrics["num_pairs"]

            total_pairs += count

            total_margin += (
                metrics["mean_reward_margin"] * count
            )

            total_chosen_reward += (
                metrics["mean_chosen_reward"] * count
            )

            total_rejected_reward += (
                metrics["mean_rejected_reward"] * count
            )

            # Recalculate correct pair count using raw rewards
            inputs = self._prepare_inputs(batch)

            with torch.inference_mode():
                chosen = self.model(
                    input_ids=inputs["chosen"]["input_ids"],
                    attention_mask=inputs["chosen"]["attention_mask"],
                )

                rejected = self.model(
                    input_ids=inputs["rejected"]["input_ids"],
                    attention_mask=inputs["rejected"]["attention_mask"],
                )

                correct_pairs += int(
                    (
                        (chosen > rejected).float()
                        + 0.5 * (chosen == rejected).float()
                    ).sum().item()
                )

        if total_pairs == 0:
            raise ValueError("Evaluation dataset is empty.")

        return {
            "total_pairs": total_pairs,
            "preference_accuracy": correct_pairs / total_pairs,
            "mean_chosen_reward": total_chosen_reward / total_pairs,
            "mean_rejected_reward": total_rejected_reward / total_pairs,
            "mean_reward_margin": total_margin / total_pairs,
        }
