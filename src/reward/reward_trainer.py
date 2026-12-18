
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader


class RewardModelTrainer:
    """
    Trains a Reward Model using pairwise preference ranking loss.

    Expected records:
    {
        "prompt": "...",
        "chosen": "...",
        "rejected": "..."
    }
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        learning_rate: float = 1e-5,
        max_length: int = 512,
        gradient_clip: float = 1.0,
    ) -> None:

        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        if gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive.")

        if tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must have a pad token.")

        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.gradient_clip = gradient_clip

        self.device = next(model.parameters()).device

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
        )

        self.training_history: List[Dict[str, float]] = []

    def _prepare_inputs(
        self,
        records: List[Dict[str, str]],
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Combine prompt with chosen/rejected responses
        and tokenize both batches.
        """

        chosen_texts = []
        rejected_texts = []

        eos_token = self.tokenizer.eos_token or ""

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

            prompt = record["prompt"]
            chosen = record["chosen"]
            rejected = record["rejected"]

            chosen_texts.append(
                f"{prompt}{eos_token}{chosen}{eos_token}"
            )

            rejected_texts.append(
                f"{prompt}{eos_token}{rejected}{eos_token}"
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

        chosen_inputs = {
            key: value.to(self.device)
            for key, value in chosen_inputs.items()
        }

        rejected_inputs = {
            key: value.to(self.device)
            for key, value in rejected_inputs.items()
        }

        return {
            "chosen": chosen_inputs,
            "rejected": rejected_inputs,
        }

    def compute_loss(
        self,
        chosen_rewards: torch.Tensor,
        rejected_rewards: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calculate pairwise preference ranking loss.

        Loss = -log(sigmoid(chosen - rejected))
        """

        if chosen_rewards.shape != rejected_rewards.shape:
            raise ValueError(
                "Chosen and rejected reward shapes must match."
            )

        reward_difference = chosen_rewards - rejected_rewards

        loss = F.softplus(-reward_difference).mean()

        return loss

    def train_step(
        self,
        records: List[Dict[str, str]],
    ) -> Dict[str, float]:
        """Perform one optimization step."""

        if not records:
            raise ValueError("Training batch cannot be empty.")

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        inputs = self._prepare_inputs(records)

        chosen_rewards = self.model(
            input_ids=inputs["chosen"]["input_ids"],
            attention_mask=inputs["chosen"]["attention_mask"],
        )

        rejected_rewards = self.model(
            input_ids=inputs["rejected"]["input_ids"],
            attention_mask=inputs["rejected"]["attention_mask"],
        )

        loss = self.compute_loss(
            chosen_rewards,
            rejected_rewards,
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite reward model loss.")

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=self.gradient_clip,
        )

        self.optimizer.step()

        with torch.no_grad():
            accuracy = (
                chosen_rewards > rejected_rewards
            ).float().mean()

        return {
            "loss": loss.item(),
            "preference_accuracy": accuracy.item(),
            "mean_chosen_reward": chosen_rewards.mean().item(),
            "mean_rejected_reward": rejected_rewards.mean().item(),
            "reward_margin": (
                chosen_rewards - rejected_rewards
            ).mean().item(),
            "gradient_norm": float(grad_norm),
        }

    def train_epoch(
        self,
        dataset: Any,
        batch_size: int = 4,
        shuffle: bool = True,
    ) -> Dict[str, float]:
        """Train the model for one complete epoch."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=lambda records: records,
        )

        epoch_metrics = {
            "loss": 0.0,
            "preference_accuracy": 0.0,
            "mean_chosen_reward": 0.0,
            "mean_rejected_reward": 0.0,
            "reward_margin": 0.0,
            "gradient_norm": 0.0,
        }

        total_batches = 0

        for batch in loader:

            metrics = self.train_step(batch)

            for key in epoch_metrics:
                epoch_metrics[key] += metrics[key]

            total_batches += 1

        if total_batches == 0:
            raise ValueError("Training dataset is empty.")

        epoch_metrics = {
            key: value / total_batches
            for key, value in epoch_metrics.items()
        }

        self.training_history.append(epoch_metrics.copy())

        return epoch_metrics

    def save_checkpoint(
        self,
        checkpoint_path: str,
        epoch: int = 0,
    ) -> None:
        """Save model and optimizer checkpoint."""

        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "training_history": self.training_history,
            },
            path,
        )
