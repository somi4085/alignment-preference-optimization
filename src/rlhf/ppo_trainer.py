
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW


class ValueHead(nn.Module):
    """
    Predicts the expected future reward for each token state.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        self.value_layer = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.value_layer(hidden_states).squeeze(-1)


class PPOTrainer:
    """
    Minimal custom PPO trainer for causal language models.

    Supports:
    - Policy model optimization
    - Frozen reference model
    - Frozen reward model
    - Token-level KL penalty
    - Generalized Advantage Estimation
    - PPO clipped policy objective
    - Clipped value function objective
    """

    def __init__(
        self,
        policy_model: nn.Module,
        reference_model: nn.Module,
        reward_model: nn.Module,
        tokenizer: Any,
        kl_controller: Any,
        learning_rate: float = 1e-5,
        clip_range: float = 0.2,
        value_clip_range: float = 0.2,
        value_loss_coefficient: float = 0.5,
        entropy_coefficient: float = 0.0,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        max_grad_norm: float = 1.0,
        max_new_tokens: int = 32,
        ppo_epochs: int = 4,
        mini_batch_size: int = 2,
    ) -> None:

        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if not 0 < clip_range < 1:
            raise ValueError("clip_range must be between 0 and 1.")

        if value_clip_range <= 0:
            raise ValueError("value_clip_range must be positive.")

        if value_loss_coefficient < 0:
            raise ValueError("value_loss_coefficient cannot be negative.")

        if entropy_coefficient < 0:
            raise ValueError("entropy_coefficient cannot be negative.")

        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be between 0 and 1.")

        if not 0 <= gae_lambda <= 1:
            raise ValueError("gae_lambda must be between 0 and 1.")

        if max_grad_norm <= 0 or max_new_tokens <= 0:
            raise ValueError("Gradient norm and generation length must be positive.")

        if ppo_epochs <= 0 or mini_batch_size <= 0:
            raise ValueError("PPO epochs and mini batch size must be positive.")

        if tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must have a pad token.")

        self.policy_model = policy_model
        self.reference_model = reference_model
        self.reward_model = reward_model
        self.tokenizer = tokenizer
        self.kl_controller = kl_controller

        self.device = next(policy_model.parameters()).device

        self.clip_range = clip_range
        self.value_clip_range = value_clip_range
        self.value_loss_coefficient = value_loss_coefficient
        self.entropy_coefficient = entropy_coefficient

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.max_grad_norm = max_grad_norm
        self.max_new_tokens = max_new_tokens
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size

        hidden_size = getattr(
            policy_model.config,
            "hidden_size",
            getattr(policy_model.config, "n_embd", None),
        )

        if hidden_size is None:
            raise ValueError("Could not determine model hidden size.")

        self.value_head = ValueHead(hidden_size).to(self.device)

        trainable_parameters = [
            parameter
            for parameter in self.policy_model.parameters()
            if parameter.requires_grad
        ]

        trainable_parameters += list(self.value_head.parameters())

        self.optimizer = AdamW(
            trainable_parameters,
            lr=learning_rate,
        )

        # Reference and reward models must remain frozen.
        self.reference_model.eval()
        self.reward_model.eval()

        for parameter in self.reference_model.parameters():
            parameter.requires_grad = False

        for parameter in self.reward_model.parameters():
            parameter.requires_grad = False

        self.training_history: List[Dict[str, float]] = []

    def _prepare_prompts(
        self,
        prompts: List[str],
    ) -> Dict[str, torch.Tensor]:

        if not prompts:
            raise ValueError("Prompt batch cannot be empty.")

        original_padding_side = self.tokenizer.padding_side

        try:
            # Decoder-only generation works with left-padded batches.
            self.tokenizer.padding_side = "left"

            encoded = self.tokenizer(
                prompts,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )

        finally:
            self.tokenizer.padding_side = original_padding_side

        return {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

    @torch.no_grad()
    def _generate_responses(
        self,
        prompt_inputs: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:

        self.policy_model.eval()

        generated = self.policy_model.generate(
            input_ids=prompt_inputs["input_ids"],
            attention_mask=prompt_inputs["attention_mask"],
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=False,
        )

        prompt_width = prompt_inputs["input_ids"].size(1)

        response_ids = generated[:, prompt_width:]

        if response_ids.size(1) == 0:
            raise RuntimeError("Model generated no response tokens.")

        # Mark generated tokens valid up to and including EOS.
        response_mask = torch.ones_like(response_ids)

        if self.tokenizer.eos_token_id is not None:
            eos_matches = (
                response_ids == self.tokenizer.eos_token_id
            )

            # Tokens following the first EOS are padding.
            after_eos = (
                eos_matches.cumsum(dim=1) - eos_matches.long()
            ) > 0

            response_mask = (~after_eos).long()

        if torch.any(response_mask.sum(dim=1) == 0):
            raise RuntimeError("Generated response has no valid tokens.")

        full_input_ids = torch.cat(
            [prompt_inputs["input_ids"], response_ids],
            dim=1,
        )

        full_attention_mask = torch.cat(
            [prompt_inputs["attention_mask"], response_mask],
            dim=1,
        )

        return {
            "input_ids": full_input_ids,
            "attention_mask": full_attention_mask,
            "response_ids": response_ids,
            "response_mask": response_mask,
            "prompt_width": torch.tensor(
                prompt_width,
                device=self.device,
            ),
        }

    def _get_policy_outputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_width: int,
    ) -> Dict[str, torch.Tensor]:

        outputs = self.policy_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        # Logits at position t-1 predict token t.
        response_logits = outputs.logits[
            :, prompt_width - 1:-1, :
        ]

        hidden_states = outputs.hidden_states[-1][
            :, prompt_width - 1:-1, :
        ]

        response_values = self.value_head(hidden_states)

        return {
            "logits": response_logits,
            "values": response_values,
        }

    @staticmethod
    def _get_token_log_probs(
        logits: torch.Tensor,
        response_ids: torch.Tensor,
    ) -> torch.Tensor:

        log_probs = F.log_softmax(
            logits.float(),
            dim=-1,
        )

        return log_probs.gather(
            dim=-1,
            index=response_ids.unsqueeze(-1),
        ).squeeze(-1)

    @torch.no_grad()
    def _get_reference_log_probs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_width: int,
        response_ids: torch.Tensor,
    ) -> torch.Tensor:

        outputs = self.reference_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        response_logits = outputs.logits[
            :, prompt_width - 1:-1, :
        ]

        return self._get_token_log_probs(
            response_logits,
            response_ids,
        )

    @torch.no_grad()
    def _get_terminal_rewards(
        self,
        prompts: List[str],
        responses: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> torch.Tensor:

        response_texts = self.tokenizer.batch_decode(
            responses,
            skip_special_tokens=True,
        )

        eos_token = self.tokenizer.eos_token or ""

        combined_texts = [
            f"{prompt}{eos_token}{response}{eos_token}"
            for prompt, response in zip(prompts, response_texts)
        ]

        original_padding_side = self.tokenizer.padding_side

        try:
            self.tokenizer.padding_side = "right"

            encoded = self.tokenizer(
                combined_texts,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )

        finally:
            self.tokenizer.padding_side = original_padding_side

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        self.reward_model.eval()

        rewards = self.reward_model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
        )

        return rewards.float()

    @torch.no_grad()
    def _collect_rollouts(
        self,
        prompts: List[str],
    ) -> Dict[str, torch.Tensor]:

        prompt_inputs = self._prepare_prompts(prompts)

        generated = self._generate_responses(prompt_inputs)

        input_ids = generated["input_ids"]
        attention_mask = generated["attention_mask"]
        response_ids = generated["response_ids"]
        response_mask = generated["response_mask"]

        prompt_width = int(generated["prompt_width"].item())

        policy_outputs = self._get_policy_outputs(
            input_ids,
            attention_mask,
            prompt_width,
        )

        old_log_probs = self._get_token_log_probs(
            policy_outputs["logits"],
            response_ids,
        )

        old_values = policy_outputs["values"]

        reference_log_probs = self._get_reference_log_probs(
            input_ids,
            attention_mask,
            prompt_width,
            response_ids,
        )

        terminal_rewards = self._get_terminal_rewards(
            prompts,
            response_ids,
            response_mask,
        )

        # Sampled token-level KL estimate.
        log_ratio = old_log_probs - reference_log_probs

        kl_coefficient = self.kl_controller.value()

        token_rewards = (
            -kl_coefficient * log_ratio
        )

        # Add the reward model score to the final valid token.
        last_indices = response_mask.sum(dim=1) - 1

        batch_indices = torch.arange(
            response_mask.size(0),
            device=self.device,
        )

        token_rewards[
            batch_indices,
            last_indices,
        ] += terminal_rewards

        # Generalized Advantage Estimation.
        advantages = torch.zeros_like(old_values)

        next_advantage = torch.zeros(
            old_values.size(0),
            device=self.device,
        )

        next_value = torch.zeros_like(next_advantage)

        for timestep in reversed(range(old_values.size(1))):

            current_mask = response_mask[:, timestep]

            if timestep + 1 < old_values.size(1):
                next_mask = response_mask[:, timestep + 1]
            else:
                next_mask = torch.zeros_like(current_mask)

            delta = (
                token_rewards[:, timestep]
                + self.gamma * next_value * next_mask
                - old_values[:, timestep]
            )

            current_advantage = (
                delta
                + self.gamma
                * self.gae_lambda
                * next_advantage
                * next_mask
            )

            current_advantage *= current_mask

            advantages[:, timestep] = current_advantage

            next_advantage = current_advantage
            next_value = old_values[:, timestep]

        returns = advantages + old_values

        # Ignore padded response tokens.
        mask = response_mask.float()

        valid_advantages = advantages[mask.bool()]

        if valid_advantages.numel() > 1:
            advantages = (
                advantages - valid_advantages.mean()
            ) / (
                valid_advantages.std(unbiased=False) + 1e-8
            )

        advantages *= mask

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "response_ids": response_ids,
            "response_mask": response_mask,
            "old_log_probs": old_log_probs.detach(),
            "old_values": old_values.detach(),
            "reference_log_probs": reference_log_probs.detach(),
            "advantages": advantages.detach(),
            "returns": returns.detach(),
            "terminal_rewards": terminal_rewards.detach(),
            "prompt_width": torch.tensor(
                prompt_width,
                device=self.device,
            ),
        }

    def _compute_ppo_loss(
        self,
        new_log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        new_values: torch.Tensor,
        old_values: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        response_mask: torch.Tensor,
        logits: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:

        mask = response_mask.float()

        # PPO probability ratio.
        ratio = torch.exp(
            new_log_probs - old_log_probs
        )

        unclipped_objective = ratio * advantages

        clipped_ratio = torch.clamp(
            ratio,
            1.0 - self.clip_range,
            1.0 + self.clip_range,
        )

        clipped_objective = clipped_ratio * advantages

        policy_loss = -(
            torch.minimum(
                unclipped_objective,
                clipped_objective,
            ) * mask
        ).sum() / mask.sum().clamp_min(1.0)

        # Clipped value function loss.
        clipped_values = old_values + torch.clamp(
            new_values - old_values,
            -self.value_clip_range,
            self.value_clip_range,
        )

        value_loss_unclipped = (
            new_values - returns
        ).pow(2)

        value_loss_clipped = (
            clipped_values - returns
        ).pow(2)

        value_loss = 0.5 * (
            torch.maximum(
                value_loss_unclipped,
                value_loss_clipped,
            ) * mask
        ).sum() / mask.sum().clamp_min(1.0)

        # Entropy regularization.
        probabilities = F.softmax(
            logits.float(),
            dim=-1,
        )

        log_probabilities = F.log_softmax(
            logits.float(),
            dim=-1,
        )

        entropy = -(
            probabilities * log_probabilities
        ).sum(dim=-1)

        entropy = (
            entropy * mask
        ).sum() / mask.sum().clamp_min(1.0)

        total_loss = (
            policy_loss
            + self.value_loss_coefficient * value_loss
            - self.entropy_coefficient * entropy
        )

        return {
            "total_loss": total_loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "ratio": (
                ratio * mask
            ).sum() / mask.sum().clamp_min(1.0),
        }

    def _ppo_update(
        self,
        rollout: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:

        self.policy_model.train()
        self.value_head.train()

        batch_size = rollout["input_ids"].size(0)

        prompt_width = int(rollout["prompt_width"].item())

        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "total_loss": 0.0,
            "entropy": 0.0,
            "mean_ratio": 0.0,
            "gradient_norm": 0.0,
        }

        update_count = 0

        for _ in range(self.ppo_epochs):

            indices = torch.randperm(
                batch_size,
                device=self.device,
            )

            for start in range(
                0,
                batch_size,
                self.mini_batch_size,
            ):

                batch_indices = indices[
                    start:start + self.mini_batch_size
                ]

                batch = {
                    key: value[batch_indices]
                    for key, value in rollout.items()
                    if key != "prompt_width"
                }

                self.optimizer.zero_grad(set_to_none=True)

                outputs = self._get_policy_outputs(
                    batch["input_ids"],
                    batch["attention_mask"],
                    prompt_width,
                )

                new_log_probs = self._get_token_log_probs(
                    outputs["logits"],
                    batch["response_ids"],
                )

                losses = self._compute_ppo_loss(
                    new_log_probs=new_log_probs,
                    old_log_probs=batch["old_log_probs"],
                    new_values=outputs["values"],
                    old_values=batch["old_values"],
                    advantages=batch["advantages"],
                    returns=batch["returns"],
                    response_mask=batch["response_mask"],
                    logits=outputs["logits"],
                )

                if not torch.isfinite(losses["total_loss"]):
                    raise RuntimeError("Non-finite PPO loss.")

                losses["total_loss"].backward()

                gradient_norm = nn.utils.clip_grad_norm_(
                    list(self.policy_model.parameters())
                    + list(self.value_head.parameters()),
                    max_norm=self.max_grad_norm,
                )

                self.optimizer.step()

                metrics["policy_loss"] += losses["policy_loss"].item()
                metrics["value_loss"] += losses["value_loss"].item()
                metrics["total_loss"] += losses["total_loss"].item()
                metrics["entropy"] += losses["entropy"].item()
                metrics["mean_ratio"] += losses["ratio"].item()
                metrics["gradient_norm"] += float(gradient_norm)

                update_count += 1

        if update_count == 0:
            raise RuntimeError("No PPO updates were performed.")

        return {
            key: value / update_count
            for key, value in metrics.items()
        }

    def train_step(
        self,
        prompts: List[str],
    ) -> Dict[str, float]:

        if not prompts:
            raise ValueError("Prompt batch cannot be empty.")

        rollout = self._collect_rollouts(prompts)

        response_mask = rollout["response_mask"].float()

        sampled_kl = (
            (
                rollout["old_log_probs"]
                - rollout["reference_log_probs"]
            ) * response_mask
        ).sum() / response_mask.sum().clamp_min(1.0)

        # The sampled KL estimate can be negative for an individual batch.
        # Clamp it before passing it to the adaptive controller.
        measured_kl = max(0.0, sampled_kl.item())

        update_metrics = self._ppo_update(rollout)

        self.kl_controller.update(
            measured_kl=measured_kl,
            n_steps=len(prompts),
        )

        metrics = {
            **update_metrics,
            "mean_reward": rollout["terminal_rewards"].mean().item(),
            "measured_kl": measured_kl,
            "kl_coefficient": self.kl_controller.value(),
            "mean_response_length": (
                response_mask.sum(dim=1).float().mean().item()
            ),
        }

        self.training_history.append(metrics.copy())

        return metrics

    def train(
        self,
        prompts: List[str],
        batch_size: int = 2,
        shuffle: bool = True,
    ) -> List[Dict[str, float]]:

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if not prompts:
            raise ValueError("Training prompts cannot be empty.")

        epoch_metrics = []

        for start in range(0, len(prompts), batch_size):

            batch = prompts[start:start + batch_size]

            if shuffle:
                # Shuffle records within each batch.
                order = torch.randperm(len(batch)).tolist()
                batch = [batch[index] for index in order]

            metrics = self.train_step(batch)

            epoch_metrics.append(metrics)

        return epoch_metrics

    def save_checkpoint(
        self,
        checkpoint_path: str,
        step: int = 0,
    ) -> None:

        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "step": step,
                "policy_model_state_dict": (
                    self.policy_model.state_dict()
                ),
                "value_head_state_dict": (
                    self.value_head.state_dict()
                ),
                "optimizer_state_dict": (
                    self.optimizer.state_dict()
                ),
                "kl_coefficient": (
                    self.kl_controller.value()
                ),
                "training_history": self.training_history,
            },
            path,
        )
