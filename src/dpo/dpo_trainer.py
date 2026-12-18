
# from pathlib import Path
# from typing import Any, Dict, List

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.optim import AdamW

# from src.dpo.dpo_loss import DPOLoss


# class DPOTrainer:
#     """
#     Direct Preference Optimization trainer.

#     Trains a policy model using chosen/rejected preference pairs
#     and a frozen reference model.

#     Expected records:
#     {
#         "prompt": "...",
#         "chosen": "...",
#         "rejected": "..."
#     }
#     """

#     def __init__(
#         self,
#         policy_model: nn.Module,
#         reference_model: nn.Module,
#         tokenizer: Any,
#         beta: float = 0.1,
#         learning_rate: float = 1e-5,
#         max_length: int = 512,
#         label_smoothing: float = 0.0,
#         loss_type: str = "sigmoid",
#         max_grad_norm: float = 1.0,
#         gradient_accumulation_steps: int = 1,
#     ) -> None:

#         if learning_rate <= 0:
#             raise ValueError("Learning rate must be positive.")

#         if max_length <= 0:
#             raise ValueError("max_length must be positive.")

#         if max_grad_norm <= 0:
#             raise ValueError("max_grad_norm must be positive.")

#         if gradient_accumulation_steps <= 0:
#             raise ValueError(
#                 "gradient_accumulation_steps must be positive."
#             )

#         if tokenizer.pad_token_id is None:
#             raise ValueError("Tokenizer must have a pad token.")

#         self.policy_model = policy_model
#         self.reference_model = reference_model
#         self.tokenizer = tokenizer

#         self.device = next(
#             self.policy_model.parameters()
#         ).device

#         self.max_length = max_length
#         self.max_grad_norm = max_grad_norm
#         self.gradient_accumulation_steps = (
#             gradient_accumulation_steps
#         )

#         self.dpo_loss = DPOLoss(
#             beta=beta,
#             label_smoothing=label_smoothing,
#             loss_type=loss_type,
#         )

#         # Freeze the reference model.
#         self.reference_model.eval()

#         for parameter in self.reference_model.parameters():
#             parameter.requires_grad = False

#         # Optimizer updates policy model only.
#         trainable_parameters = [
#             parameter
#             for parameter in self.policy_model.parameters()
#             if parameter.requires_grad
#         ]

#         if not trainable_parameters:
#             raise ValueError(
#                 "Policy model has no trainable parameters."
#             )

#         self.optimizer = AdamW(
#             trainable_parameters,
#             lr=learning_rate,
#         )

#         self.training_history: List[Dict[str, float]] = []

#         self.optimizer_steps = 0

#     def _validate_records(
#         self,
#         records: List[Dict[str, str]],
#     ) -> None:

#         if not records:
#             raise ValueError("Training batch cannot be empty.")

#         for index, record in enumerate(records):

#             if not isinstance(record, dict):
#                 raise TypeError(
#                     f"Record {index} must be a dictionary."
#                 )

#             for field in ("prompt", "chosen", "rejected"):

#                 if field not in record:
#                     raise ValueError(
#                         f"Missing field '{field}' in record {index}."
#                     )

#                 if not isinstance(record[field], str):
#                     raise TypeError(
#                         f"Field '{field}' must be a string."
#                     )

#                 if not record[field].strip():
#                     raise ValueError(
#                         f"Field '{field}' cannot be empty."
#                     )

#             if (
#                 record["chosen"].strip()
#                 == record["rejected"].strip()
#             ):
#                 raise ValueError(
#                     f"Chosen and rejected are identical in record {index}."
#                 )

#     def _tokenize_pair(
#         self,
#         prompts: List[str],
#         responses: List[str],
#     ) -> Dict[str, torch.Tensor]:
#         """
#         Tokenize prompt-response pairs.

#         Prompt tokens are masked out of the DPO loss.
#         Only response tokens contribute to sequence log probability.
#         """

#         original_padding_side = self.tokenizer.padding_side

#         try:
#             self.tokenizer.padding_side = "right"

#             combined_texts = [
#                 prompt + response
#                 for prompt, response in zip(prompts, responses)
#             ]

#             encoded = self.tokenizer(
#                 combined_texts,
#                 padding=True,
#                 truncation=True,
#                 max_length=self.max_length,
#                 return_tensors="pt",
#                 add_special_tokens=True,
#             )

#             # Tokenize prompts separately to find response boundaries.
#             prompt_encoded = self.tokenizer(
#                 prompts,
#                 padding=False,
#                 truncation=True,
#                 max_length=self.max_length,
#                 add_special_tokens=True,
#             )

#         finally:
#             self.tokenizer.padding_side = original_padding_side

#         input_ids = encoded["input_ids"]
#         attention_mask = encoded["attention_mask"]

#         labels = input_ids.clone()

#         for index, prompt_ids in enumerate(
#             prompt_encoded["input_ids"]
#         ):

#             prompt_length = len(prompt_ids)

#             sequence_length = int(
#                 attention_mask[index].sum().item()
#             )

#             # Exclude prompt tokens and padding tokens.
#             labels[index, :prompt_length] = -100
#             labels[index, sequence_length:] = -100

#         # Move tensors to model device.
#         result = {
#             "input_ids": input_ids.to(self.device),
#             "attention_mask": attention_mask.to(self.device),
#             "labels": labels.to(self.device),
#         }

#         response_token_counts = (
#             result["labels"] != -100
#         ).sum(dim=1)

#         if torch.any(response_token_counts == 0):
#             raise ValueError(
#                 "At least one sequence has no valid response tokens. "
#                 "Increase max_length or inspect the input records."
#             )

#         return result

#     def _get_sequence_logps(
#         self,
#         model: nn.Module,
#         batch: Dict[str, torch.Tensor],
#     ) -> torch.Tensor:
#         """
#         Calculate summed response-token log probabilities.

#         Causal LM logits at position t-1 predict token t.
#         Prompt and padding tokens are excluded.
#         """

#         outputs = model(
#             input_ids=batch["input_ids"],
#             attention_mask=batch["attention_mask"],
#             return_dict=True,
#         )

#         logits = outputs.logits[:, :-1, :].float()

#         labels = batch["labels"][:, 1:]

#         valid_mask = labels != -100

#         safe_labels = labels.masked_fill(
#             ~valid_mask,
#             0,
#         )

#         token_log_probs = F.log_softmax(
#             logits,
#             dim=-1,
#         )

#         selected_log_probs = token_log_probs.gather(
#             dim=-1,
#             index=safe_labels.unsqueeze(-1),
#         ).squeeze(-1)

#         selected_log_probs = selected_log_probs.masked_fill(
#             ~valid_mask,
#             0.0,
#         )

#         # Sum, not mean: standard sequence-level DPO log probability.
#         sequence_logps = selected_log_probs.sum(dim=-1)

#         return sequence_logps

#     def compute_batch_logps(
#         self,
#         records: List[Dict[str, str]],
#     ) -> Dict[str, torch.Tensor]:
#         """
#         Calculate chosen/rejected log probabilities
#         for policy and reference models.
#         """

#         self._validate_records(records)

#         prompts = [
#             record["prompt"]
#             for record in records
#         ]

#         chosen_responses = [
#             record["chosen"]
#             for record in records
#         ]

#         rejected_responses = [
#             record["rejected"]
#             for record in records
#         ]

#         chosen_batch = self._tokenize_pair(
#             prompts,
#             chosen_responses,
#         )

#         rejected_batch = self._tokenize_pair(
#             prompts,
#             rejected_responses,
#         )

#         # Policy model: gradients enabled.
#         self.policy_model.train()

#         policy_chosen_logps = self._get_sequence_logps(
#             self.policy_model,
#             chosen_batch,
#         )

#         policy_rejected_logps = self._get_sequence_logps(
#             self.policy_model,
#             rejected_batch,
#         )

#         # Reference model: no gradients.
#         self.reference_model.eval()

#         with torch.no_grad():

#             reference_chosen_logps = self._get_sequence_logps(
#                 self.reference_model,
#                 chosen_batch,
#             )

#             reference_rejected_logps = self._get_sequence_logps(
#                 self.reference_model,
#                 rejected_batch,
#             )

#         return {
#             "policy_chosen_logps": policy_chosen_logps,
#             "policy_rejected_logps": policy_rejected_logps,
#             "reference_chosen_logps": reference_chosen_logps,
#             "reference_rejected_logps": reference_rejected_logps,
#         }

    
#     def train_step(
#         self,
#         records: List[Dict[str, str]],
#         loss_scale: float = 1.0,
#         zero_grad: bool = True,
#         optimizer_step: bool = True,
#     ) -> Dict[str, float]:
#         """
#         Perform one DPO training micro-batch.

#         Supports gradient accumulation through:
#         - loss_scale
#         - zero_grad
#         - optimizer_step
#         """

#         if not isinstance(loss_scale, (int, float)):
#             raise TypeError("loss_scale must be numeric.")

#         if not torch.isfinite(torch.tensor(float(loss_scale))):
#             raise ValueError("loss_scale must be finite.")

#         if loss_scale <= 0:
#             raise ValueError("loss_scale must be positive.")

#         if not isinstance(zero_grad, bool):
#             raise TypeError("zero_grad must be a boolean.")

#         if not isinstance(optimizer_step, bool):
#             raise TypeError("optimizer_step must be a boolean.")

#         logps = self.compute_batch_logps(records)

#         loss_results = self.dpo_loss(
#             policy_chosen_logps=logps["policy_chosen_logps"],
#             policy_rejected_logps=logps["policy_rejected_logps"],
#             reference_chosen_logps=logps["reference_chosen_logps"],
#             reference_rejected_logps=logps["reference_rejected_logps"],
#         )

#         loss = loss_results["loss"]

#         if not torch.isfinite(loss):
#             self.optimizer.zero_grad(set_to_none=True)
#             raise RuntimeError("Non-finite DPO loss.")

#         if zero_grad:
#             self.optimizer.zero_grad(set_to_none=True)

#         scaled_loss = loss * loss_scale
#         scaled_loss.backward()

#         gradient_norm = 0.0

#         if optimizer_step:

#             gradient_norm = nn.utils.clip_grad_norm_(
#                 self.policy_model.parameters(),
#                 max_norm=self.max_grad_norm,
#             )

#             if not torch.isfinite(gradient_norm):
#                 self.optimizer.zero_grad(set_to_none=True)
#                 raise RuntimeError("Non-finite gradient norm.")

#             self.optimizer.step()

#             self.optimizer_steps += 1

#         metrics = {
#             "loss": loss.item(),
#             "preference_accuracy": (
#                 loss_results["preference_accuracy"].item()
#             ),
#             "mean_chosen_reward": (
#                 loss_results["chosen_rewards"].mean().item()
#             ),
#             "mean_rejected_reward": (
#                 loss_results["rejected_rewards"].mean().item()
#             ),
#             "mean_reward_margin": (
#                 loss_results["reward_margin"].mean().item()
#             ),
#             "gradient_norm": float(gradient_norm),
#         }

#         return metrics


    
#     def train_epoch(
#         self,
#         dataset: Any,
#         batch_size: int = 4,
#         shuffle: bool = True,
#     ) -> Dict[str, float]:
#         """
#         Train over a complete dataset for one epoch.

#         Supports gradient accumulation across micro-batches.
#         """

#         if not isinstance(batch_size, int) or isinstance(batch_size, bool):
#             raise TypeError("batch_size must be an integer.")

#         if batch_size <= 0:
#             raise ValueError("batch_size must be positive.")

#         dataset_size = len(dataset)

#         if dataset_size == 0:
#             raise ValueError("Training dataset cannot be empty.")

#         if shuffle:
#             indices = torch.randperm(dataset_size).tolist()
#         else:
#             indices = list(range(dataset_size))

#         # Prepare all micro-batches.
#         batches = [
#             [
#                 dataset[index]
#                 for index in indices[start:start + batch_size]
#             ]
#             for start in range(0, dataset_size, batch_size)
#         ]

#         epoch_metrics = {
#             "loss": 0.0,
#             "preference_accuracy": 0.0,
#             "mean_chosen_reward": 0.0,
#             "mean_rejected_reward": 0.0,
#             "mean_reward_margin": 0.0,
#             "gradient_norm": 0.0,
#         }

#         total_records = 0

#         accumulation_steps = self.gradient_accumulation_steps

#         # Process batches in accumulation groups.
#         for group_start in range(
#             0,
#             len(batches),
#             accumulation_steps,
#         ):

#             group = batches[
#                 group_start:group_start + accumulation_steps
#             ]

#             group_records = sum(
#                 len(batch)
#                 for batch in group
#             )

#             for position, batch in enumerate(group):

#                 is_first = position == 0
#                 is_last = position == len(group) - 1

#                 # Weight each micro-batch by its share
#                 # of records in the effective batch.
#                 loss_scale = len(batch) / group_records

#                 metrics = self.train_step(
#                     records=batch,
#                     loss_scale=loss_scale,
#                     zero_grad=is_first,
#                     optimizer_step=is_last,
#                 )

#                 current_batch_size = len(batch)

#                 for key in epoch_metrics:
#                     epoch_metrics[key] += (
#                         metrics[key] * current_batch_size
#                     )

#                 total_records += current_batch_size

#         epoch_metrics = {
#             key: value / total_records
#             for key, value in epoch_metrics.items()
#         }

#         self.training_history.append(
#             epoch_metrics.copy()
#         )

#         return epoch_metrics


#     def save_checkpoint(
#         self,
#         checkpoint_path: str,
#         epoch: int = 0,
#     ) -> None:
#         """
#         Save policy model and optimizer checkpoint.
#         """

#         path = Path(checkpoint_path)
#         path.parent.mkdir(
#             parents=True,
#             exist_ok=True,
#         )

#         torch.save(
#             {
#                 "epoch": epoch,
#                 "optimizer_steps": self.optimizer_steps,
#                 "policy_model_state_dict": (
#                     self.policy_model.state_dict()
#                 ),
#                 "optimizer_state_dict": (
#                     self.optimizer.state_dict()
#                 ),
#                 "training_history": self.training_history,
#             },
#             path,
#         )


# optimized code


from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

from src.dpo.dpo_loss import DPOLoss


class DPOTrainer:
    """
    Direct Preference Optimization trainer.

    Uses joint chosen/rejected batching to reduce
    separate model forward calls.

    Expected records:
    {
        "prompt": "...",
        "chosen": "...",
        "rejected": "..."
    }
    """

    def __init__(
        self,
        policy_model: nn.Module,
        reference_model: nn.Module,
        tokenizer: Any,
        beta: float = 0.1,
        learning_rate: float = 1e-5,
        max_length: int = 512,
        label_smoothing: float = 0.0,
        loss_type: str = "sigmoid",
        max_grad_norm: float = 1.0,
        gradient_accumulation_steps: int = 1,
    ) -> None:

        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive.")

        if gradient_accumulation_steps <= 0:
            raise ValueError(
                "gradient_accumulation_steps must be positive."
            )

        if tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must have a pad token.")

        self.policy_model = policy_model
        self.reference_model = reference_model
        self.tokenizer = tokenizer

        self.device = next(
            self.policy_model.parameters()
        ).device

        self.max_length = max_length
        self.max_grad_norm = max_grad_norm

        self.gradient_accumulation_steps = (
            gradient_accumulation_steps
        )

        self.dpo_loss = DPOLoss(
            beta=beta,
            label_smoothing=label_smoothing,
            loss_type=loss_type,
        )

        self.reference_model.eval()

        for parameter in self.reference_model.parameters():
            parameter.requires_grad = False

        trainable_parameters = [
            parameter
            for parameter in self.policy_model.parameters()
            if parameter.requires_grad
        ]

        if not trainable_parameters:
            raise ValueError(
                "Policy model has no trainable parameters."
            )

        self.optimizer = AdamW(
            trainable_parameters,
            lr=learning_rate,
        )

        self.training_history: List[Dict[str, float]] = []
        self.optimizer_steps = 0

    def _validate_records(
        self,
        records: List[Dict[str, str]],
    ) -> None:

        if not records:
            raise ValueError("Training batch cannot be empty.")

        for index, record in enumerate(records):

            if not isinstance(record, dict):
                raise TypeError(
                    f"Record {index} must be a dictionary."
                )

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

            if (
                record["chosen"].strip()
                == record["rejected"].strip()
            ):
                raise ValueError(
                    f"Chosen and rejected are identical "
                    f"in record {index}."
                )

    
    def _tokenize_pair(
        self,
        prompts: List[str],
        responses: List[str],
    ) -> Dict[str, torch.Tensor]:
        """
        Tokenize prompt-response pairs and mask prompt/padding tokens.

        Uses character offsets to identify response tokens accurately.
        """

        if len(prompts) != len(responses):
            raise ValueError(
                "Prompts and responses must have equal lengths."
            )

        if not prompts:
            raise ValueError("Empty batch is not allowed.")

        original_padding_side = self.tokenizer.padding_side

        try:
            self.tokenizer.padding_side = "right"

            combined_texts = [
                prompt + response
                for prompt, response in zip(prompts, responses)
            ]

            encoded = self.tokenizer(
                combined_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
                return_offsets_mapping=True,
                add_special_tokens=True,
            )

            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            offset_mapping = encoded["offset_mapping"]

            labels = input_ids.clone()

            for index, (prompt, response) in enumerate(
                zip(prompts, responses)
            ):
                prompt_boundary = len(prompt)

                sequence_length = int(
                    attention_mask[index].sum().item()
                )

                offsets = offset_mapping[index]

                response_token_mask = torch.zeros(
                    input_ids.shape[1],
                    dtype=torch.bool,
                )

                for token_index in range(sequence_length):
                    token_start = int(offsets[token_index][0])
                    token_end = int(offsets[token_index][1])

                    # Ignore special tokens and prompt tokens.
                    if token_start == token_end:
                        continue

                    if token_end > prompt_boundary:
                        response_token_mask[token_index] = True

                labels[index, ~response_token_mask] = -100

            result = {
                "input_ids": input_ids.to(self.device),
                "attention_mask": attention_mask.to(self.device),
                "labels": labels.to(self.device),
            }

            response_token_counts = (
                result["labels"] != -100
            ).sum(dim=1)

            if torch.any(response_token_counts == 0):
                raise ValueError(
                    "At least one sequence has no valid response tokens. "
                    "Increase max_length or inspect the input records."
                )

            return result

        finally:
            self.tokenizer.padding_side = original_padding_side


    def _get_sequence_logps(
        self,
        model: nn.Module,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Calculate summed response-token log probabilities.
        """

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            return_dict=True,
        )

        logits = outputs.logits[:, :-1, :].float()
        labels = batch["labels"][:, 1:]

        valid_mask = labels != -100

        safe_labels = labels.masked_fill(
            ~valid_mask,
            0,
        )

        token_log_probs = F.log_softmax(
            logits,
            dim=-1,
        )

        selected_log_probs = token_log_probs.gather(
            dim=-1,
            index=safe_labels.unsqueeze(-1),
        ).squeeze(-1)

        selected_log_probs = selected_log_probs.masked_fill(
            ~valid_mask,
            0.0,
        )

        return selected_log_probs.sum(dim=-1)

    def compute_batch_logps(
        self,
        records: List[Dict[str, str]],
    ) -> Dict[str, torch.Tensor]:
        """
        Calculate chosen/rejected log probabilities.

        Optimization:
        Chosen and rejected sequences are concatenated
        into one batch for tokenization and model forward passes.
        """

        self._validate_records(records)

        prompts = [
            record["prompt"]
            for record in records
        ]

        chosen_responses = [
            record["chosen"]
            for record in records
        ]

        rejected_responses = [
            record["rejected"]
            for record in records
        ]

        batch_size = len(records)

        # Joint batching: chosen first, rejected second.
        combined_prompts = prompts + prompts

        combined_responses = (
            chosen_responses + rejected_responses
        )

        combined_batch = self._tokenize_pair(
            combined_prompts,
            combined_responses,
        )

        # Policy model: one forward pass with gradients.
        self.policy_model.train()

        policy_combined_logps = self._get_sequence_logps(
            self.policy_model,
            combined_batch,
        )

        policy_chosen_logps = (
            policy_combined_logps[:batch_size]
        )

        policy_rejected_logps = (
            policy_combined_logps[batch_size:]
        )

        # Reference model: one forward pass without gradients.
        self.reference_model.eval()

        with torch.no_grad():

            reference_combined_logps = self._get_sequence_logps(
                self.reference_model,
                combined_batch,
            )

        reference_chosen_logps = (
            reference_combined_logps[:batch_size]
        )

        reference_rejected_logps = (
            reference_combined_logps[batch_size:]
        )

        return {
            "policy_chosen_logps": policy_chosen_logps,
            "policy_rejected_logps": policy_rejected_logps,
            "reference_chosen_logps": reference_chosen_logps,
            "reference_rejected_logps": reference_rejected_logps,
        }

    def train_step(
        self,
        records: List[Dict[str, str]],
        loss_scale: float = 1.0,
        zero_grad: bool = True,
        optimizer_step: bool = True,
    ) -> Dict[str, float]:

        if not isinstance(loss_scale, (int, float)):
            raise TypeError("loss_scale must be numeric.")

        if not torch.isfinite(torch.tensor(float(loss_scale))):
            raise ValueError("loss_scale must be finite.")

        if loss_scale <= 0:
            raise ValueError("loss_scale must be positive.")

        if not isinstance(zero_grad, bool):
            raise TypeError("zero_grad must be a boolean.")

        if not isinstance(optimizer_step, bool):
            raise TypeError("optimizer_step must be a boolean.")

        logps = self.compute_batch_logps(records)

        loss_results = self.dpo_loss(
            policy_chosen_logps=logps["policy_chosen_logps"],
            policy_rejected_logps=logps["policy_rejected_logps"],
            reference_chosen_logps=logps["reference_chosen_logps"],
            reference_rejected_logps=logps["reference_rejected_logps"],
        )

        loss = loss_results["loss"]

        if not torch.isfinite(loss):
            self.optimizer.zero_grad(set_to_none=True)
            raise RuntimeError("Non-finite DPO loss.")

        if zero_grad:
            self.optimizer.zero_grad(set_to_none=True)

        scaled_loss = loss * loss_scale
        scaled_loss.backward()

        gradient_norm = 0.0

        if optimizer_step:

            gradient_norm = nn.utils.clip_grad_norm_(
                self.policy_model.parameters(),
                max_norm=self.max_grad_norm,
            )

            if not torch.isfinite(gradient_norm):
                self.optimizer.zero_grad(set_to_none=True)
                raise RuntimeError("Non-finite gradient norm.")

            self.optimizer.step()
            self.optimizer_steps += 1

        return {
            "loss": loss.item(),
            "preference_accuracy": (
                loss_results["preference_accuracy"].item()
            ),
            "mean_chosen_reward": (
                loss_results["chosen_rewards"].mean().item()
            ),
            "mean_rejected_reward": (
                loss_results["rejected_rewards"].mean().item()
            ),
            "mean_reward_margin": (
                loss_results["reward_margin"].mean().item()
            ),
            "gradient_norm": float(gradient_norm),
        }

    def train_epoch(
        self,
        dataset: Any,
        batch_size: int = 4,
        shuffle: bool = True,
    ) -> Dict[str, float]:

        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError("batch_size must be an integer.")

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        dataset_size = len(dataset)

        if dataset_size == 0:
            raise ValueError("Training dataset cannot be empty.")

        if shuffle:
            indices = torch.randperm(dataset_size).tolist()
        else:
            indices = list(range(dataset_size))

        batches = [
            [
                dataset[index]
                for index in indices[start:start + batch_size]
            ]
            for start in range(0, dataset_size, batch_size)
        ]

        epoch_metrics = {
            "loss": 0.0,
            "preference_accuracy": 0.0,
            "mean_chosen_reward": 0.0,
            "mean_rejected_reward": 0.0,
            "mean_reward_margin": 0.0,
            "gradient_norm": 0.0,
        }

        total_records = 0
        accumulation_steps = self.gradient_accumulation_steps

        for group_start in range(
            0,
            len(batches),
            accumulation_steps,
        ):

            group = batches[
                group_start:group_start + accumulation_steps
            ]

            group_records = sum(
                len(batch)
                for batch in group
            )

            for position, batch in enumerate(group):

                is_first = position == 0
                is_last = position == len(group) - 1

                loss_scale = len(batch) / group_records

                metrics = self.train_step(
                    records=batch,
                    loss_scale=loss_scale,
                    zero_grad=is_first,
                    optimizer_step=is_last,
                )

                current_batch_size = len(batch)

                for key in epoch_metrics:
                    epoch_metrics[key] += (
                        metrics[key] * current_batch_size
                    )

                total_records += current_batch_size

        epoch_metrics = {
            key: value / total_records
            for key, value in epoch_metrics.items()
        }

        self.training_history.append(
            epoch_metrics.copy()
        )

        return epoch_metrics

    def save_checkpoint(
        self,
        checkpoint_path: str,
        epoch: int = 0,
    ) -> None:

        path = Path(checkpoint_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            {
                "epoch": epoch,
                "optimizer_steps": self.optimizer_steps,
                "policy_model_state_dict": (
                    self.policy_model.state_dict()
                ),
                "optimizer_state_dict": (
                    self.optimizer.state_dict()
                ),
                "training_history": self.training_history,
            },
            path,
        )
