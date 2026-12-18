
from typing import Any, Dict, List

import torch


class PreferenceDataCollator:
    """
    Converts preference records into padded PyTorch batches.

    Expected input:
    [
        {
            "prompt": "...",
            "chosen": "...",
            "rejected": "..."
        }
    ]
    """

    def __init__(
        self,
        tokenizer: Any,
        max_length: int = 512,
    ) -> None:

        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        if tokenizer.pad_token_id is None:
            raise ValueError(
                "Tokenizer must have a pad_token_id."
            )

        self.tokenizer = tokenizer
        self.max_length = max_length

    def _tokenize_batch(
        self,
        texts: List[str],
    ) -> Dict[str, torch.Tensor]:
        """Tokenize and pad a batch of texts."""

        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

    def __call__(
        self,
        batch: List[Dict[str, str]],
    ) -> Dict[str, torch.Tensor]:
        """Collate preference records into tensors."""

        if not batch:
            raise ValueError("Batch cannot be empty.")

        prompts = []
        chosen_responses = []
        rejected_responses = []

        for index, record in enumerate(batch):

            if not isinstance(record, dict):
                raise ValueError(
                    f"Record at index {index} must be a dictionary."
                )

            for field in ("prompt", "chosen", "rejected"):
                if field not in record:
                    raise ValueError(
                        f"Missing field '{field}' at index {index}."
                    )

                if not isinstance(record[field], str):
                    raise TypeError(
                        f"Field '{field}' must be a string."
                    )

                if not record[field].strip():
                    raise ValueError(
                        f"Field '{field}' cannot be empty."
                    )

            prompts.append(record["prompt"])
            chosen_responses.append(record["chosen"])
            rejected_responses.append(record["rejected"])

        prompt_batch = self._tokenize_batch(prompts)
        chosen_batch = self._tokenize_batch(chosen_responses)
        rejected_batch = self._tokenize_batch(rejected_responses)

        return {
            "prompt_input_ids": prompt_batch["input_ids"],
            "prompt_attention_mask": prompt_batch["attention_mask"],

            "chosen_input_ids": chosen_batch["input_ids"],
            "chosen_attention_mask": chosen_batch["attention_mask"],

            "rejected_input_ids": rejected_batch["input_ids"],
            "rejected_attention_mask": rejected_batch["attention_mask"],
        }
