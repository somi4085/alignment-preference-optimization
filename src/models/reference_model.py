
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM


class ReferenceModel:
    """
    Loads and manages a frozen reference language model.

    The reference model provides baseline token probabilities
    for KL divergence calculation during RLHF training.
    """

    def __init__(
        self,
        model_name: str = "openai-community/gpt2",
        device: str = "cpu",
    ) -> None:

        self.model_name = model_name
        self.device = torch.device(device)

        self.model: Optional[nn.Module] = None

    def load_model(self) -> nn.Module:
        """
        Load the pretrained reference model and freeze
        all its parameters.
        """

        try:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name
            )

            model.to(self.device)

            # Freeze all model parameters.
            for parameter in model.parameters():
                parameter.requires_grad = False

            # Disable training behaviour such as dropout.
            model.eval()

            self.model = model

            return self.model

        except Exception as exc:
            raise RuntimeError(
                f"Failed to load reference model: {self.model_name}"
            ) from exc

    def get_model(self) -> nn.Module:
        """Return the loaded reference model."""

        if self.model is None:
            raise RuntimeError(
                "Reference model has not been loaded."
            )

        return self.model

    @torch.inference_mode()
    def get_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate reference-model logits.

        These logits are used to calculate reference
        token probabilities.
        """

        model = self.get_model()

        model.eval()

        input_ids = input_ids.to(self.device)

        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        return outputs.logits

    @torch.inference_mode()
    def get_log_probabilities(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Return log probabilities for every token.

        Output shape:
            [batch_size, sequence_length, vocabulary_size]
        """

        logits = self.get_logits(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        return torch.log_softmax(
            logits.float(),
            dim=-1,
        )

    def is_frozen(self) -> bool:
        """Check whether all model parameters are frozen."""

        model = self.get_model()

        return all(
            not parameter.requires_grad
            for parameter in model.parameters()
        )

    def get_device(self) -> torch.device:
        """Return the reference model device."""

        return self.device
