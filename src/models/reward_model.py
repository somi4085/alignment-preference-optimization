
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel


class RewardModel(nn.Module):
    """
    Reward model using a pretrained Transformer backbone
    and a scalar reward head.
    """

    def __init__(
        self,
        model_name: str = "openai-community/gpt2",
        dropout: float = 0.1,
        freeze_backbone: bool = False,
    ) -> None:

        super().__init__()

        if not 0.0 <= dropout < 1.0:
            raise ValueError("Dropout must be between 0 and 1.")

        self.model_name = model_name

        self.backbone = AutoModel.from_pretrained(model_name)

        hidden_size = self.backbone.config.hidden_size

        self.dropout = nn.Dropout(dropout)

        self.reward_head = nn.Linear(
            hidden_size,
            1,
        )

        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate one scalar reward per input sequence.
        """

        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        hidden_states = outputs.last_hidden_state

        if attention_mask is not None:
            # Find the last non-padding token for each sequence.
            last_token_indices = attention_mask.sum(dim=1) - 1

            if torch.any(last_token_indices < 0):
                raise ValueError(
                    "Input contains a sequence with no valid tokens."
                )

            batch_indices = torch.arange(
                hidden_states.size(0),
                device=hidden_states.device,
            )

            pooled_output = hidden_states[
                batch_indices,
                last_token_indices,
            ]

        else:
            pooled_output = hidden_states[:, -1, :]

        pooled_output = self.dropout(pooled_output)

        rewards = self.reward_head(pooled_output)

        return rewards.squeeze(-1)

    def get_backbone(self) -> nn.Module:
        """Return pretrained Transformer backbone."""

        return self.backbone

    def get_reward_head(self) -> nn.Module:
        """Return reward prediction head."""

        return self.reward_head
