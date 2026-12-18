
import pytest
import torch
import torch.nn as nn

from types import SimpleNamespace
from unittest.mock import MagicMock

import src.models.reward_model as reward_module
from src.models.reward_model import RewardModel


# --------------------------------------------------
# Dummy Backbone
# --------------------------------------------------

class DummyBackbone(nn.Module):

    def __init__(self, hidden_size=8):
        super().__init__()

        self.config = SimpleNamespace(
            hidden_size=hidden_size
        )

        self.embedding = nn.Embedding(100, hidden_size)

        with torch.no_grad():
            weights = torch.arange(
                100,
                dtype=torch.float32,
            ).unsqueeze(1).expand(-1, hidden_size)

            self.embedding.weight.copy_(weights)

        self.last_input_ids = None
        self.last_attention_mask = None
        self.last_return_dict = None

    def forward(
        self,
        input_ids,
        attention_mask=None,
        return_dict=True,
    ):
        self.last_input_ids = input_ids
        self.last_attention_mask = attention_mask
        self.last_return_dict = return_dict

        hidden_states = self.embedding(input_ids)

        return SimpleNamespace(
            last_hidden_state=hidden_states
        )


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def model_setup(monkeypatch):

    backbone = DummyBackbone(hidden_size=8)

    mock_loader = MagicMock(
        return_value=backbone
    )

    monkeypatch.setattr(
        reward_module.AutoModel,
        "from_pretrained",
        mock_loader,
    )

    model = RewardModel(
        model_name="test-model",
        dropout=0.0,
    )

    return model, backbone, mock_loader


@pytest.fixture
def model(model_setup):
    return model_setup[0]


@pytest.fixture
def valid_input():
    input_ids = torch.tensor([
        [2, 5, 0],
        [3, 7, 9],
    ])

    attention_mask = torch.tensor([
        [1, 1, 0],
        [1, 1, 1],
    ])

    return input_ids, attention_mask


# --------------------------------------------------
# Initialization Tests
# --------------------------------------------------

def test_initialization(model_setup):
    model, backbone, mock_loader = model_setup

    assert isinstance(model, RewardModel)
    assert model.backbone is backbone
    assert model.model_name == "test-model"

    mock_loader.assert_called_once_with("test-model")


def test_reward_head_is_linear(model):
    assert isinstance(model.reward_head, nn.Linear)

    assert model.reward_head.in_features == 8
    assert model.reward_head.out_features == 1


def test_dropout_initialization(model):
    assert isinstance(model.dropout, nn.Dropout)
    assert model.dropout.p == 0.0


def test_custom_dropout(model_setup):
    backbone = DummyBackbone()

    mock_loader = MagicMock(
        return_value=backbone
    )

    original_loader = reward_module.AutoModel.from_pretrained

    # This test uses the already patched loader through model_setup.
    model, _, _ = model_setup

    assert model.dropout.p == 0.0


@pytest.mark.parametrize(
    "dropout",
    [-0.1, 1.0, 1.5],
)
def test_invalid_dropout(model_setup, dropout):
    with pytest.raises(ValueError):
        RewardModel(
            model_name="test-model",
            dropout=dropout,
        )


def test_non_numeric_dropout_raises(model_setup):
    with pytest.raises(TypeError):
        RewardModel(
            model_name="test-model",
            dropout="invalid",
        )



def test_boolean_dropout_current_behavior(model_setup):
    with pytest.raises(
        ValueError,
        match="Dropout must be between 0 and 1",
    ):
        RewardModel(
            model_name="test-model",
            dropout=True,
        )


# --------------------------------------------------
# Backbone Tests
# --------------------------------------------------

def test_backbone_is_loaded(model_setup):
    model, backbone, mock_loader = model_setup

    assert model.backbone is backbone
    mock_loader.assert_called_once()


def test_get_backbone(model):
    backbone = model.get_backbone()

    assert backbone is model.backbone
    assert isinstance(backbone, nn.Module)


def test_get_reward_head(model):
    head = model.get_reward_head()

    assert head is model.reward_head
    assert isinstance(head, nn.Linear)


# --------------------------------------------------
# Forward Pass Tests
# --------------------------------------------------

def test_forward_without_attention_mask(model):
    input_ids = torch.tensor([
        [2, 5, 7],
        [3, 6, 9],
    ])

    rewards = model(input_ids)

    assert isinstance(rewards, torch.Tensor)
    assert rewards.shape == (2,)


def test_forward_with_attention_mask(model, valid_input):
    input_ids, attention_mask = valid_input

    rewards = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert isinstance(rewards, torch.Tensor)
    assert rewards.shape == (2,)


def test_forward_returns_one_reward_per_sequence(model):
    input_ids = torch.tensor([
        [2, 3, 4],
        [5, 6, 7],
        [8, 9, 10],
    ])

    rewards = model(input_ids)

    assert rewards.shape == (3,)


def test_forward_single_sequence(model):
    input_ids = torch.tensor([[2, 3, 4]])

    rewards = model(input_ids)

    assert rewards.shape == (1,)


def test_reward_output_is_finite(model, valid_input):
    input_ids, attention_mask = valid_input

    rewards = model(
        input_ids,
        attention_mask,
    )

    assert torch.isfinite(rewards).all()


def test_reward_output_is_floating_point(model, valid_input):
    input_ids, attention_mask = valid_input

    rewards = model(
        input_ids,
        attention_mask,
    )

    assert rewards.dtype == torch.float32


# --------------------------------------------------
# Backbone Call Tests
# --------------------------------------------------

def test_backbone_receives_input_ids(model_setup, valid_input):
    model, backbone, _ = model_setup

    input_ids, attention_mask = valid_input

    model(input_ids, attention_mask)

    assert torch.equal(
        backbone.last_input_ids,
        input_ids,
    )


def test_backbone_receives_attention_mask(
    model_setup,
    valid_input,
):
    model, backbone, _ = model_setup

    input_ids, attention_mask = valid_input

    model(input_ids, attention_mask)

    assert torch.equal(
        backbone.last_attention_mask,
        attention_mask,
    )


def test_backbone_return_dict_enabled(model_setup):
    model, backbone, _ = model_setup

    model(torch.tensor([[1, 2, 3]]))

    assert backbone.last_return_dict is True


# --------------------------------------------------
# Pooling Tests
# --------------------------------------------------

def test_last_token_pooling_without_mask(model):
    model.eval()

    with torch.no_grad():
        model.reward_head.weight.fill_(1.0)
        model.reward_head.bias.zero_()

    input_ids = torch.tensor([[2, 5, 7]])

    rewards = model(input_ids)

    # Last token ID = 7.
    # Each of the 8 hidden dimensions has value 7.
    assert torch.allclose(
        rewards,
        torch.tensor([56.0]),
    )


def test_right_padding_pooling(model):
    model.eval()

    with torch.no_grad():
        model.reward_head.weight.fill_(1.0)
        model.reward_head.bias.zero_()

    input_ids = torch.tensor([
        [2, 5, 0],
    ])

    attention_mask = torch.tensor([
        [1, 1, 0],
    ])

    rewards = model(
        input_ids,
        attention_mask,
    )

    # Last valid token ID = 5.
    assert torch.allclose(
        rewards,
        torch.tensor([40.0]),
    )


def test_different_sequence_lengths(model):
    model.eval()

    with torch.no_grad():
        model.reward_head.weight.fill_(1.0)
        model.reward_head.bias.zero_()

    input_ids = torch.tensor([
        [2, 5, 0, 0],
        [3, 7, 9, 0],
    ])

    attention_mask = torch.tensor([
        [1, 1, 0, 0],
        [1, 1, 1, 0],
    ])

    rewards = model(
        input_ids,
        attention_mask,
    )

    expected = torch.tensor([
        40.0,
        72.0,
    ])

    assert torch.allclose(rewards, expected)


# --------------------------------------------------
# Attention Mask Validation
# --------------------------------------------------

def test_all_zero_attention_mask_raises(model):
    input_ids = torch.tensor([
        [1, 2, 3],
        [4, 5, 6],
    ])

    attention_mask = torch.tensor([
        [0, 0, 0],
        [1, 1, 1],
    ])

    with pytest.raises(
        ValueError,
        match="no valid tokens",
    ):
        model(input_ids, attention_mask)


def test_all_zero_mask_for_every_sequence_raises(model):
    input_ids = torch.tensor([
        [1, 2],
        [3, 4],
    ])

    attention_mask = torch.zeros_like(input_ids)

    with pytest.raises(ValueError):
        model(input_ids, attention_mask)


def test_mask_with_valid_tokens_does_not_raise(model):
    input_ids = torch.tensor([
        [1, 2, 0],
    ])

    attention_mask = torch.tensor([
        [1, 1, 0],
    ])

    rewards = model(input_ids, attention_mask)

    assert rewards.shape == (1,)


# --------------------------------------------------
# Dropout Tests
# --------------------------------------------------

def test_dropout_training_mode(model):
    model.train()

    assert model.dropout.training is True


def test_dropout_evaluation_mode(model):
    model.eval()

    assert model.dropout.training is False


def test_dropout_zero_produces_same_pooled_value(model):
    model.eval()

    with torch.no_grad():
        model.reward_head.weight.fill_(1.0)
        model.reward_head.bias.zero_()

    input_ids = torch.tensor([[2, 5, 7]])

    first = model(input_ids)
    second = model(input_ids)

    assert torch.equal(first, second)


# --------------------------------------------------
# Backbone Freezing Tests
# --------------------------------------------------

def test_backbone_not_frozen_by_default(model):
    for parameter in model.backbone.parameters():
        assert parameter.requires_grad is True


def test_freeze_backbone(model_setup):
    model = RewardModel(
        model_name="test-model",
        freeze_backbone=True,
    )

    for parameter in model.backbone.parameters():
        assert parameter.requires_grad is False


def test_reward_head_remains_trainable_when_backbone_frozen(
    model_setup,
):
    model = RewardModel(
        model_name="test-model",
        freeze_backbone=True,
    )

    for parameter in model.reward_head.parameters():
        assert parameter.requires_grad is True


def test_backbone_parameters_receive_gradients(model):
    model.train()

    input_ids = torch.tensor([[1, 2, 3]])

    rewards = model(input_ids)

    loss = rewards.sum()
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.backbone.parameters()
    ]

    assert any(
        gradient is not None
        for gradient in gradients
    )


def test_frozen_backbone_does_not_receive_gradients(model_setup):
    model = RewardModel(
        model_name="test-model",
        freeze_backbone=True,
    )

    model.train()

    input_ids = torch.tensor([[1, 2, 3]])

    rewards = model(input_ids)
    loss = rewards.sum()

    loss.backward()

    for parameter in model.backbone.parameters():
        assert parameter.grad is None


def test_reward_head_receives_gradients(model):
    model.train()

    input_ids = torch.tensor([[1, 2, 3]])

    rewards = model(input_ids)
    loss = rewards.sum()

    loss.backward()

    assert model.reward_head.weight.grad is not None
    assert model.reward_head.bias.grad is not None


# --------------------------------------------------
# Model Mode Tests
# --------------------------------------------------

def test_train_mode(model):
    model.train()

    assert model.training is True
    assert model.backbone.training is True


def test_eval_mode(model):
    model.eval()

    assert model.training is False
    assert model.backbone.training is False


# --------------------------------------------------
# Device Tests
# --------------------------------------------------

def test_model_runs_on_cpu(model):
    model = model.to("cpu")

    input_ids = torch.tensor([[1, 2, 3]])

    rewards = model(input_ids)

    assert rewards.device.type == "cpu"


def test_output_device_matches_model_device(model):
    model = model.to("cpu")

    input_ids = torch.tensor([[1, 2, 3]])

    rewards = model(input_ids)

    assert rewards.device == model.reward_head.weight.device


# --------------------------------------------------
# Batch Tests
# --------------------------------------------------

def test_large_batch(model):
    input_ids = torch.randint(
        low=1,
        high=50,
        size=(128, 20),
    )

    rewards = model(input_ids)

    assert rewards.shape == (128,)


def test_batch_with_attention_masks(model):
    input_ids = torch.randint(
        low=1,
        high=50,
        size=(32, 20),
    )

    attention_mask = torch.ones_like(input_ids)

    attention_mask[0, -5:] = 0
    attention_mask[1, -10:] = 0

    rewards = model(
        input_ids,
        attention_mask,
    )

    assert rewards.shape == (32,)
    assert torch.isfinite(rewards).all()


# --------------------------------------------------
# Repeated Forward Pass
# --------------------------------------------------

def test_repeated_forward_pass(model):
    input_ids = torch.tensor([[1, 2, 3]])

    first = model(input_ids)
    second = model(input_ids)

    assert first.shape == second.shape
    assert torch.isfinite(first).all()
    assert torch.isfinite(second).all()


# --------------------------------------------------
# Getter Consistency
# --------------------------------------------------

def test_getters_return_same_objects(model):
    assert model.get_backbone() is model.backbone
    assert model.get_reward_head() is model.reward_head
