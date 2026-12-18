
import pytest
import torch
import torch.nn as nn

from types import SimpleNamespace

import src.models.base_model as base_module
import src.models.reward_model as reward_module
import src.models.reference_model as reference_module

from src.models.base_model import BaseModel, GenerationError
from src.models.reward_model import RewardModel
from src.models.reference_model import ReferenceModel


# =========================================================
# MOCK MODEL CLASSES
# =========================================================

class FakeBackbone(nn.Module):

    def __init__(self):
        super().__init__()

        self.config = SimpleNamespace(
            hidden_size=8,
            vocab_size=32,
            model_type="fake_transformer",
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=64,
        )

        self.embedding = nn.Embedding(32, 8)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        return_dict=True,
    ):
        hidden_states = self.embedding(input_ids)

        return SimpleNamespace(
            last_hidden_state=hidden_states
        )


class FakeCausalLM(nn.Module):

    def __init__(self):
        super().__init__()

        self.config = SimpleNamespace(
            hidden_size=8,
            vocab_size=32,
            model_type="fake_gpt",
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=64,
        )

        self.embedding = nn.Embedding(32, 8)
        self.output_layer = nn.Linear(8, 32)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        return_dict=True,
    ):
        hidden_states = self.embedding(input_ids)
        logits = self.output_layer(hidden_states)

        return SimpleNamespace(logits=logits)

    def generate(
        self,
        input_ids,
        attention_mask=None,
        max_new_tokens=1,
        **kwargs,
    ):
        num_return_sequences = kwargs.get(
            "num_return_sequences", 1
        )

        # Simulate Hugging Face generation behavior:
        # repeat each input for the requested number of outputs.
        expanded_input_ids = input_ids.repeat_interleave(
            num_return_sequences,
            dim=0,
        )

        generated_token = torch.ones(
            (
                expanded_input_ids.shape[0],
                max_new_tokens,
            ),
            dtype=torch.long,
            device=input_ids.device,
        )

        return torch.cat(
            [expanded_input_ids, generated_token],
            dim=1,
        )


# =========================================================
# MOCK TOKENIZER
# =========================================================

class FakeTokenizer:

    def __init__(self):
        self.eos_token = "<EOS>"
        self._pad_token = None
        self._pad_token_id = None

    @property
    def pad_token(self):
        return self._pad_token

    @pad_token.setter
    def pad_token(self, value):
        self._pad_token = value

        # Mimic Hugging Face tokenizer behavior:
        # assigning EOS as PAD also assigns its token ID.
        if value == self.eos_token:
            self._pad_token_id = 0
        else:
            self._pad_token_id = None

    @property
    def pad_token_id(self):
        return self._pad_token_id

    def __call__(
        self,
        text,
        return_tensors="pt",
    ):
        return {
            "input_ids": torch.tensor(
                [[1, 2, 3]],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                [[1, 1, 1]],
                dtype=torch.long,
            ),
        }

    def batch_decode(
        self,
        output_ids,
        skip_special_tokens=True,
    ):
        return [
            "Generated response"
            for _ in range(output_ids.shape[0])
        ]


# =========================================================
# FIXTURE: MOCK HUGGING FACE LOADERS
# =========================================================

@pytest.fixture
def model_environment(monkeypatch):

    loaded_models = []

    def fake_causal_loader(*args, **kwargs):
        model = FakeCausalLM()
        loaded_models.append(model)
        return model

    def fake_backbone_loader(*args, **kwargs):
        model = FakeBackbone()
        loaded_models.append(model)
        return model

    class FakeAutoModelForCausalLM:

        @staticmethod
        def from_pretrained(*args, **kwargs):
            return fake_causal_loader(*args, **kwargs)

    class FakeAutoModel:

        @staticmethod
        def from_pretrained(*args, **kwargs):
            return fake_backbone_loader(*args, **kwargs)

    class FakeAutoTokenizer:

        @staticmethod
        def from_pretrained(*args, **kwargs):
            return FakeTokenizer()

    monkeypatch.setattr(
        base_module,
        "AutoModelForCausalLM",
        FakeAutoModelForCausalLM,
    )

    monkeypatch.setattr(
        base_module,
        "AutoTokenizer",
        FakeAutoTokenizer,
    )

    monkeypatch.setattr(
        reference_module,
        "AutoModelForCausalLM",
        FakeAutoModelForCausalLM,
    )

    monkeypatch.setattr(
        reward_module,
        "AutoModel",
        FakeAutoModel,
    )

    return {
        "loaded_models": loaded_models,
        "model_name": "test/fake-gpt",
    }


@pytest.fixture
def loaded_base_model(model_environment):

    model = BaseModel(
        model_name=model_environment["model_name"],
        device="cpu",
    )

    model.load()

    return model


@pytest.fixture
def loaded_reference_model(model_environment):

    model = ReferenceModel(
        model_name=model_environment["model_name"],
        device="cpu",
    )

    model.load_model()

    return model


@pytest.fixture
def reward_model(model_environment):

    return RewardModel(
        model_name=model_environment["model_name"],
        dropout=0.0,
        freeze_backbone=False,
    )


@pytest.fixture
def sample_inputs():

    input_ids = torch.tensor(
        [
            [1, 2, 3, 4],
            [5, 6, 7, 0],
        ],
        dtype=torch.long,
    )

    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1],
            [1, 1, 1, 0],
        ],
        dtype=torch.long,
    )

    return input_ids, attention_mask


# =========================================================
# 1. BASE MODEL INTEGRATION
# =========================================================

def test_base_model_loads_model_and_tokenizer(loaded_base_model):

    assert loaded_base_model.model is not None
    assert loaded_base_model.tokenizer is not None
    assert loaded_base_model.is_loaded is True


def test_base_model_uses_expected_checkpoint(
    loaded_base_model,
    model_environment,
):

    assert (
        loaded_base_model.model_name
        == model_environment["model_name"]
    )


def test_base_model_is_in_evaluation_mode(loaded_base_model):

    assert loaded_base_model.model.training is False


def test_base_model_tokenizer_has_padding_token(loaded_base_model):

    tokenizer = loaded_base_model.tokenizer

    assert tokenizer.pad_token is not None
    assert tokenizer.pad_token_id == 0


def test_base_model_generation(loaded_base_model):

    result = loaded_base_model.generate(
        prompt="Explain machine learning.",
        max_new_tokens=5,
    )

    assert isinstance(result, str)
    assert result == "Generated response"


def test_base_model_generation_multiple_sequences(loaded_base_model):

    result = loaded_base_model.generate(
        prompt="Explain AI.",
        max_new_tokens=5,
        do_sample=True,
        num_return_sequences=3,
    )

    assert isinstance(result, list)
    assert len(result) == 3


def test_base_model_model_config(loaded_base_model):

    config = loaded_base_model.get_model_config()

    assert config["model_type"] == "fake_gpt"
    assert config["hidden_size"] == 8
    assert config["vocab_size"] == 32
    assert config["device"] == "cpu"
    assert config["is_loaded"] is True


def test_base_model_unload(loaded_base_model):

    loaded_base_model.unload()

    assert loaded_base_model.model is None
    assert loaded_base_model.tokenizer is None
    assert loaded_base_model.is_loaded is False


def test_base_model_generation_after_unload(loaded_base_model):

    loaded_base_model.unload()

    with pytest.raises(GenerationError):
        loaded_base_model.generate(
            prompt="Hello",
        )


# =========================================================
# 2. REFERENCE MODEL INTEGRATION
# =========================================================

def test_reference_model_loads(loaded_reference_model):

    assert loaded_reference_model.model is not None


def test_reference_model_is_frozen(loaded_reference_model):

    assert loaded_reference_model.is_frozen() is True

    for parameter in loaded_reference_model.model.parameters():
        assert parameter.requires_grad is False


def test_reference_model_is_in_eval_mode(loaded_reference_model):

    assert loaded_reference_model.model.training is False


def test_reference_model_get_logits(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    logits = loaded_reference_model.get_logits(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert logits.shape == (2, 4, 32)
    assert torch.isfinite(logits).all().item()


def test_reference_model_get_log_probabilities(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    log_probs = loaded_reference_model.get_log_probabilities(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert log_probs.shape == (2, 4, 32)
    assert torch.isfinite(log_probs).all().item()

    probabilities = log_probs.exp()

    assert torch.allclose(
        probabilities.sum(dim=-1),
        torch.ones(2, 4),
        atol=1e-5,
    )


def test_reference_model_output_has_no_gradients(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    logits = loaded_reference_model.get_logits(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert logits.requires_grad is False


def test_reference_model_device(loaded_reference_model):

    assert loaded_reference_model.get_device() == torch.device("cpu")


# =========================================================
# 3. REWARD MODEL INTEGRATION
# =========================================================

def test_reward_model_forward(reward_model, sample_inputs):

    input_ids, attention_mask = sample_inputs

    rewards = reward_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert rewards.shape == (2,)
    assert torch.isfinite(rewards).all().item()


def test_reward_model_returns_one_reward_per_sequence(reward_model):

    input_ids = torch.randint(1, 20, (5, 6))

    rewards = reward_model(input_ids)

    assert rewards.shape == (5,)


def test_reward_model_works_without_attention_mask(reward_model):

    input_ids = torch.randint(1, 20, (3, 5))

    rewards = reward_model(input_ids)

    assert rewards.shape == (3,)


def test_reward_model_backbone_access(reward_model):

    backbone = reward_model.get_backbone()

    assert backbone is reward_model.backbone


def test_reward_model_head_access(reward_model):

    head = reward_model.get_reward_head()

    assert head is reward_model.reward_head


def test_reward_model_gradient_flow(reward_model, sample_inputs):

    input_ids, attention_mask = sample_inputs

    rewards = reward_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    loss = rewards.mean()
    loss.backward()

    assert reward_model.reward_head.weight.grad is not None
    assert reward_model.reward_head.bias.grad is not None


def test_reward_model_frozen_backbone(model_environment):

    model = RewardModel(
        model_name=model_environment["model_name"],
        dropout=0.0,
        freeze_backbone=True,
    )

    assert all(
        not parameter.requires_grad
        for parameter in model.backbone.parameters()
    )

    assert all(
        parameter.requires_grad
        for parameter in model.reward_head.parameters()
    )


def test_reward_model_rejects_empty_attention_sequence(reward_model):

    input_ids = torch.tensor(
        [[1, 2, 3]],
        dtype=torch.long,
    )

    attention_mask = torch.tensor(
        [[0, 0, 0]],
        dtype=torch.long,
    )

    with pytest.raises(ValueError):
        reward_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )


# =========================================================
# 4. CROSS-MODEL INTEGRATION
# =========================================================

def test_all_models_use_same_checkpoint(
    loaded_base_model,
    loaded_reference_model,
    reward_model,
):

    expected_name = "test/fake-gpt"

    assert loaded_base_model.model_name == expected_name
    assert loaded_reference_model.model_name == expected_name
    assert reward_model.model_name == expected_name


def test_policy_and_reference_output_compatibility(
    loaded_base_model,
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    policy_output = loaded_base_model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    reference_logits = loaded_reference_model.get_logits(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert policy_output.logits.shape == reference_logits.shape


def test_reward_and_reference_batch_compatibility(
    reward_model,
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    rewards = reward_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    reference_logits = loaded_reference_model.get_logits(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert rewards.shape[0] == reference_logits.shape[0]


def test_all_models_accept_same_input_batch(
    loaded_base_model,
    loaded_reference_model,
    reward_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    policy_output = loaded_base_model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    reference_output = loaded_reference_model.get_logits(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    reward_output = reward_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert policy_output.logits.shape[:2] == input_ids.shape
    assert reference_output.shape[:2] == input_ids.shape
    assert reward_output.shape == (input_ids.shape[0],)


# =========================================================
# 5. DEVICE AND NUMERICAL CHECKS
# =========================================================

def test_model_parameters_are_on_cpu(
    loaded_base_model,
    loaded_reference_model,
    reward_model,
):

    models = [
        loaded_base_model.model,
        loaded_reference_model.model,
        reward_model,
    ]

    for model in models:
        for parameter in model.parameters():
            assert parameter.device.type == "cpu"


def test_model_outputs_are_finite(
    loaded_base_model,
    loaded_reference_model,
    reward_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    policy_output = loaded_base_model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    ).logits

    reference_output = loaded_reference_model.get_logits(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    reward_output = reward_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert torch.isfinite(policy_output).all().item()
    assert torch.isfinite(reference_output).all().item()
    assert torch.isfinite(reward_output).all().item()
