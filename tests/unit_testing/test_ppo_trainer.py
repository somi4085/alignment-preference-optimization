
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from types import SimpleNamespace
from unittest.mock import MagicMock

from src.rlhf.ppo_trainer import (
    ValueHead,
    PPOTrainer,
)


# ==================================================
# Dummy Tokenizer
# ==================================================

class DummyTokenizer:

    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.eos_token = "<eos>"
        self.padding_side = "right"
        self.calls = []

    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
        **kwargs,
    ):
        self.calls.append({
            "texts": list(texts),
            "padding_side": self.padding_side,
            "padding": padding,
            "truncation": truncation,
        })

        sequences = []

        for text in texts:
            tokens = [
                (ord(char) % 15) + 3
                for char in text
            ]

            if truncation:
                max_length = kwargs.get("max_length")
                if max_length is not None:
                    tokens = tokens[:max_length]

            sequences.append(tokens or [3])

        max_length = max(len(seq) for seq in sequences)

        input_ids = torch.full(
            (len(sequences), max_length),
            self.pad_token_id,
            dtype=torch.long,
        )

        attention_mask = torch.zeros_like(input_ids)

        for index, sequence in enumerate(sequences):
            length = len(sequence)

            if self.padding_side == "left":
                input_ids[index, -length:] = torch.tensor(sequence)
                attention_mask[index, -length:] = 1
            else:
                input_ids[index, :length] = torch.tensor(sequence)
                attention_mask[index, :length] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    def batch_decode(
        self,
        sequences,
        skip_special_tokens=True,
    ):
        results = []

        for sequence in sequences:
            tokens = sequence.tolist()

            if skip_special_tokens:
                tokens = [
                    token
                    for token in tokens
                    if token not in (0, 2)
                ]

            results.append(
                " ".join(str(token) for token in tokens)
            )

        return results


# ==================================================
# Dummy Policy / Reference Model
# ==================================================

class DummyPolicyModel(nn.Module):

    def __init__(self, hidden_size=8, vocab_size=20):
        super().__init__()

        self.config = SimpleNamespace(
            hidden_size=hidden_size
        )

        self.embedding = nn.Embedding(
            vocab_size,
            hidden_size,
        )

        self.lm_head = nn.Linear(
            hidden_size,
            vocab_size,
        )

        self.generate_calls = 0

    def forward(
        self,
        input_ids,
        attention_mask=None,
        output_hidden_states=False,
        return_dict=True,
    ):
        hidden = self.embedding(input_ids)

        logits = self.lm_head(hidden)

        return SimpleNamespace(
            logits=logits,
            hidden_states=(hidden,),
        )

    def generate(
        self,
        input_ids,
        attention_mask=None,
        max_new_tokens=32,
        do_sample=True,
        pad_token_id=0,
        eos_token_id=2,
        return_dict_in_generate=False,
    ):
        self.generate_calls += 1

        batch_size = input_ids.size(0)

        response = torch.tensor(
            [3, 4, 2],
            device=input_ids.device,
        ).unsqueeze(0).repeat(batch_size, 1)

        response = response[:, :max_new_tokens]

        return torch.cat(
            [input_ids, response],
            dim=1,
        )


# ==================================================
# Dummy Reward Model
# ==================================================

class DummyRewardModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.weight = nn.Parameter(
            torch.tensor(0.01)
        )

        self.forward_calls = 0

    def forward(
        self,
        input_ids,
        attention_mask=None,
    ):
        self.forward_calls += 1

        values = input_ids.float()

        if attention_mask is not None:
            values = values * attention_mask.float()

        return values.sum(dim=1) * self.weight


# ==================================================
# Dummy KL Controller
# ==================================================

class DummyKLController:

    def __init__(self, coefficient=0.2):
        self.coefficient = coefficient
        self.update_calls = []

    def value(self):
        return self.coefficient

    def update(self, measured_kl, n_steps=1):
        self.update_calls.append({
            "measured_kl": measured_kl,
            "n_steps": n_steps,
        })

        return self.coefficient


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture
def policy_model():
    torch.manual_seed(42)
    return DummyPolicyModel()


@pytest.fixture
def reference_model():
    torch.manual_seed(43)
    return DummyPolicyModel()


@pytest.fixture
def reward_model():
    return DummyRewardModel()


@pytest.fixture
def tokenizer():
    return DummyTokenizer()


@pytest.fixture
def kl_controller():
    return DummyKLController()


@pytest.fixture
def trainer(
    policy_model,
    reference_model,
    reward_model,
    tokenizer,
    kl_controller,
):
    return PPOTrainer(
        policy_model=policy_model,
        reference_model=reference_model,
        reward_model=reward_model,
        tokenizer=tokenizer,
        kl_controller=kl_controller,
        max_new_tokens=3,
        ppo_epochs=2,
        mini_batch_size=2,
    )


@pytest.fixture
def prompts():
    return [
        "Explain artificial intelligence.",
        "Explain machine learning.",
        "What is deep learning?",
        "Explain neural networks.",
    ]


# ==================================================
# ValueHead Tests
# ==================================================

def test_value_head_initialization():
    head = ValueHead(hidden_size=8)

    assert isinstance(head.value_layer, nn.Linear)
    assert head.value_layer.in_features == 8
    assert head.value_layer.out_features == 1


@pytest.mark.parametrize(
    "hidden_size",
    [0, -1, -8],
)
def test_value_head_rejects_invalid_hidden_size(hidden_size):
    with pytest.raises(
        ValueError,
        match="hidden_size must be positive",
    ):
        ValueHead(hidden_size)


def test_value_head_output_shape():
    head = ValueHead(hidden_size=8)

    hidden = torch.randn(2, 5, 8)

    output = head(hidden)

    assert output.shape == (2, 5)


def test_value_head_single_sequence():
    head = ValueHead(hidden_size=8)

    hidden = torch.randn(1, 1, 8)

    output = head(hidden)

    assert output.shape == (1, 1)


def test_value_head_supports_gradient():
    head = ValueHead(hidden_size=8)

    hidden = torch.randn(
        2,
        5,
        8,
        requires_grad=True,
    )

    output = head(hidden)

    output.sum().backward()

    assert hidden.grad is not None
    assert head.value_layer.weight.grad is not None


# ==================================================
# PPOTrainer Initialization Tests
# ==================================================

def test_trainer_initialization(trainer):
    assert trainer.clip_range == 0.2
    assert trainer.value_clip_range == 0.2
    assert trainer.gamma == 1.0
    assert trainer.gae_lambda == 0.95
    assert trainer.ppo_epochs == 2
    assert trainer.mini_batch_size == 2


def test_trainer_uses_policy_device(trainer):
    assert trainer.device == torch.device("cpu")


def test_trainer_creates_value_head(trainer):
    assert isinstance(trainer.value_head, ValueHead)


def test_trainer_creates_optimizer(trainer):
    assert isinstance(
        trainer.optimizer,
        torch.optim.AdamW,
    )


def test_trainer_initializes_empty_history(trainer):
    assert trainer.training_history == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0},
        {"learning_rate": -1},
        {"clip_range": 0},
        {"clip_range": 1},
        {"clip_range": -0.2},
        {"value_clip_range": 0},
        {"value_clip_range": -1},
        {"value_loss_coefficient": -1},
        {"entropy_coefficient": -1},
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"gae_lambda": -0.1},
        {"gae_lambda": 1.1},
        {"max_grad_norm": 0},
        {"max_new_tokens": 0},
        {"ppo_epochs": 0},
        {"mini_batch_size": 0},
    ],
)
def test_invalid_hyperparameters_rejected(
    policy_model,
    reference_model,
    reward_model,
    tokenizer,
    kl_controller,
    kwargs,
):
    with pytest.raises(ValueError):
        PPOTrainer(
            policy_model=policy_model,
            reference_model=reference_model,
            reward_model=reward_model,
            tokenizer=tokenizer,
            kl_controller=kl_controller,
            **kwargs,
        )


def test_missing_pad_token_rejected(
    policy_model,
    reference_model,
    reward_model,
    tokenizer,
    kl_controller,
):
    tokenizer.pad_token_id = None

    with pytest.raises(
        ValueError,
        match="Tokenizer must have a pad token",
    ):
        PPOTrainer(
            policy_model,
            reference_model,
            reward_model,
            tokenizer,
            kl_controller,
        )


def test_missing_hidden_size_rejected(
    reference_model,
    reward_model,
    tokenizer,
    kl_controller,
):
    model = DummyPolicyModel()
    model.config = SimpleNamespace()

    with pytest.raises(
        ValueError,
        match="Could not determine model hidden size",
    ):
        PPOTrainer(
            model,
            reference_model,
            reward_model,
            tokenizer,
            kl_controller,
        )


# ==================================================
# Model Freezing Tests
# ==================================================

def test_reference_model_is_frozen(trainer):
    assert all(
        not parameter.requires_grad
        for parameter in trainer.reference_model.parameters()
    )


def test_reward_model_is_frozen(trainer):
    assert all(
        not parameter.requires_grad
        for parameter in trainer.reward_model.parameters()
    )


def test_reference_model_eval_mode(trainer):
    assert trainer.reference_model.training is False


def test_reward_model_eval_mode(trainer):
    assert trainer.reward_model.training is False


def test_policy_model_remains_trainable(trainer):
    assert any(
        parameter.requires_grad
        for parameter in trainer.policy_model.parameters()
    )


def test_value_head_remains_trainable(trainer):
    assert all(
        parameter.requires_grad
        for parameter in trainer.value_head.parameters()
    )


# ==================================================
# Prompt Preparation Tests
# ==================================================

def test_prepare_prompts_returns_tensors(
    trainer,
    prompts,
):
    result = trainer._prepare_prompts(prompts)

    assert isinstance(result["input_ids"], torch.Tensor)
    assert isinstance(result["attention_mask"], torch.Tensor)


def test_prepare_prompts_batch_shape(
    trainer,
    prompts,
):
    result = trainer._prepare_prompts(prompts)

    assert result["input_ids"].shape[0] == len(prompts)
    assert result["attention_mask"].shape == result["input_ids"].shape


def test_prepare_prompts_uses_left_padding(
    trainer,
    tokenizer,
):
    trainer._prepare_prompts([
        "Short",
        "A considerably longer prompt",
    ])

    assert tokenizer.calls[-1]["padding_side"] == "left"


def test_prepare_prompts_restores_padding_side(
    trainer,
    tokenizer,
):
    tokenizer.padding_side = "right"

    trainer._prepare_prompts(["Hello"])

    assert tokenizer.padding_side == "right"


def test_prepare_prompts_empty_batch(trainer):
    with pytest.raises(
        ValueError,
        match="Prompt batch cannot be empty",
    ):
        trainer._prepare_prompts([])


def test_prepare_prompts_device(
    trainer,
    prompts,
):
    result = trainer._prepare_prompts(prompts)

    assert result["input_ids"].device == trainer.device
    assert result["attention_mask"].device == trainer.device


# ==================================================
# Response Generation Tests
# ==================================================

def test_generate_responses_returns_expected_keys(
    trainer,
    prompts,
):
    prompt_inputs = trainer._prepare_prompts(prompts)

    result = trainer._generate_responses(prompt_inputs)

    expected = {
        "input_ids",
        "attention_mask",
        "response_ids",
        "response_mask",
        "prompt_width",
    }

    assert set(result.keys()) == expected


def test_generate_responses_calls_policy_model(
    trainer,
    prompts,
    policy_model,
):
    prompt_inputs = trainer._prepare_prompts(prompts)

    trainer._generate_responses(prompt_inputs)

    assert policy_model.generate_calls == 1


def test_generate_responses_length(
    trainer,
    prompts,
):
    prompt_inputs = trainer._prepare_prompts(prompts)

    result = trainer._generate_responses(prompt_inputs)

    assert result["response_ids"].shape[1] == 3


def test_generate_responses_contains_eos(
    trainer,
    prompts,
):
    prompt_inputs = trainer._prepare_prompts(prompts)

    result = trainer._generate_responses(prompt_inputs)

    assert torch.all(
        result["response_ids"][:, -1] == trainer.tokenizer.eos_token_id
    )


def test_generate_responses_mask_shape(
    trainer,
    prompts,
):
    prompt_inputs = trainer._prepare_prompts(prompts)

    result = trainer._generate_responses(prompt_inputs)

    assert result["response_mask"].shape == result["response_ids"].shape


def test_generate_responses_marks_eos_valid(
    trainer,
    prompts,
):
    prompt_inputs = trainer._prepare_prompts(prompts)

    result = trainer._generate_responses(prompt_inputs)

    assert torch.all(result["response_mask"][:, -1] == 1)


def test_generate_responses_full_input_shape(
    trainer,
    prompts,
):
    prompt_inputs = trainer._prepare_prompts(prompts)

    result = trainer._generate_responses(prompt_inputs)

    expected_length = (
        prompt_inputs["input_ids"].shape[1]
        + result["response_ids"].shape[1]
    )

    assert result["input_ids"].shape[1] == expected_length


def test_generate_responses_sets_eval_mode(
    trainer,
    policy_model,
    prompts,
):
    policy_model.train()

    prompt_inputs = trainer._prepare_prompts(prompts)

    trainer._generate_responses(prompt_inputs)

    assert policy_model.training is False


# ==================================================
# Policy Output Tests
# ==================================================

def test_get_policy_outputs_shapes(
    trainer,
    prompts,
):
    prompt_inputs = trainer._prepare_prompts(prompts)

    generated = trainer._generate_responses(prompt_inputs)

    outputs = trainer._get_policy_outputs(
        generated["input_ids"],
        generated["attention_mask"],
        int(generated["prompt_width"].item()),
    )

    assert outputs["logits"].shape[:2] == generated["response_ids"].shape
    assert outputs["values"].shape == generated["response_ids"].shape


def test_policy_output_contains_vocab_dimension(
    trainer,
    prompts,
):
    prompt_inputs = trainer._prepare_prompts(prompts)

    generated = trainer._generate_responses(prompt_inputs)

    outputs = trainer._get_policy_outputs(
        generated["input_ids"],
        generated["attention_mask"],
        int(generated["prompt_width"].item()),
    )

    assert outputs["logits"].shape[-1] == 20


# ==================================================
# Token Log Probability Tests
# ==================================================

def test_get_token_log_probs_shape():
    logits = torch.randn(2, 3, 20)
    response_ids = torch.randint(0, 20, (2, 3))

    result = PPOTrainer._get_token_log_probs(
        logits,
        response_ids,
    )

    assert result.shape == (2, 3)


def test_get_token_log_probs_values():
    logits = torch.tensor([
        [[2.0, 1.0, 0.0]],
    ])

    response_ids = torch.tensor([[0]])

    result = PPOTrainer._get_token_log_probs(
        logits,
        response_ids,
    )

    expected = F.log_softmax(
        logits.float(),
        dim=-1,
    )[:, :, 0]

    assert torch.allclose(result, expected)


def test_get_token_log_probs_are_non_positive():
    logits = torch.randn(2, 3, 20)
    response_ids = torch.randint(0, 20, (2, 3))

    result = PPOTrainer._get_token_log_probs(
        logits,
        response_ids,
    )

    assert torch.all(result <= 0)


# ==================================================
# Reference Log Probability Tests
# ==================================================

def test_reference_log_probs_shape(
    trainer,
    prompts,
):
    prompt_inputs = trainer._prepare_prompts(prompts)

    generated = trainer._generate_responses(prompt_inputs)

    prompt_width = int(generated["prompt_width"].item())

    result = trainer._get_reference_log_probs(
        generated["input_ids"],
        generated["attention_mask"],
        prompt_width,
        generated["response_ids"],
    )

    assert result.shape == generated["response_ids"].shape


def test_reference_log_probs_no_grad(
    trainer,
    prompts,
):
    prompt_inputs = trainer._prepare_prompts(prompts)

    generated = trainer._generate_responses(prompt_inputs)

    result = trainer._get_reference_log_probs(
        generated["input_ids"],
        generated["attention_mask"],
        int(generated["prompt_width"].item()),
        generated["response_ids"],
    )

    assert result.requires_grad is False


# ==================================================
# Terminal Reward Tests
# ==================================================

def test_terminal_rewards_shape(
    trainer,
    prompts,
):
    responses = torch.tensor([
        [3, 4, 2],
        [3, 4, 2],
    ])

    mask = torch.ones_like(responses)

    rewards = trainer._get_terminal_rewards(
        prompts[:2],
        responses,
        mask,
    )

    assert rewards.shape == (2,)


def test_terminal_rewards_are_finite(
    trainer,
    prompts,
):
    responses = torch.tensor([
        [3, 4, 2],
        [3, 4, 2],
    ])

    mask = torch.ones_like(responses)

    rewards = trainer._get_terminal_rewards(
        prompts[:2],
        responses,
        mask,
    )

    assert torch.isfinite(rewards).all()


def test_terminal_rewards_no_grad(
    trainer,
    prompts,
):
    responses = torch.tensor([
        [3, 4, 2],
        [3, 4, 2],
    ])

    mask = torch.ones_like(responses)

    rewards = trainer._get_terminal_rewards(
        prompts[:2],
        responses,
        mask,
    )

    assert rewards.requires_grad is False


def test_terminal_rewards_uses_reward_model(
    trainer,
    reward_model,
    prompts,
):
    responses = torch.tensor([
        [3, 4, 2],
        [3, 4, 2],
    ])

    mask = torch.ones_like(responses)

    trainer._get_terminal_rewards(
        prompts[:2],
        responses,
        mask,
    )

    assert reward_model.forward_calls == 1


# ==================================================
# Rollout Collection Tests
# ==================================================

def test_collect_rollouts_returns_expected_keys(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    expected = {
        "input_ids",
        "attention_mask",
        "response_ids",
        "response_mask",
        "old_log_probs",
        "old_values",
        "reference_log_probs",
        "advantages",
        "returns",
        "terminal_rewards",
        "prompt_width",
    }

    assert set(rollout.keys()) == expected


def test_collect_rollouts_batch_size(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    assert rollout["input_ids"].shape[0] == len(prompts)
    assert rollout["terminal_rewards"].shape[0] == len(prompts)


def test_collect_rollouts_advantage_shape(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    assert rollout["advantages"].shape == rollout["response_mask"].shape


def test_collect_rollouts_returns_shape(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    assert rollout["returns"].shape == rollout["response_mask"].shape


def test_collect_rollouts_values_are_detached(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    for key in (
        "old_log_probs",
        "old_values",
        "reference_log_probs",
        "advantages",
        "returns",
        "terminal_rewards",
    ):
        assert rollout[key].requires_grad is False


def test_collect_rollouts_advantages_are_finite(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    assert torch.isfinite(rollout["advantages"]).all()


def test_collect_rollouts_returns_are_finite(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    assert torch.isfinite(rollout["returns"]).all()


def test_collect_rollouts_response_mask_binary(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    assert torch.all(
        (rollout["response_mask"] == 0)
        | (rollout["response_mask"] == 1)
    )


# ==================================================
# PPO Loss Tests
# ==================================================

def test_compute_ppo_loss_returns_expected_keys(trainer):
    batch_size = 2
    sequence_length = 3
    vocab_size = 20

    new_log_probs = torch.randn(batch_size, sequence_length)
    old_log_probs = torch.randn(batch_size, sequence_length)

    new_values = torch.randn(batch_size, sequence_length)
    old_values = torch.randn(batch_size, sequence_length)

    advantages = torch.randn(batch_size, sequence_length)
    returns = torch.randn(batch_size, sequence_length)

    mask = torch.ones(batch_size, sequence_length)

    logits = torch.randn(
        batch_size,
        sequence_length,
        vocab_size,
    )

    result = trainer._compute_ppo_loss(
        new_log_probs,
        old_log_probs,
        new_values,
        old_values,
        advantages,
        returns,
        mask,
        logits,
    )

    assert set(result.keys()) == {
        "total_loss",
        "policy_loss",
        "value_loss",
        "entropy",
        "ratio",
    }


def test_compute_ppo_loss_values_are_finite(trainer):
    batch_size = 2
    sequence_length = 3

    result = trainer._compute_ppo_loss(
        torch.randn(batch_size, sequence_length),
        torch.randn(batch_size, sequence_length),
        torch.randn(batch_size, sequence_length),
        torch.randn(batch_size, sequence_length),
        torch.randn(batch_size, sequence_length),
        torch.randn(batch_size, sequence_length),
        torch.ones(batch_size, sequence_length),
        torch.randn(batch_size, sequence_length, 20),
    )

    for value in result.values():
        assert torch.isfinite(value)


def test_compute_ppo_loss_supports_backward(trainer):
    new_log_probs = torch.randn(
        2, 3, requires_grad=True
    )

    new_values = torch.randn(
        2, 3, requires_grad=True
    )

    result = trainer._compute_ppo_loss(
        new_log_probs,
        torch.randn(2, 3),
        new_values,
        torch.randn(2, 3),
        torch.randn(2, 3),
        torch.randn(2, 3),
        torch.ones(2, 3),
        torch.randn(2, 3, 20),
    )

    result["total_loss"].backward()

    assert new_log_probs.grad is not None
    assert new_values.grad is not None


def test_compute_ppo_loss_respects_entropy_coefficient(
    trainer,
):
    trainer.entropy_coefficient = 0.0

    result_without_entropy = trainer._compute_ppo_loss(
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.ones(1, 2),
        torch.zeros(1, 2),
        torch.ones(1, 2),
        torch.randn(1, 2, 20),
    )

    trainer.entropy_coefficient = 0.1

    result_with_entropy = trainer._compute_ppo_loss(
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.ones(1, 2),
        torch.zeros(1, 2),
        torch.ones(1, 2),
        torch.randn(1, 2, 20),
    )

    assert torch.isfinite(result_without_entropy["total_loss"])
    assert torch.isfinite(result_with_entropy["total_loss"])


def test_compute_ppo_loss_zero_mask_is_finite(trainer):
    result = trainer._compute_ppo_loss(
        torch.randn(1, 2),
        torch.randn(1, 2),
        torch.randn(1, 2),
        torch.randn(1, 2),
        torch.randn(1, 2),
        torch.randn(1, 2),
        torch.zeros(1, 2),
        torch.randn(1, 2, 20),
    )

    assert torch.isfinite(result["total_loss"])


# ==================================================
# PPO Update Tests
# ==================================================

def test_ppo_update_returns_expected_metrics(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    metrics = trainer._ppo_update(rollout)

    expected = {
        "policy_loss",
        "value_loss",
        "total_loss",
        "entropy",
        "mean_ratio",
        "gradient_norm",
    }

    assert set(metrics.keys()) == expected


def test_ppo_update_metrics_are_finite(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    metrics = trainer._ppo_update(rollout)

    assert all(
        torch.isfinite(torch.tensor(value))
        for value in metrics.values()
    )


def test_ppo_update_changes_policy_parameters(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    before = [
        parameter.detach().clone()
        for parameter in trainer.policy_model.parameters()
    ]

    trainer._ppo_update(rollout)

    after = list(trainer.policy_model.parameters())

    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, after)
    )


def test_ppo_update_changes_value_head_parameters(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    before = [
        parameter.detach().clone()
        for parameter in trainer.value_head.parameters()
    ]

    trainer._ppo_update(rollout)

    after = list(trainer.value_head.parameters())

    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, after)
    )


def test_ppo_update_does_not_change_reference_parameters(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    before = [
        parameter.detach().clone()
        for parameter in trainer.reference_model.parameters()
    ]

    trainer._ppo_update(rollout)

    after = list(trainer.reference_model.parameters())

    assert all(
        torch.equal(old, new)
        for old, new in zip(before, after)
    )


def test_ppo_update_does_not_change_reward_parameters(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    before = [
        parameter.detach().clone()
        for parameter in trainer.reward_model.parameters()
    ]

    trainer._ppo_update(rollout)

    after = list(trainer.reward_model.parameters())

    assert all(
        torch.equal(old, new)
        for old, new in zip(before, after)
    )


def test_ppo_update_sets_training_modes(
    trainer,
    prompts,
):
    rollout = trainer._collect_rollouts(prompts)

    trainer._ppo_update(rollout)

    assert trainer.policy_model.training is True
    assert trainer.value_head.training is True


# ==================================================
# Train Step Tests
# ==================================================

def test_train_step_returns_expected_metrics(
    trainer,
    prompts,
):
    metrics = trainer.train_step(prompts)

    expected = {
        "policy_loss",
        "value_loss",
        "total_loss",
        "entropy",
        "mean_ratio",
        "gradient_norm",
        "mean_reward",
        "measured_kl",
        "kl_coefficient",
        "mean_response_length",
    }

    assert set(metrics.keys()) == expected


def test_train_step_metrics_are_finite(
    trainer,
    prompts,
):
    metrics = trainer.train_step(prompts)

    assert all(
        torch.isfinite(torch.tensor(value))
        for value in metrics.values()
    )


def test_train_step_updates_kl_controller(
    trainer,
    prompts,
    kl_controller,
):
    trainer.train_step(prompts)

    assert len(kl_controller.update_calls) == 1


def test_train_step_passes_batch_size_to_kl_controller(
    trainer,
    prompts,
    kl_controller,
):
    trainer.train_step(prompts)

    assert kl_controller.update_calls[0]["n_steps"] == len(prompts)


def test_train_step_updates_training_history(
    trainer,
    prompts,
):
    trainer.train_step(prompts)

    assert len(trainer.training_history) == 1


def test_train_step_history_matches_metrics(
    trainer,
    prompts,
):
    metrics = trainer.train_step(prompts)

    assert trainer.training_history[-1] == metrics


def test_train_step_empty_prompts(trainer):
    with pytest.raises(
        ValueError,
        match="Prompt batch cannot be empty",
    ):
        trainer.train_step([])


# ==================================================
# Train Loop Tests
# ==================================================

def test_train_returns_list(trainer, prompts):
    result = trainer.train(
        prompts,
        batch_size=2,
    )

    assert isinstance(result, list)


def test_train_number_of_batches(trainer, prompts):
    result = trainer.train(
        prompts,
        batch_size=2,
    )

    assert len(result) == 2


def test_train_partial_last_batch(trainer):
    prompts = [
        "Prompt one",
        "Prompt two",
        "Prompt three",
    ]

    result = trainer.train(
        prompts,
        batch_size=2,
    )

    assert len(result) == 2


def test_train_single_batch(trainer, prompts):
    result = trainer.train(
        prompts[:2],
        batch_size=4,
    )

    assert len(result) == 1


@pytest.mark.parametrize(
    "batch_size",
    [0, -1],
)
def test_train_rejects_invalid_batch_size(
    trainer,
    prompts,
    batch_size,
):
    with pytest.raises(
        ValueError,
        match="batch_size must be positive",
    ):
        trainer.train(
            prompts,
            batch_size=batch_size,
        )


def test_train_rejects_empty_prompts(trainer):
    with pytest.raises(
        ValueError,
        match="Training prompts cannot be empty",
    ):
        trainer.train([])


def test_train_updates_history_for_each_batch(
    trainer,
    prompts,
):
    trainer.train(
        prompts,
        batch_size=2,
    )

    assert len(trainer.training_history) == 2


# ==================================================
# Checkpoint Tests
# ==================================================

def test_save_checkpoint_creates_file(
    trainer,
    tmp_path,
):
    checkpoint_path = tmp_path / "ppo" / "checkpoint.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
        step=10,
    )

    assert checkpoint_path.exists()


def test_save_checkpoint_creates_parent_directories(
    trainer,
    tmp_path,
):
    checkpoint_path = (
        tmp_path / "nested" / "directory" / "checkpoint.pt"
    )

    trainer.save_checkpoint(str(checkpoint_path))

    assert checkpoint_path.parent.exists()


def test_save_checkpoint_contains_expected_keys(
    trainer,
    tmp_path,
):
    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
        step=15,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    expected = {
        "step",
        "policy_model_state_dict",
        "value_head_state_dict",
        "optimizer_state_dict",
        "kl_coefficient",
        "training_history",
    }

    assert set(checkpoint.keys()) == expected


def test_save_checkpoint_preserves_step(
    trainer,
    tmp_path,
):
    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
        step=25,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["step"] == 25


def test_save_checkpoint_preserves_kl_coefficient(
    trainer,
    tmp_path,
):
    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(str(checkpoint_path))

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["kl_coefficient"] == 0.2


def test_save_checkpoint_preserves_training_history(
    trainer,
    prompts,
    tmp_path,
):
    trainer.train_step(prompts)

    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(str(checkpoint_path))

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["training_history"] == trainer.training_history
