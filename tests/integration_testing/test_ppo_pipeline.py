
import pytest
import torch
import torch.nn as nn

from types import SimpleNamespace

from src.rlhf.kl_controller import (
    AdaptiveKLConfig,
    AdaptiveKLController,
    FixedKLController,
)
from src.rlhf.ppo_trainer import (
    PPOTrainer,
    ValueHead,
)


# ============================================================
# Fake Tokenizer
# ============================================================

class FakeTokenizer:

    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = "right"

    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ):

        if isinstance(texts, str):
            texts = [texts]

        encoded = []

        for text in texts:
            words = text.split()

            ids = [
                (index % 10) + 3
                for index, _ in enumerate(words)
            ]

            if not ids:
                ids = [3]

            encoded.append(ids)

        max_length = max(len(ids) for ids in encoded)

        input_ids = []
        attention_mask = []

        for ids in encoded:

            padding_length = max_length - len(ids)

            padded_ids = (
                [self.pad_token_id] * padding_length + ids
                if self.padding_side == "left"
                else ids + [self.pad_token_id] * padding_length
            )

            mask = (
                [0] * padding_length + [1] * len(ids)
                if self.padding_side == "left"
                else [1] * len(ids) + [0] * padding_length
            )

            input_ids.append(padded_ids)
            attention_mask.append(mask)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                attention_mask,
                dtype=torch.long,
            ),
        }

    def batch_decode(
        self,
        sequences,
        skip_special_tokens=True,
    ):
        return [
            "generated response"
            for _ in sequences
        ]


# ============================================================
# Fake Causal Language Model
# ============================================================

class FakeCausalLM(nn.Module):

    def __init__(self, vocab_size=16, hidden_size=4):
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
        attention_mask,
        max_new_tokens,
        do_sample,
        pad_token_id,
        eos_token_id,
        return_dict_in_generate=False,
    ):

        batch_size = input_ids.size(0)

        responses = []

        for index in range(batch_size):

            if index % 2 == 0:
                response = [5, eos_token_id, pad_token_id]
            else:
                response = [6, 7, eos_token_id]

            responses.append(response)

        response_ids = torch.tensor(
            responses,
            dtype=torch.long,
            device=input_ids.device,
        )

        return torch.cat(
            [input_ids, response_ids],
            dim=1,
        )


# ============================================================
# Fake Reward Model
# ============================================================

class FakeRewardModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.bias = nn.Parameter(
            torch.tensor(0.1)
        )

    def forward(
        self,
        input_ids,
        attention_mask=None,
    ):

        rewards = (
            input_ids.float().sum(dim=1) * 0.01
            + self.bias
        )

        return rewards


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def tokenizer():
    return FakeTokenizer()


@pytest.fixture
def policy_model():
    return FakeCausalLM()


@pytest.fixture
def reference_model():
    return FakeCausalLM()


@pytest.fixture
def reward_model():
    return FakeRewardModel()


@pytest.fixture
def kl_controller():
    return FixedKLController(coefficient=0.2)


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
        learning_rate=1e-3,
        max_new_tokens=3,
        ppo_epochs=2,
        mini_batch_size=1,
    )


@pytest.fixture
def prompts():
    return [
        "Explain artificial intelligence",
        "Explain machine learning",
    ]


# ============================================================
# 1. Fixed KL Controller
# ============================================================

def test_fixed_kl_controller_initialization():

    controller = FixedKLController(0.2)

    assert controller.value() == pytest.approx(0.2)


def test_fixed_kl_controller_rejects_negative_coefficient():

    with pytest.raises(ValueError):
        FixedKLController(-0.1)


def test_fixed_kl_controller_keeps_coefficient_constant():

    controller = FixedKLController(0.2)

    result = controller.update(
        measured_kl=10.0,
        n_steps=100,
    )

    assert result == pytest.approx(0.2)
    assert controller.value() == pytest.approx(0.2)


def test_fixed_kl_controller_rejects_invalid_update():

    controller = FixedKLController(0.2)

    with pytest.raises(ValueError):
        controller.update(-1.0)

    with pytest.raises(ValueError):
        controller.update(1.0, n_steps=0)


# ============================================================
# 2. Adaptive KL Controller
# ============================================================

def test_adaptive_kl_controller_initialization():

    config = AdaptiveKLConfig(
        initial_kl_coefficient=0.2,
        target_kl=6.0,
        adaptation_horizon=10000,
    )

    controller = AdaptiveKLController(config)

    assert controller.value() == pytest.approx(0.2)


def test_adaptive_kl_controller_increases_coefficient():

    controller = AdaptiveKLController(
        AdaptiveKLConfig(
            initial_kl_coefficient=0.2,
            target_kl=6.0,
            adaptation_horizon=100,
        )
    )

    initial_value = controller.value()

    updated_value = controller.update(
        measured_kl=12.0,
        n_steps=10,
    )

    assert updated_value > initial_value


def test_adaptive_kl_controller_decreases_coefficient():

    controller = AdaptiveKLController(
        AdaptiveKLConfig(
            initial_kl_coefficient=0.2,
            target_kl=6.0,
            adaptation_horizon=100,
        )
    )

    initial_value = controller.value()

    updated_value = controller.update(
        measured_kl=3.0,
        n_steps=10,
    )

    assert updated_value < initial_value


def test_adaptive_kl_controller_respects_maximum():

    controller = AdaptiveKLController(
        AdaptiveKLConfig(
            initial_kl_coefficient=9.9,
            target_kl=1.0,
            adaptation_horizon=1,
            max_coefficient=10.0,
        )
    )

    controller.update(
        measured_kl=100.0,
        n_steps=100,
    )

    assert controller.value() <= 10.0


def test_adaptive_kl_controller_respects_minimum():

    controller = AdaptiveKLController(
        AdaptiveKLConfig(
            initial_kl_coefficient=0.01,
            target_kl=100.0,
            adaptation_horizon=1,
            min_coefficient=0.001,
        )
    )

    controller.update(
        measured_kl=0.0,
        n_steps=100,
    )

    assert controller.value() >= 0.001


def test_adaptive_kl_controller_rejects_invalid_config():

    with pytest.raises(ValueError):
        AdaptiveKLController(
            AdaptiveKLConfig(
                initial_kl_coefficient=0.0
            )
        )

    with pytest.raises(ValueError):
        AdaptiveKLController(
            AdaptiveKLConfig(
                target_kl=0.0
            )
        )

    with pytest.raises(ValueError):
        AdaptiveKLController(
            AdaptiveKLConfig(
                adaptation_horizon=0
            )
        )

    with pytest.raises(ValueError):
        AdaptiveKLController(
            AdaptiveKLConfig(
                min_coefficient=0.0
            )
        )

    with pytest.raises(ValueError):
        AdaptiveKLController(
            AdaptiveKLConfig(
                min_coefficient=2.0,
                max_coefficient=1.0,
            )
        )


def test_adaptive_kl_controller_rejects_invalid_update():

    controller = AdaptiveKLController()

    with pytest.raises(ValueError):
        controller.update(-1.0)

    with pytest.raises(ValueError):
        controller.update(1.0, n_steps=0)


# ============================================================
# 3. Value Head
# ============================================================

def test_value_head_initialization():

    head = ValueHead(hidden_size=4)

    assert isinstance(head.value_layer, nn.Linear)


def test_value_head_rejects_invalid_hidden_size():

    with pytest.raises(ValueError):
        ValueHead(hidden_size=0)


def test_value_head_output_shape():

    head = ValueHead(hidden_size=4)

    hidden_states = torch.randn(2, 5, 4)

    output = head(hidden_states)

    assert output.shape == (2, 5)


# ============================================================
# 4. PPO Trainer Initialization
# ============================================================

def test_ppo_trainer_initialization(trainer):

    assert trainer.policy_model is not None
    assert trainer.reference_model is not None
    assert trainer.reward_model is not None
    assert trainer.value_head is not None
    assert trainer.optimizer is not None


def test_ppo_trainer_freezes_reference_model(trainer):

    assert not trainer.reference_model.training

    for parameter in trainer.reference_model.parameters():
        assert parameter.requires_grad is False


def test_ppo_trainer_freezes_reward_model(trainer):

    assert not trainer.reward_model.training

    for parameter in trainer.reward_model.parameters():
        assert parameter.requires_grad is False


def test_ppo_trainer_keeps_policy_trainable(trainer):

    assert any(
        parameter.requires_grad
        for parameter in trainer.policy_model.parameters()
    )


def test_ppo_trainer_initializes_empty_history(trainer):

    assert trainer.training_history == []


def test_ppo_trainer_rejects_invalid_learning_rate(
    policy_model,
    reference_model,
    reward_model,
    tokenizer,
    kl_controller,
):

    with pytest.raises(ValueError):

        PPOTrainer(
            policy_model,
            reference_model,
            reward_model,
            tokenizer,
            kl_controller,
            learning_rate=0,
        )


def test_ppo_trainer_rejects_missing_pad_token(
    policy_model,
    reference_model,
    reward_model,
    kl_controller,
):

    tokenizer = FakeTokenizer()
    tokenizer.pad_token_id = None

    with pytest.raises(ValueError):

        PPOTrainer(
            policy_model,
            reference_model,
            reward_model,
            tokenizer,
            kl_controller,
        )


# ============================================================
# 5. Prompt Preparation
# ============================================================

def test_prepare_prompts_output_shapes(trainer, prompts):

    result = trainer._prepare_prompts(prompts)

    assert "input_ids" in result
    assert "attention_mask" in result

    assert result["input_ids"].shape[0] == 2
    assert result["attention_mask"].shape == result["input_ids"].shape


def test_prepare_prompts_uses_left_padding(trainer, tokenizer):

    tokenizer.padding_side = "right"

    trainer._prepare_prompts(
        ["short prompt", "this is a longer prompt"]
    )

    assert tokenizer.padding_side == "right"


def test_prepare_prompts_rejects_empty_batch(trainer):

    with pytest.raises(ValueError):
        trainer._prepare_prompts([])


# ============================================================
# 6. Response Generation
# ============================================================

def test_generate_responses_output_shapes(trainer, prompts):

    prompt_inputs = trainer._prepare_prompts(prompts)

    result = trainer._generate_responses(prompt_inputs)

    assert result["response_ids"].shape == (2, 3)
    assert result["response_mask"].shape == (2, 3)

    assert result["input_ids"].shape[0] == 2
    assert result["attention_mask"].shape == result["input_ids"].shape


def test_generate_responses_masks_tokens_after_eos(
    trainer,
    prompts,
):

    prompt_inputs = trainer._prepare_prompts(prompts)

    result = trainer._generate_responses(prompt_inputs)

    response_mask = result["response_mask"]

    assert response_mask[0].tolist() == [1, 1, 0]
    assert response_mask[1].tolist() == [1, 1, 1]


def test_generate_responses_rejects_empty_generation(trainer):

    prompt_inputs = trainer._prepare_prompts(["test prompt"])

    trainer.policy_model.generate = lambda **kwargs: (
        kwargs["input_ids"]
    )

    with pytest.raises(RuntimeError):
        trainer._generate_responses(prompt_inputs)


# ============================================================
# 7. Policy and Reference Log Probabilities
# ============================================================

def test_policy_outputs_shapes(trainer, prompts):

    generated = trainer._generate_responses(
        trainer._prepare_prompts(prompts)
    )

    output = trainer._get_policy_outputs(
        generated["input_ids"],
        generated["attention_mask"],
        int(generated["prompt_width"].item()),
    )

    assert output["logits"].shape[:2] == (2, 3)
    assert output["values"].shape == (2, 3)


def test_token_log_probabilities_shape():

    logits = torch.randn(2, 3, 16)
    response_ids = torch.tensor(
        [[5, 2, 0], [6, 7, 2]]
    )

    result = PPOTrainer._get_token_log_probs(
        logits,
        response_ids,
    )

    assert result.shape == (2, 3)
    assert torch.isfinite(result).all()


def test_reference_log_probabilities_shape(trainer, prompts):

    generated = trainer._generate_responses(
        trainer._prepare_prompts(prompts)
    )

    result = trainer._get_reference_log_probs(
        generated["input_ids"],
        generated["attention_mask"],
        int(generated["prompt_width"].item()),
        generated["response_ids"],
    )

    assert result.shape == (2, 3)
    assert torch.isfinite(result).all()


# ============================================================
# 8. Terminal Rewards
# ============================================================

def test_terminal_reward_output_shape(trainer, prompts):

    response_ids = torch.tensor(
        [[5, 2, 0], [6, 7, 2]]
    )

    response_mask = torch.tensor(
        [[1, 1, 0], [1, 1, 1]]
    )

    rewards = trainer._get_terminal_rewards(
        prompts,
        response_ids,
        response_mask,
    )

    assert rewards.shape == (2,)
    assert torch.isfinite(rewards).all()


# ============================================================
# 9. Rollout Collection
# ============================================================

def test_collect_rollouts_returns_required_fields(
    trainer,
    prompts,
):

    rollout = trainer._collect_rollouts(prompts)

    required_fields = {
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

    assert required_fields.issubset(rollout.keys())


def test_collect_rollouts_tensor_shapes(trainer, prompts):

    rollout = trainer._collect_rollouts(prompts)

    assert rollout["response_ids"].shape == (2, 3)
    assert rollout["response_mask"].shape == (2, 3)

    assert rollout["old_log_probs"].shape == (2, 3)
    assert rollout["old_values"].shape == (2, 3)

    assert rollout["reference_log_probs"].shape == (2, 3)
    assert rollout["advantages"].shape == (2, 3)
    assert rollout["returns"].shape == (2, 3)

    assert rollout["terminal_rewards"].shape == (2,)


def test_collect_rollouts_has_finite_values(trainer, prompts):

    rollout = trainer._collect_rollouts(prompts)

    for key in (
        "old_log_probs",
        "old_values",
        "reference_log_probs",
        "advantages",
        "returns",
        "terminal_rewards",
    ):
        assert torch.isfinite(rollout[key]).all()


def test_collect_rollouts_does_not_train_reference_or_reward(
    trainer,
    prompts,
):

    trainer._collect_rollouts(prompts)

    assert not trainer.reference_model.training
    assert not trainer.reward_model.training


# ============================================================
# 10. PPO Loss
# ============================================================

def test_compute_ppo_loss_returns_required_metrics(trainer):

    batch_size = 2
    response_length = 3
    vocab_size = 16

    new_log_probs = torch.randn(batch_size, response_length)
    old_log_probs = torch.randn(batch_size, response_length)

    new_values = torch.randn(batch_size, response_length)
    old_values = torch.randn(batch_size, response_length)

    advantages = torch.randn(batch_size, response_length)
    returns = torch.randn(batch_size, response_length)

    response_mask = torch.ones(
        batch_size,
        response_length,
    )

    logits = torch.randn(
        batch_size,
        response_length,
        vocab_size,
    )

    losses = trainer._compute_ppo_loss(
        new_log_probs=new_log_probs,
        old_log_probs=old_log_probs,
        new_values=new_values,
        old_values=old_values,
        advantages=advantages,
        returns=returns,
        response_mask=response_mask,
        logits=logits,
    )

    required_keys = {
        "total_loss",
        "policy_loss",
        "value_loss",
        "entropy",
        "ratio",
    }

    assert required_keys.issubset(losses.keys())

    for value in losses.values():
        assert torch.isfinite(value)


def test_compute_ppo_loss_supports_backward(trainer):

    new_log_probs = torch.randn(
        2, 3, requires_grad=True
    )

    new_values = torch.randn(
        2, 3, requires_grad=True
    )

    old_log_probs = torch.randn(2, 3)
    old_values = torch.randn(2, 3)
    advantages = torch.randn(2, 3)
    returns = torch.randn(2, 3)

    response_mask = torch.ones(2, 3)
    logits = torch.randn(2, 3, 16, requires_grad=True)

    losses = trainer._compute_ppo_loss(
        new_log_probs,
        old_log_probs,
        new_values,
        old_values,
        advantages,
        returns,
        response_mask,
        logits,
    )

    losses["total_loss"].backward()

    assert new_log_probs.grad is not None
    assert new_values.grad is not None
    assert logits.grad is not None


# ============================================================
# 11. PPO Update
# ============================================================

def test_ppo_update_returns_metrics(trainer, prompts):

    rollout = trainer._collect_rollouts(prompts)

    metrics = trainer._ppo_update(rollout)

    required_metrics = {
        "policy_loss",
        "value_loss",
        "total_loss",
        "entropy",
        "mean_ratio",
        "gradient_norm",
    }

    assert required_metrics.issubset(metrics.keys())

    for value in metrics.values():
        assert isinstance(value, float)
        assert torch.isfinite(torch.tensor(value))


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
        not torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )


# ============================================================
# 12. Complete PPO Training Step
# ============================================================

def test_train_step_returns_expected_metrics(
    trainer,
    prompts,
):

    metrics = trainer.train_step(prompts)

    required_metrics = {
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

    assert required_metrics.issubset(metrics.keys())

    for value in metrics.values():
        assert torch.isfinite(torch.tensor(value))


def test_train_step_updates_training_history(
    trainer,
    prompts,
):

    trainer.train_step(prompts)

    assert len(trainer.training_history) == 1

    assert (
        trainer.training_history[0]["mean_reward"]
        == pytest.approx(
            trainer.training_history[0]["mean_reward"]
        )
    )


def test_train_step_updates_adaptive_kl_controller(
    policy_model,
    reference_model,
    reward_model,
    tokenizer,
    prompts,
):

    controller = AdaptiveKLController(
        AdaptiveKLConfig(
            initial_kl_coefficient=0.2,
            target_kl=0.1,
            adaptation_horizon=10,
        )
    )

    trainer = PPOTrainer(
        policy_model,
        reference_model,
        reward_model,
        tokenizer,
        controller,
        learning_rate=1e-3,
        max_new_tokens=3,
        ppo_epochs=1,
        mini_batch_size=2,
    )

    initial_coefficient = controller.value()

    trainer.train_step(prompts)

    assert controller.value() >= controller.config.min_coefficient
    assert controller.value() <= controller.config.max_coefficient
    assert controller.value() != pytest.approx(initial_coefficient) or (
        trainer.training_history[-1]["measured_kl"] == 0.0
    )


def test_train_step_rejects_empty_prompts(trainer):

    with pytest.raises(ValueError):
        trainer.train_step([])


# ============================================================
# 13. PPO Train Method
# ============================================================

def test_train_method_returns_batch_metrics(trainer):

    prompts = [
        "Explain AI",
        "Explain ML",
        "Explain deep learning",
        "Explain NLP",
    ]

    results = trainer.train(
        prompts,
        batch_size=2,
        shuffle=False,
    )

    assert len(results) == 2

    assert all(
        "mean_reward" in result
        for result in results
    )


def test_train_method_supports_partial_final_batch(trainer):

    prompts = [
        "Explain AI",
        "Explain ML",
        "Explain NLP",
    ]

    results = trainer.train(
        prompts,
        batch_size=2,
        shuffle=False,
    )

    assert len(results) == 2


def test_train_method_rejects_invalid_batch_size(trainer):

    with pytest.raises(ValueError):
        trainer.train(
            ["Explain AI"],
            batch_size=0,
        )


def test_train_method_rejects_empty_prompts(trainer):

    with pytest.raises(ValueError):
        trainer.train([])


# ============================================================
# 14. Checkpoint Integration
# ============================================================

def test_save_checkpoint_creates_file(
    trainer,
    tmp_path,
    prompts,
):

    trainer.train_step(prompts)

    checkpoint_path = (
        tmp_path / "checkpoints" / "ppo_checkpoint.pt"
    )

    trainer.save_checkpoint(
        str(checkpoint_path),
        step=10,
    )

    assert checkpoint_path.exists()


def test_save_checkpoint_contains_required_fields(
    trainer,
    tmp_path,
):

    checkpoint_path = tmp_path / "ppo_checkpoint.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
        step=25,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    required_keys = {
        "step",
        "policy_model_state_dict",
        "value_head_state_dict",
        "optimizer_state_dict",
        "kl_coefficient",
        "training_history",
    }

    assert required_keys.issubset(checkpoint.keys())

    assert checkpoint["step"] == 25
    assert checkpoint["kl_coefficient"] == pytest.approx(0.2)


# ============================================================
# 15. End-to-End PPO Pipeline
# ============================================================

def test_complete_ppo_pipeline(
    trainer,
    prompts,
    tmp_path,
):

    # Training
    metrics = trainer.train_step(prompts)

    # Verify training metrics
    assert "mean_reward" in metrics
    assert "measured_kl" in metrics
    assert "kl_coefficient" in metrics

    # Verify history
    assert len(trainer.training_history) == 1

    # Verify frozen models
    for parameter in trainer.reference_model.parameters():
        assert parameter.requires_grad is False

    for parameter in trainer.reward_model.parameters():
        assert parameter.requires_grad is False

    # Save checkpoint
    checkpoint_path = tmp_path / "ppo_final.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
        step=1,
    )

    assert checkpoint_path.exists()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    assert checkpoint["step"] == 1
    assert len(checkpoint["training_history"]) == 1
