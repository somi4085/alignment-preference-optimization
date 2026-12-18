
import pytest
import torch
import torch.nn as nn

from pathlib import Path
from unittest.mock import MagicMock

from src.reward.reward_trainer import RewardModelTrainer


# --------------------------------------------------
# Dummy Tokenizer
# --------------------------------------------------

class DummyTokenizer:

    def __init__(self):
        self.pad_token_id = 0
        self.eos_token = "<eos>"
        self.calls = []

    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ):
        self.calls.append({
            "texts": texts,
            "padding": padding,
            "truncation": truncation,
            "max_length": max_length,
            "return_tensors": return_tensors,
        })

        tokenized = []

        for text in texts:
            # Deterministic token IDs based on text length.
            token_count = min(len(text), max_length)

            tokens = [
                (ord(char) % 50) + 1
                for char in text[:token_count]
            ]

            tokenized.append(tokens)

        batch_length = max(
            len(tokens) for tokens in tokenized
        )

        input_ids = torch.zeros(
            (len(texts), batch_length),
            dtype=torch.long,
        )

        attention_mask = torch.zeros_like(input_ids)

        for index, tokens in enumerate(tokenized):
            length = len(tokens)

            input_ids[index, :length] = torch.tensor(tokens)
            attention_mask[index, :length] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }


# --------------------------------------------------
# Dummy Reward Model
# --------------------------------------------------

class DummyRewardModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.weight = nn.Parameter(
            torch.tensor(0.01)
        )

        self.bias = nn.Parameter(
            torch.tensor(0.0)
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

        pooled = values.sum(dim=1)

        return pooled * self.weight + self.bias


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def model():
    return DummyRewardModel()


@pytest.fixture
def tokenizer():
    return DummyTokenizer()


@pytest.fixture
def trainer(model, tokenizer):
    return RewardModelTrainer(
        model=model,
        tokenizer=tokenizer,
        learning_rate=1e-3,
        max_length=64,
        gradient_clip=1.0,
    )


@pytest.fixture
def valid_records():
    return [
        {
            "prompt": "Explain AI",
            "chosen": "Artificial intelligence is a technology.",
            "rejected": "No.",
        },
        {
            "prompt": "Explain ML",
            "chosen": "Machine learning learns from data.",
            "rejected": "Unknown.",
        },
    ]


# --------------------------------------------------
# Initialization Tests
# --------------------------------------------------

def test_initialization(trainer, model, tokenizer):
    assert trainer.model is model
    assert trainer.tokenizer is tokenizer
    assert trainer.max_length == 64
    assert trainer.gradient_clip == 1.0
    assert trainer.device.type == "cpu"
    assert isinstance(trainer.training_history, list)


def test_optimizer_is_adamw(trainer):
    assert isinstance(
        trainer.optimizer,
        torch.optim.AdamW,
    )


def test_optimizer_learning_rate(trainer):
    for group in trainer.optimizer.param_groups:
        assert group["lr"] == pytest.approx(1e-3)


@pytest.mark.parametrize(
    "learning_rate",
    [0, -1, -0.001],
)
def test_invalid_learning_rate(
    model,
    tokenizer,
    learning_rate,
):
    with pytest.raises(
        ValueError,
        match="Learning rate must be positive",
    ):
        RewardModelTrainer(
            model=model,
            tokenizer=tokenizer,
            learning_rate=learning_rate,
        )


@pytest.mark.parametrize(
    "max_length",
    [0, -1],
)
def test_invalid_max_length(
    model,
    tokenizer,
    max_length,
):
    with pytest.raises(
        ValueError,
        match="max_length must be positive",
    ):
        RewardModelTrainer(
            model=model,
            tokenizer=tokenizer,
            max_length=max_length,
        )


@pytest.mark.parametrize(
    "gradient_clip",
    [0, -1, -0.5],
)
def test_invalid_gradient_clip(
    model,
    tokenizer,
    gradient_clip,
):
    with pytest.raises(
        ValueError,
        match="gradient_clip must be positive",
    ):
        RewardModelTrainer(
            model=model,
            tokenizer=tokenizer,
            gradient_clip=gradient_clip,
        )


def test_missing_padding_token(model, tokenizer):
    tokenizer.pad_token_id = None

    with pytest.raises(
        ValueError,
        match="Tokenizer must have a pad token",
    ):
        RewardModelTrainer(
            model=model,
            tokenizer=tokenizer,
        )


# --------------------------------------------------
# Input Preparation Tests
# --------------------------------------------------

def test_prepare_inputs(trainer, valid_records):
    inputs = trainer._prepare_inputs(valid_records)

    assert "chosen" in inputs
    assert "rejected" in inputs

    assert "input_ids" in inputs["chosen"]
    assert "attention_mask" in inputs["chosen"]

    assert "input_ids" in inputs["rejected"]
    assert "attention_mask" in inputs["rejected"]


def test_prepare_inputs_returns_tensors(
    trainer,
    valid_records,
):
    inputs = trainer._prepare_inputs(valid_records)

    for group in ("chosen", "rejected"):
        for value in inputs[group].values():
            assert isinstance(value, torch.Tensor)


def test_prepare_inputs_device(
    trainer,
    valid_records,
):
    inputs = trainer._prepare_inputs(valid_records)

    for group in ("chosen", "rejected"):
        for value in inputs[group].values():
            assert value.device == trainer.device


def test_prepare_inputs_batch_size(
    trainer,
    valid_records,
):
    inputs = trainer._prepare_inputs(valid_records)

    assert inputs["chosen"]["input_ids"].shape[0] == 2
    assert inputs["rejected"]["input_ids"].shape[0] == 2


def test_prepare_inputs_tokenizer_called_twice(
    trainer,
    valid_records,
    tokenizer,
):
    trainer._prepare_inputs(valid_records)

    assert len(tokenizer.calls) == 2


def test_prepare_inputs_tokenizer_configuration(
    trainer,
    valid_records,
    tokenizer,
):
    trainer._prepare_inputs(valid_records)

    for call in tokenizer.calls:
        assert call["padding"] is True
        assert call["truncation"] is True
        assert call["max_length"] == 64
        assert call["return_tensors"] == "pt"


def test_prepare_inputs_combines_prompt_and_response(
    trainer,
    tokenizer,
):
    records = [{
        "prompt": "Question",
        "chosen": "Good answer",
        "rejected": "Bad answer",
    }]

    trainer._prepare_inputs(records)

    chosen_text = tokenizer.calls[0]["texts"][0]
    rejected_text = tokenizer.calls[1]["texts"][0]

    assert chosen_text == "Question<eos>Good answer<eos>"
    assert rejected_text == "Question<eos>Bad answer<eos>"


# --------------------------------------------------
# Record Validation Tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_missing_required_field(trainer, field):
    record = {
        "prompt": "Question",
        "chosen": "Good",
        "rejected": "Bad",
    }

    del record[field]

    with pytest.raises(
        ValueError,
        match=f"Missing field '{field}'",
    ):
        trainer._prepare_inputs([record])


@pytest.mark.parametrize(
    "field,value",
    [
        ("prompt", 123),
        ("chosen", None),
        ("rejected", []),
        ("prompt", {}),
        ("chosen", True),
    ],
)
def test_invalid_field_type(
    trainer,
    field,
    value,
):
    record = {
        "prompt": "Question",
        "chosen": "Good",
        "rejected": "Bad",
    }

    record[field] = value

    with pytest.raises(
        TypeError,
        match=f"Field '{field}' must be a string",
    ):
        trainer._prepare_inputs([record])


@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_empty_field(trainer, field):
    record = {
        "prompt": "Question",
        "chosen": "Good",
        "rejected": "Bad",
    }

    record[field] = ""

    with pytest.raises(
        ValueError,
        match=f"Field '{field}' cannot be empty",
    ):
        trainer._prepare_inputs([record])


@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_whitespace_field(trainer, field):
    record = {
        "prompt": "Question",
        "chosen": "Good",
        "rejected": "Bad",
    }

    record[field] = "   \n "

    with pytest.raises(
        ValueError,
        match=f"Field '{field}' cannot be empty",
    ):
        trainer._prepare_inputs([record])


# --------------------------------------------------
# Pairwise Loss Tests
# --------------------------------------------------

def test_compute_loss(trainer):
    chosen_rewards = torch.tensor([2.0, 3.0])
    rejected_rewards = torch.tensor([1.0, 1.0])

    loss = trainer.compute_loss(
        chosen_rewards,
        rejected_rewards,
    )

    expected = torch.nn.functional.softplus(
        torch.tensor([-1.0, -2.0])
    ).mean()

    assert torch.allclose(loss, expected)


def test_compute_loss_returns_scalar(trainer):
    chosen_rewards = torch.tensor([2.0, 3.0])
    rejected_rewards = torch.tensor([1.0, 1.0])

    loss = trainer.compute_loss(
        chosen_rewards,
        rejected_rewards,
    )

    assert loss.ndim == 0


def test_compute_loss_is_finite(trainer):
    chosen_rewards = torch.tensor([2.0, 3.0])
    rejected_rewards = torch.tensor([1.0, 1.0])

    loss = trainer.compute_loss(
        chosen_rewards,
        rejected_rewards,
    )

    assert torch.isfinite(loss)


def test_compute_loss_equal_rewards(trainer):
    rewards = torch.tensor([1.0, 2.0, 3.0])

    loss = trainer.compute_loss(
        rewards,
        rewards,
    )

    assert loss.item() == pytest.approx(0.693147, abs=1e-5)


def test_compute_loss_higher_chosen_rewards(trainer):
    chosen = torch.tensor([10.0, 10.0])
    rejected = torch.tensor([0.0, 0.0])

    loss = trainer.compute_loss(chosen, rejected)

    assert loss.item() < 0.001


def test_compute_loss_lower_chosen_rewards(trainer):
    chosen = torch.tensor([0.0, 0.0])
    rejected = torch.tensor([10.0, 10.0])

    loss = trainer.compute_loss(chosen, rejected)

    assert loss.item() > 9.0


def test_compute_loss_shape_mismatch(trainer):
    chosen = torch.tensor([1.0, 2.0])
    rejected = torch.tensor([1.0])

    with pytest.raises(
        ValueError,
        match="shapes must match",
    ):
        trainer.compute_loss(chosen, rejected)


# --------------------------------------------------
# Train Step Tests
# --------------------------------------------------

def test_train_step_returns_metrics(
    trainer,
    valid_records,
):
    metrics = trainer.train_step(valid_records)

    expected_keys = {
        "loss",
        "preference_accuracy",
        "mean_chosen_reward",
        "mean_rejected_reward",
        "reward_margin",
        "gradient_norm",
    }

    assert set(metrics.keys()) == expected_keys


def test_train_step_metrics_are_finite(
    trainer,
    valid_records,
):
    metrics = trainer.train_step(valid_records)

    for value in metrics.values():
        assert isinstance(value, float)
        assert torch.isfinite(torch.tensor(value))


def test_train_step_loss_is_nonnegative(
    trainer,
    valid_records,
):
    metrics = trainer.train_step(valid_records)

    assert metrics["loss"] >= 0


def test_train_step_preference_accuracy_range(
    trainer,
    valid_records,
):
    metrics = trainer.train_step(valid_records)

    assert 0.0 <= metrics["preference_accuracy"] <= 1.0


def test_train_step_performs_two_forward_passes(
    trainer,
    model,
    valid_records,
):
    trainer.train_step(valid_records)

    assert model.forward_calls == 2


def test_train_step_updates_model_parameters(
    trainer,
    model,
    valid_records,
):
    before = model.weight.detach().clone()

    trainer.train_step(valid_records)

    after = model.weight.detach().clone()

    assert not torch.equal(before, after)


def test_train_step_clears_old_gradients(
    trainer,
    model,
    valid_records,
):
    model.weight.grad = torch.tensor(100.0)

    trainer.train_step(valid_records)

    assert model.weight.grad is not None


def test_train_step_sets_model_training_mode(
    trainer,
    model,
    valid_records,
):
    model.eval()

    trainer.train_step(valid_records)

    assert model.training is True


def test_train_step_empty_batch(trainer):
    with pytest.raises(
        ValueError,
        match="Training batch cannot be empty",
    ):
        trainer.train_step([])


def test_train_step_non_finite_loss(
    trainer,
    valid_records,
    monkeypatch,
):
    monkeypatch.setattr(
        trainer,
        "compute_loss",
        lambda *args: torch.tensor(float("inf")),
    )

    with pytest.raises(
        RuntimeError,
        match="Non-finite reward model loss",
    ):
        trainer.train_step(valid_records)


# --------------------------------------------------
# Gradient Tests
# --------------------------------------------------

def test_train_step_calculates_gradients(
    trainer,
    model,
    valid_records,
):
    trainer.train_step(valid_records)

    assert model.weight.grad is not None
    assert torch.isfinite(model.weight.grad)


def test_gradient_clipping_configuration(trainer):
    assert trainer.gradient_clip == 1.0


def test_gradient_norm_metric(trainer, valid_records):
    metrics = trainer.train_step(valid_records)

    assert metrics["gradient_norm"] >= 0


# --------------------------------------------------
# Epoch Training Tests
# --------------------------------------------------

def test_train_epoch(trainer, valid_records):
    metrics = trainer.train_epoch(
        valid_records,
        batch_size=2,
        shuffle=False,
    )

    assert "loss" in metrics
    assert "preference_accuracy" in metrics


def test_train_epoch_returns_all_metrics(
    trainer,
    valid_records,
):
    metrics = trainer.train_epoch(
        valid_records,
        batch_size=2,
        shuffle=False,
    )

    expected_keys = {
        "loss",
        "preference_accuracy",
        "mean_chosen_reward",
        "mean_rejected_reward",
        "reward_margin",
        "gradient_norm",
    }

    assert set(metrics.keys()) == expected_keys


def test_train_epoch_single_batch(
    trainer,
    valid_records,
):
    metrics = trainer.train_epoch(
        valid_records,
        batch_size=2,
        shuffle=False,
    )

    assert all(
        torch.isfinite(torch.tensor(value))
        for value in metrics.values()
    )


def test_train_epoch_multiple_batches(
    trainer,
    valid_records,
):
    records = valid_records * 3

    metrics = trainer.train_epoch(
        records,
        batch_size=2,
        shuffle=False,
    )

    assert isinstance(metrics, dict)


@pytest.mark.parametrize(
    "batch_size",
    [0, -1],
)
def test_invalid_batch_size(
    trainer,
    valid_records,
    batch_size,
):
    with pytest.raises(
        ValueError,
        match="batch_size must be positive",
    ):
        trainer.train_epoch(
            valid_records,
            batch_size=batch_size,
        )


def test_empty_training_dataset_without_shuffle(trainer):
    with pytest.raises(
        ValueError,
        match="Training dataset is empty",
    ):
        trainer.train_epoch(
            [],
            batch_size=2,
            shuffle=False,
        )


def test_training_history_updated(
    trainer,
    valid_records,
):
    assert len(trainer.training_history) == 0

    trainer.train_epoch(
        valid_records,
        batch_size=2,
        shuffle=False,
    )

    assert len(trainer.training_history) == 1


def test_training_history_contains_metrics(
    trainer,
    valid_records,
):
    trainer.train_epoch(
        valid_records,
        batch_size=2,
        shuffle=False,
    )

    history_entry = trainer.training_history[0]

    assert "loss" in history_entry
    assert "preference_accuracy" in history_entry


def test_training_history_multiple_epochs(
    trainer,
    valid_records,
):
    trainer.train_epoch(
        valid_records,
        batch_size=2,
        shuffle=False,
    )

    trainer.train_epoch(
        valid_records,
        batch_size=2,
        shuffle=False,
    )

    assert len(trainer.training_history) == 2


# --------------------------------------------------
# Checkpoint Tests
# --------------------------------------------------

def test_save_checkpoint(
    trainer,
    tmp_path,
):
    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
        epoch=1,
    )

    assert checkpoint_path.exists()


def test_save_checkpoint_creates_parent_directories(
    trainer,
    tmp_path,
):
    checkpoint_path = (
        tmp_path
        / "nested"
        / "directory"
        / "checkpoint.pt"
    )

    trainer.save_checkpoint(
        str(checkpoint_path),
        epoch=2,
    )

    assert checkpoint_path.exists()


def test_checkpoint_contents(
    trainer,
    tmp_path,
):
    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
        epoch=3,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["epoch"] == 3
    assert "model_state_dict" in checkpoint
    assert "optimizer_state_dict" in checkpoint
    assert "training_history" in checkpoint


def test_checkpoint_model_state(
    trainer,
    model,
    tmp_path,
):
    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    saved_state = checkpoint["model_state_dict"]
    current_state = model.state_dict()

    for key in current_state:
        assert torch.equal(
            saved_state[key],
            current_state[key],
        )


def test_checkpoint_training_history(
    trainer,
    valid_records,
    tmp_path,
):
    trainer.train_epoch(
        valid_records,
        batch_size=2,
        shuffle=False,
    )

    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
        epoch=1,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert len(checkpoint["training_history"]) == 1


def test_checkpoint_epoch_value(
    trainer,
    tmp_path,
):
    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
        epoch=10,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["epoch"] == 10


# --------------------------------------------------
# Device Tests
# --------------------------------------------------

def test_trainer_device_is_cpu(trainer):
    assert trainer.device == torch.device("cpu")


def test_inputs_remain_on_cpu(
    trainer,
    valid_records,
):
    inputs = trainer._prepare_inputs(valid_records)

    assert inputs["chosen"]["input_ids"].device.type == "cpu"
    assert inputs["rejected"]["input_ids"].device.type == "cpu"
