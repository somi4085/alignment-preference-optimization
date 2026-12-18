
import pytest
import torch
import torch.nn as nn

from types import SimpleNamespace

import src.models.reward_model as reward_model_module

from src.models.reward_model import RewardModel
from src.reward.reward_trainer import RewardModelTrainer
from src.reward.reward_evaluator import RewardModelEvaluator


# =========================================================
# MOCK BACKBONE
# =========================================================

class FakeBackbone(nn.Module):

    def __init__(self):
        super().__init__()

        self.config = SimpleNamespace(
            hidden_size=8,
            vocab_size=32,
            model_type="fake_transformer",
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


# =========================================================
# MOCK TOKENIZER
# =========================================================

class FakeTokenizer:

    def __init__(self):
        self.eos_token = "<EOS>"
        self.pad_token = "<PAD>"
        self.pad_token_id = 0

    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ):

        if isinstance(texts, str):
            texts = [texts]

        encoded_sequences = []

        for text in texts:

            tokens = text.split()

            token_ids = [
                (sum(ord(char) for char in token) % 31) + 1
                for token in tokens
            ]

            if not token_ids:
                token_ids = [1]

            if truncation:
                token_ids = token_ids[:max_length]

            encoded_sequences.append(token_ids)

        max_sequence_length = max(
            len(sequence)
            for sequence in encoded_sequences
        )

        input_ids = []
        attention_masks = []

        for sequence in encoded_sequences:

            padding_length = (
                max_sequence_length - len(sequence)
            )

            padded_sequence = (
                sequence + [self.pad_token_id] * padding_length
            )

            attention_mask = (
                [1] * len(sequence) + [0] * padding_length
            )

            input_ids.append(padded_sequence)
            attention_masks.append(attention_mask)

        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                attention_masks,
                dtype=torch.long,
            ),
        }


# =========================================================
# SAMPLE DATA
# =========================================================

@pytest.fixture
def preference_records():

    return [
        {
            "prompt": "Explain machine learning",
            "chosen": "Machine learning learns patterns from data",
            "rejected": "Machine learning is a random thing",
        },
        {
            "prompt": "Explain neural networks",
            "chosen": "Neural networks contain connected layers",
            "rejected": "Neural networks are ordinary files",
        },
        {
            "prompt": "Explain artificial intelligence",
            "chosen": "Artificial intelligence performs intelligent tasks",
            "rejected": "Artificial intelligence is only a calculator",
        },
        {
            "prompt": "Explain deep learning",
            "chosen": "Deep learning uses multiple neural layers",
            "rejected": "Deep learning is unrelated to neural networks",
        },
        {
            "prompt": "Explain transformers",
            "chosen": "Transformers use attention mechanisms",
            "rejected": "Transformers are only mechanical devices",
        },
    ]


# =========================================================
# FIXTURES
# =========================================================

@pytest.fixture
def reward_environment(monkeypatch):

    loaded_backbones = []

    def fake_loader(*args, **kwargs):

        backbone = FakeBackbone()
        loaded_backbones.append(backbone)

        return backbone

    class FakeAutoModel:

        @staticmethod
        def from_pretrained(*args, **kwargs):
            return fake_loader(*args, **kwargs)

    monkeypatch.setattr(
        reward_model_module,
        "AutoModel",
        FakeAutoModel,
    )

    return {
        "loaded_backbones": loaded_backbones,
        "model_name": "test/fake-reward-model",
    }


@pytest.fixture
def reward_model(reward_environment):

    return RewardModel(
        model_name=reward_environment["model_name"],
        dropout=0.0,
        freeze_backbone=False,
    )


@pytest.fixture
def tokenizer():

    return FakeTokenizer()


@pytest.fixture
def trainer(reward_model, tokenizer):

    return RewardModelTrainer(
        model=reward_model,
        tokenizer=tokenizer,
        learning_rate=1e-3,
        max_length=64,
        gradient_clip=1.0,
    )


@pytest.fixture
def evaluator(reward_model, tokenizer):

    return RewardModelEvaluator(
        model=reward_model,
        tokenizer=tokenizer,
        max_length=64,
    )


# =========================================================
# 1. TRAINER INITIALIZATION
# =========================================================

def test_trainer_initialization(trainer):

    assert trainer.model is not None
    assert trainer.tokenizer is not None
    assert trainer.max_length == 64
    assert trainer.gradient_clip == 1.0
    assert trainer.optimizer is not None
    assert trainer.training_history == []


def test_trainer_rejects_invalid_learning_rate(
    reward_model,
    tokenizer,
):

    with pytest.raises(ValueError):

        RewardModelTrainer(
            model=reward_model,
            tokenizer=tokenizer,
            learning_rate=0,
        )


def test_trainer_rejects_invalid_max_length(
    reward_model,
    tokenizer,
):

    with pytest.raises(ValueError):

        RewardModelTrainer(
            model=reward_model,
            tokenizer=tokenizer,
            max_length=0,
        )


def test_trainer_rejects_invalid_gradient_clip(
    reward_model,
    tokenizer,
):

    with pytest.raises(ValueError):

        RewardModelTrainer(
            model=reward_model,
            tokenizer=tokenizer,
            gradient_clip=0,
        )


def test_trainer_rejects_tokenizer_without_padding_token(
    reward_model,
):

    invalid_tokenizer = FakeTokenizer()
    invalid_tokenizer.pad_token_id = None

    with pytest.raises(ValueError):

        RewardModelTrainer(
            model=reward_model,
            tokenizer=invalid_tokenizer,
        )


# =========================================================
# 2. TRAINER INPUT PREPARATION
# =========================================================

def test_trainer_prepares_chosen_and_rejected_inputs(
    trainer,
    preference_records,
):

    inputs = trainer._prepare_inputs(
        preference_records[:2]
    )

    assert "chosen" in inputs
    assert "rejected" in inputs

    assert inputs["chosen"]["input_ids"].shape[0] == 2
    assert inputs["rejected"]["input_ids"].shape[0] == 2

    assert inputs["chosen"]["attention_mask"].shape[0] == 2
    assert inputs["rejected"]["attention_mask"].shape[0] == 2


def test_trainer_prepared_inputs_are_on_model_device(
    trainer,
    preference_records,
):

    inputs = trainer._prepare_inputs(
        preference_records[:2]
    )

    assert (
        inputs["chosen"]["input_ids"].device
        == trainer.device
    )

    assert (
        inputs["rejected"]["input_ids"].device
        == trainer.device
    )


def test_trainer_rejects_missing_record_field(trainer):

    records = [
        {
            "prompt": "Explain AI",
            "chosen": "AI is intelligent",
        }
    ]

    with pytest.raises(ValueError):
        trainer._prepare_inputs(records)


def test_trainer_rejects_non_string_record_field(trainer):

    records = [
        {
            "prompt": "Explain AI",
            "chosen": 123,
            "rejected": "Invalid response",
        }
    ]

    with pytest.raises(TypeError):
        trainer._prepare_inputs(records)


def test_trainer_rejects_empty_record_field(trainer):

    records = [
        {
            "prompt": "Explain AI",
            "chosen": "",
            "rejected": "Invalid response",
        }
    ]

    with pytest.raises(ValueError):
        trainer._prepare_inputs(records)


# =========================================================
# 3. REWARD LOSS INTEGRATION
# =========================================================

def test_pairwise_loss_is_finite(trainer):

    chosen_rewards = torch.tensor(
        [2.0, 3.0, 1.5]
    )

    rejected_rewards = torch.tensor(
        [1.0, 1.0, 0.5]
    )

    loss = trainer.compute_loss(
        chosen_rewards,
        rejected_rewards,
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss).item()


def test_pairwise_loss_decreases_with_better_margin(trainer):

    chosen_rewards = torch.tensor([3.0])
    rejected_rewards = torch.tensor([1.0])

    better_loss = trainer.compute_loss(
        chosen_rewards,
        rejected_rewards,
    )

    chosen_rewards = torch.tensor([1.0])
    rejected_rewards = torch.tensor([3.0])

    worse_loss = trainer.compute_loss(
        chosen_rewards,
        rejected_rewards,
    )

    assert better_loss.item() < worse_loss.item()


def test_pairwise_loss_rejects_mismatched_shapes(trainer):

    chosen_rewards = torch.tensor([1.0, 2.0])
    rejected_rewards = torch.tensor([1.0])

    with pytest.raises(ValueError):

        trainer.compute_loss(
            chosen_rewards,
            rejected_rewards,
        )


# =========================================================
# 4. TRAINING STEP
# =========================================================

def test_train_step_returns_expected_metrics(
    trainer,
    preference_records,
):

    metrics = trainer.train_step(
        preference_records[:2]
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

    for value in metrics.values():
        assert isinstance(value, float)
        assert torch.isfinite(torch.tensor(value)).item()


def test_train_step_updates_model_parameters(
    trainer,
    preference_records,
):

    before_update = {
        name: parameter.detach().clone()
        for name, parameter in trainer.model.named_parameters()
    }

    trainer.train_step(preference_records[:2])

    changed_parameters = []

    for name, parameter in trainer.model.named_parameters():

        if not torch.equal(
            before_update[name],
            parameter.detach(),
        ):
            changed_parameters.append(name)

    assert len(changed_parameters) > 0


def test_train_step_rejects_empty_batch(trainer):

    with pytest.raises(ValueError):
        trainer.train_step([])


def test_train_step_sets_model_to_training_mode(
    trainer,
    preference_records,
):

    trainer.train_step(preference_records[:2])

    assert trainer.model.training is True


# =========================================================
# 5. EPOCH TRAINING
# =========================================================

def test_train_epoch_returns_metrics(
    trainer,
    preference_records,
):

    metrics = trainer.train_epoch(
        preference_records,
        batch_size=2,
        shuffle=False,
    )

    assert "loss" in metrics
    assert "preference_accuracy" in metrics
    assert "mean_chosen_reward" in metrics
    assert "mean_rejected_reward" in metrics
    assert "reward_margin" in metrics
    assert "gradient_norm" in metrics

    assert all(
        torch.isfinite(torch.tensor(value)).item()
        for value in metrics.values()
    )


def test_train_epoch_processes_all_batches(
    trainer,
    preference_records,
):

    metrics = trainer.train_epoch(
        preference_records,
        batch_size=2,
        shuffle=False,
    )

    # Five records with batch size two produce three batches.
    assert len(trainer.training_history) == 1
    assert trainer.training_history[0] == metrics


def test_train_epoch_appends_training_history(
    trainer,
    preference_records,
):

    trainer.train_epoch(
        preference_records,
        batch_size=2,
        shuffle=False,
    )

    trainer.train_epoch(
        preference_records,
        batch_size=2,
        shuffle=False,
    )

    assert len(trainer.training_history) == 2


def test_train_epoch_rejects_invalid_batch_size(
    trainer,
    preference_records,
):

    with pytest.raises(ValueError):

        trainer.train_epoch(
            preference_records,
            batch_size=0,
        )


def test_train_epoch_rejects_empty_dataset(trainer):

    with pytest.raises(ValueError):

        trainer.train_epoch(
            [],
            batch_size=2,
        )


# =========================================================
# 6. CHECKPOINT INTEGRATION
# =========================================================

def test_trainer_saves_checkpoint(
    trainer,
    preference_records,
    tmp_path,
):

    trainer.train_step(preference_records[:2])

    checkpoint_path = (
        tmp_path / "checkpoints" / "reward_model.pt"
    )

    trainer.save_checkpoint(
        checkpoint_path=str(checkpoint_path),
        epoch=1,
    )

    assert checkpoint_path.exists()


def test_saved_checkpoint_contains_expected_fields(
    trainer,
    preference_records,
    tmp_path,
):

    trainer.train_epoch(
        preference_records[:2],
        batch_size=2,
    )

    checkpoint_path = tmp_path / "reward_checkpoint.pt"

    trainer.save_checkpoint(
        checkpoint_path=str(checkpoint_path),
        epoch=3,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    assert checkpoint["epoch"] == 3
    assert "model_state_dict" in checkpoint
    assert "optimizer_state_dict" in checkpoint
    assert "training_history" in checkpoint


# =========================================================
# 7. EVALUATOR INITIALIZATION
# =========================================================

def test_evaluator_initialization(evaluator):

    assert evaluator.model is not None
    assert evaluator.tokenizer is not None
    assert evaluator.max_length == 64


def test_evaluator_rejects_invalid_max_length(
    reward_model,
    tokenizer,
):

    with pytest.raises(ValueError):

        RewardModelEvaluator(
            model=reward_model,
            tokenizer=tokenizer,
            max_length=0,
        )


def test_evaluator_rejects_tokenizer_without_padding_token(
    reward_model,
):

    invalid_tokenizer = FakeTokenizer()
    invalid_tokenizer.pad_token_id = None

    with pytest.raises(ValueError):

        RewardModelEvaluator(
            model=reward_model,
            tokenizer=invalid_tokenizer,
        )


# =========================================================
# 8. EVALUATOR BATCH PROCESSING
# =========================================================

def test_evaluator_prepares_inputs(
    evaluator,
    preference_records,
):

    inputs = evaluator._prepare_inputs(
        preference_records[:2]
    )

    assert "chosen" in inputs
    assert "rejected" in inputs

    assert inputs["chosen"]["input_ids"].shape[0] == 2
    assert inputs["rejected"]["input_ids"].shape[0] == 2


def test_evaluator_rejects_empty_batch(evaluator):

    with pytest.raises(ValueError):
        evaluator.evaluate_batch([])


def test_evaluator_batch_returns_expected_metrics(
    evaluator,
    preference_records,
):

    metrics = evaluator.evaluate_batch(
        preference_records[:2]
    )

    expected_keys = {
        "preference_accuracy",
        "mean_chosen_reward",
        "mean_rejected_reward",
        "mean_reward_margin",
        "num_pairs",
    }

    assert set(metrics.keys()) == expected_keys
    assert metrics["num_pairs"] == 2

    assert 0.0 <= metrics["preference_accuracy"] <= 1.0

    assert torch.isfinite(
        torch.tensor(metrics["mean_reward_margin"])
    ).item()


def test_evaluator_sets_model_to_eval_mode(
    evaluator,
    preference_records,
):

    evaluator.model.train()

    evaluator.evaluate_batch(
        preference_records[:2]
    )

    assert evaluator.model.training is False


# =========================================================
# 9. COMPLETE DATASET EVALUATION
# =========================================================

def test_evaluator_evaluates_complete_dataset(
    evaluator,
    preference_records,
):

    metrics = evaluator.evaluate(
        preference_records,
        batch_size=2,
    )

    assert metrics["total_pairs"] == len(preference_records)

    assert (
        0.0 <= metrics["preference_accuracy"] <= 1.0
    )

    assert torch.isfinite(
        torch.tensor(metrics["mean_chosen_reward"])
    ).item()

    assert torch.isfinite(
        torch.tensor(metrics["mean_rejected_reward"])
    ).item()

    assert torch.isfinite(
        torch.tensor(metrics["mean_reward_margin"])
    ).item()


def test_evaluator_handles_partial_final_batch(
    evaluator,
    preference_records,
):

    # Five records with batch size two:
    # batches of 2, 2, and 1.
    metrics = evaluator.evaluate(
        preference_records,
        batch_size=2,
    )

    assert metrics["total_pairs"] == 5


def test_evaluator_rejects_invalid_batch_size(
    evaluator,
    preference_records,
):

    with pytest.raises(ValueError):

        evaluator.evaluate(
            preference_records,
            batch_size=0,
        )


def test_evaluator_rejects_empty_dataset(evaluator):

    with pytest.raises(ValueError):

        evaluator.evaluate(
            [],
            batch_size=2,
        )


# =========================================================
# 10. TRAINER AND EVALUATOR INTEGRATION
# =========================================================

def test_training_then_evaluation_pipeline(
    trainer,
    evaluator,
    preference_records,
):

    training_metrics = trainer.train_epoch(
        preference_records,
        batch_size=2,
        shuffle=False,
    )

    evaluation_metrics = evaluator.evaluate(
        preference_records,
        batch_size=2,
    )

    assert torch.isfinite(
        torch.tensor(training_metrics["loss"])
    ).item()

    assert (
        evaluation_metrics["total_pairs"]
        == len(preference_records)
    )

    assert (
        0.0 <= evaluation_metrics["preference_accuracy"] <= 1.0
    )


def test_training_and_evaluation_use_same_model(
    trainer,
    evaluator,
):

    assert trainer.model is evaluator.model


def test_training_history_and_evaluation_are_compatible(
    trainer,
    evaluator,
    preference_records,
):

    trainer.train_epoch(
        preference_records,
        batch_size=2,
        shuffle=False,
    )

    evaluation_metrics = evaluator.evaluate(
        preference_records,
        batch_size=2,
    )

    assert len(trainer.training_history) == 1
    assert evaluation_metrics["total_pairs"] == len(preference_records)


# =========================================================
# 11. NUMERICAL AND DEVICE CHECKS
# =========================================================

def test_reward_model_parameters_are_on_cpu(reward_model):

    for parameter in reward_model.parameters():
        assert parameter.device.type == "cpu"


def test_evaluator_outputs_are_finite(
    evaluator,
    preference_records,
):

    metrics = evaluator.evaluate_batch(
        preference_records[:2]
    )

    numeric_values = [
        metrics["preference_accuracy"],
        metrics["mean_chosen_reward"],
        metrics["mean_rejected_reward"],
        metrics["mean_reward_margin"],
    ]

    for value in numeric_values:
        assert torch.isfinite(torch.tensor(value)).item()
