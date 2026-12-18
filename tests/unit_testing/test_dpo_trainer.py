
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from src.dpo.dpo_trainer import DPOTrainer


# ==========================================================
# Dummy Tokenizer
# ==========================================================

class DummyTokenizer:

    def __init__(self):

        self.pad_token_id = 0
        self.padding_side = "right"
        self.bos_token_id = 1

    def encode(self, text, add_special_tokens=True):

        ids = [
            (ord(char) % 50) + 2
            for char in text
        ]

        if add_special_tokens:
            ids = [self.bos_token_id] + ids

        return ids

    def __call__(
        self,
        texts,
        padding=False,
        truncation=False,
        max_length=None,
        return_tensors=None,
        add_special_tokens=True,
    ):

        if isinstance(texts, str):
            texts = [texts]

        encoded = [
            self.encode(
                text,
                add_special_tokens=add_special_tokens,
            )
            for text in texts
        ]

        if truncation and max_length is not None:
            encoded = [
                ids[:max_length]
                for ids in encoded
            ]

        if padding is True:

            max_size = max(len(ids) for ids in encoded)

            padded_ids = []
            attention_masks = []

            for ids in encoded:

                padding_length = max_size - len(ids)

                if self.padding_side == "right":

                    padded_ids.append(
                        ids + [self.pad_token_id] * padding_length
                    )

                    attention_masks.append(
                        [1] * len(ids) + [0] * padding_length
                    )

                else:

                    padded_ids.append(
                        [self.pad_token_id] * padding_length + ids
                    )

                    attention_masks.append(
                        [0] * padding_length + [1] * len(ids)
                    )

            encoded = padded_ids
            masks = attention_masks

        else:

            masks = [
                [1] * len(ids)
                for ids in encoded
            ]

        if return_tensors == "pt":

            encoded = torch.tensor(
                encoded,
                dtype=torch.long,
            )

            masks = torch.tensor(
                masks,
                dtype=torch.long,
            )

        return {
            "input_ids": encoded,
            "attention_mask": masks,
        }


# ==========================================================
# Dummy Causal Language Model
# ==========================================================

class DummyCausalLM(nn.Module):

    def __init__(
        self,
        vocab_size=64,
        hidden_size=16,
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            hidden_size,
        )

        self.linear = nn.Linear(
            hidden_size,
            vocab_size,
        )

    def forward(
        self,
        input_ids,
        attention_mask=None,
        return_dict=True,
    ):

        embeddings = self.embedding(input_ids)

        logits = self.linear(embeddings)

        return SimpleNamespace(
            logits=logits
        )


# ==========================================================
# Fixtures
# ==========================================================

@pytest.fixture
def tokenizer():

    return DummyTokenizer()


@pytest.fixture
def policy_model():

    torch.manual_seed(42)

    return DummyCausalLM()


@pytest.fixture
def reference_model():

    torch.manual_seed(100)

    return DummyCausalLM()


@pytest.fixture
def trainer(
    policy_model,
    reference_model,
    tokenizer,
):

    return DPOTrainer(
        policy_model=policy_model,
        reference_model=reference_model,
        tokenizer=tokenizer,
    )


@pytest.fixture
def sample_records():

    return [
        {
            "prompt": "What is AI?",
            "chosen": "AI is artificial intelligence.",
            "rejected": "AI is a fruit.",
        },
        {
            "prompt": "What is Python?",
            "chosen": "Python is a programming language.",
            "rejected": "Python is a database.",
        },
        {
            "prompt": "Explain ML.",
            "chosen": "ML means machine learning.",
            "rejected": "ML means manual loading.",
        },
        {
            "prompt": "What is a neural network?",
            "chosen": "It is a computational model.",
            "rejected": "It is a spreadsheet.",
        },
    ]


# ==========================================================
# Initialization Tests
# ==========================================================

def test_trainer_initialization(trainer):

    assert trainer.policy_model is not None
    assert trainer.reference_model is not None
    assert trainer.tokenizer is not None


def test_default_configuration(trainer):

    assert trainer.max_length == 512
    assert trainer.max_grad_norm == 1.0
    assert trainer.gradient_accumulation_steps == 1


def test_default_optimizer_steps(trainer):

    assert trainer.optimizer_steps == 0


def test_training_history_initially_empty(trainer):

    assert trainer.training_history == []


def test_policy_model_device_detected(trainer):

    expected = next(
        trainer.policy_model.parameters()
    ).device

    assert trainer.device == expected


def test_reference_model_is_frozen(trainer):

    assert all(
        not parameter.requires_grad
        for parameter in trainer.reference_model.parameters()
    )


def test_reference_model_is_in_eval_mode(trainer):

    assert trainer.reference_model.training is False


def test_policy_model_parameters_remain_trainable(trainer):

    assert any(
        parameter.requires_grad
        for parameter in trainer.policy_model.parameters()
    )


def test_optimizer_contains_only_policy_parameters(trainer):

    optimizer_parameters = {
        id(parameter)
        for group in trainer.optimizer.param_groups
        for parameter in group["params"]
    }

    policy_parameters = {
        id(parameter)
        for parameter in trainer.policy_model.parameters()
        if parameter.requires_grad
    }

    assert optimizer_parameters == policy_parameters


def test_invalid_learning_rate_raises_error(
    policy_model,
    reference_model,
    tokenizer,
):

    with pytest.raises(ValueError):
        DPOTrainer(
            policy_model,
            reference_model,
            tokenizer,
            learning_rate=0,
        )


def test_negative_learning_rate_raises_error(
    policy_model,
    reference_model,
    tokenizer,
):

    with pytest.raises(ValueError):
        DPOTrainer(
            policy_model,
            reference_model,
            tokenizer,
            learning_rate=-1e-5,
        )


def test_invalid_max_length_raises_error(
    policy_model,
    reference_model,
    tokenizer,
):

    with pytest.raises(ValueError):
        DPOTrainer(
            policy_model,
            reference_model,
            tokenizer,
            max_length=0,
        )


def test_invalid_max_grad_norm_raises_error(
    policy_model,
    reference_model,
    tokenizer,
):

    with pytest.raises(ValueError):
        DPOTrainer(
            policy_model,
            reference_model,
            tokenizer,
            max_grad_norm=0,
        )


def test_invalid_gradient_accumulation_steps(
    policy_model,
    reference_model,
    tokenizer,
):

    with pytest.raises(ValueError):
        DPOTrainer(
            policy_model,
            reference_model,
            tokenizer,
            gradient_accumulation_steps=0,
        )


def test_tokenizer_without_padding_raises_error(
    policy_model,
    reference_model,
):

    tokenizer = DummyTokenizer()
    tokenizer.pad_token_id = None

    with pytest.raises(ValueError, match="pad token"):
        DPOTrainer(
            policy_model,
            reference_model,
            tokenizer,
        )


def test_policy_without_trainable_parameters_raises_error(
    reference_model,
    tokenizer,
):

    policy = DummyCausalLM()

    for parameter in policy.parameters():
        parameter.requires_grad = False

    with pytest.raises(ValueError, match="no trainable parameters"):
        DPOTrainer(
            policy,
            reference_model,
            tokenizer,
        )


# ==========================================================
# Record Validation Tests
# ==========================================================

def test_valid_records_pass_validation(
    trainer,
    sample_records,
):

    trainer._validate_records(sample_records)


def test_empty_records_raise_error(trainer):

    with pytest.raises(ValueError, match="cannot be empty"):
        trainer._validate_records([])


def test_non_dictionary_record_raises_error(trainer):

    with pytest.raises(TypeError):
        trainer._validate_records(["invalid"])


@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_missing_required_field_raises_error(
    trainer,
    sample_records,
    field,
):

    record = sample_records[0].copy()
    del record[field]

    with pytest.raises(ValueError, match="Missing field"):
        trainer._validate_records([record])


@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_non_string_field_raises_error(
    trainer,
    sample_records,
    field,
):

    record = sample_records[0].copy()
    record[field] = 123

    with pytest.raises(TypeError, match="must be a string"):
        trainer._validate_records([record])


@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_empty_field_raises_error(
    trainer,
    sample_records,
    field,
):

    record = sample_records[0].copy()
    record[field] = "   "

    with pytest.raises(ValueError, match="cannot be empty"):
        trainer._validate_records([record])


def test_identical_chosen_and_rejected_raises_error(trainer):

    records = [
        {
            "prompt": "Question",
            "chosen": "Same answer",
            "rejected": "Same answer",
        }
    ]

    with pytest.raises(ValueError, match="identical"):
        trainer._validate_records(records)


# ==========================================================
# Tokenization Tests
# ==========================================================

def test_tokenize_pair_returns_expected_keys(
    trainer,
):

    result = trainer._tokenize_pair(
        ["Hello"],
        ["World"],
    )

    assert set(result.keys()) == {
        "input_ids",
        "attention_mask",
        "labels",
    }


def test_tokenize_pair_returns_tensors(trainer):

    result = trainer._tokenize_pair(
        ["Hello"],
        ["World"],
    )

    assert isinstance(result["input_ids"], torch.Tensor)
    assert isinstance(result["attention_mask"], torch.Tensor)
    assert isinstance(result["labels"], torch.Tensor)


def test_tokenize_pair_returns_two_dimensional_tensors(trainer):

    result = trainer._tokenize_pair(
        ["Hello", "Hi"],
        ["World", "There"],
    )

    assert result["input_ids"].ndim == 2
    assert result["attention_mask"].ndim == 2
    assert result["labels"].ndim == 2


def test_tokenize_pair_masks_prompt_tokens(trainer):

    prompts = ["Hello"]
    responses = ["World"]

    result = trainer._tokenize_pair(
        prompts,
        responses,
    )

    prompt_length = len(
        trainer.tokenizer.encode("Hello")
    )

    assert torch.all(
        result["labels"][0, :prompt_length] == -100
    )


def test_tokenize_pair_preserves_response_tokens(trainer):

    result = trainer._tokenize_pair(
        ["Hello"],
        ["World"],
    )

    assert torch.any(
        result["labels"] != -100
    )


def test_tokenize_pair_attention_mask_contains_valid_values(trainer):

    result = trainer._tokenize_pair(
        ["Hello", "Hi"],
        ["World", "There"],
    )

    assert torch.all(
        (result["attention_mask"] == 0)
        | (result["attention_mask"] == 1)
    )


def test_tokenize_pair_masks_padding_tokens(trainer):

    result = trainer._tokenize_pair(
        ["A", "A much longer prompt"],
        ["B", "A much longer response"],
    )

    padding_mask = result["attention_mask"] == 0

    assert torch.all(
        result["labels"][padding_mask] == -100
    )


def test_tokenize_pair_restores_original_padding_side(
    trainer,
):

    trainer.tokenizer.padding_side = "left"

    trainer._tokenize_pair(
        ["Hello"],
        ["World"],
    )

    assert trainer.tokenizer.padding_side == "left"


def test_tokenize_pair_uses_policy_device(trainer):

    result = trainer._tokenize_pair(
        ["Hello"],
        ["World"],
    )

    assert result["input_ids"].device == trainer.device
    assert result["attention_mask"].device == trainer.device
    assert result["labels"].device == trainer.device


def test_tokenize_pair_rejects_no_response_tokens(trainer):

    trainer.max_length = 4

    with pytest.raises(ValueError, match="no valid response tokens"):
        trainer._tokenize_pair(
            ["A very long prompt"],
            ["Response"],
        )


# ==========================================================
# Sequence Log Probability Tests
# ==========================================================

def test_sequence_logps_returns_tensor(trainer):

    batch = trainer._tokenize_pair(
        ["Hello"],
        ["World"],
    )

    result = trainer._get_sequence_logps(
        trainer.policy_model,
        batch,
    )

    assert isinstance(result, torch.Tensor)


def test_sequence_logps_shape(trainer):

    batch = trainer._tokenize_pair(
        ["Hello", "Hi"],
        ["World", "There"],
    )

    result = trainer._get_sequence_logps(
        trainer.policy_model,
        batch,
    )

    assert result.shape == (2,)


def test_sequence_logps_are_finite(trainer):

    batch = trainer._tokenize_pair(
        ["Hello", "Hi"],
        ["World", "There"],
    )

    result = trainer._get_sequence_logps(
        trainer.policy_model,
        batch,
    )

    assert torch.isfinite(result).all()


def test_sequence_logps_supports_gradient_flow(trainer):

    batch = trainer._tokenize_pair(
        ["Hello"],
        ["World"],
    )

    result = trainer._get_sequence_logps(
        trainer.policy_model,
        batch,
    )

    result.sum().backward()

    assert any(
        parameter.grad is not None
        for parameter in trainer.policy_model.parameters()
    )


def test_reference_sequence_logps_without_gradient(trainer):

    batch = trainer._tokenize_pair(
        ["Hello"],
        ["World"],
    )

    with torch.no_grad():

        result = trainer._get_sequence_logps(
            trainer.reference_model,
            batch,
        )

    assert result.requires_grad is False


# ==========================================================
# Batch Log Probability Tests
# ==========================================================

def test_compute_batch_logps_returns_expected_keys(
    trainer,
    sample_records,
):

    result = trainer.compute_batch_logps(sample_records)

    assert set(result.keys()) == {
        "policy_chosen_logps",
        "policy_rejected_logps",
        "reference_chosen_logps",
        "reference_rejected_logps",
    }


def test_compute_batch_logps_returns_correct_shapes(
    trainer,
    sample_records,
):

    result = trainer.compute_batch_logps(sample_records)

    for tensor in result.values():
        assert tensor.shape == (len(sample_records),)


def test_compute_batch_logps_returns_finite_values(
    trainer,
    sample_records,
):

    result = trainer.compute_batch_logps(sample_records)

    for tensor in result.values():
        assert torch.isfinite(tensor).all()


def test_policy_logps_have_gradient(trainer, sample_records):

    result = trainer.compute_batch_logps(sample_records)

    assert result["policy_chosen_logps"].requires_grad
    assert result["policy_rejected_logps"].requires_grad


def test_reference_logps_do_not_have_gradient(
    trainer,
    sample_records,
):

    result = trainer.compute_batch_logps(sample_records)

    assert not result["reference_chosen_logps"].requires_grad
    assert not result["reference_rejected_logps"].requires_grad


def test_compute_batch_logps_keeps_reference_frozen(
    trainer,
    sample_records,
):

    trainer.compute_batch_logps(sample_records)

    assert all(
        parameter.requires_grad is False
        for parameter in trainer.reference_model.parameters()
    )


# ==========================================================
# Train Step Tests
# ==========================================================

def test_train_step_returns_expected_metrics(
    trainer,
    sample_records,
):

    result = trainer.train_step(sample_records)

    assert set(result.keys()) == {
        "loss",
        "preference_accuracy",
        "mean_chosen_reward",
        "mean_rejected_reward",
        "mean_reward_margin",
        "gradient_norm",
    }


def test_train_step_metrics_are_finite(
    trainer,
    sample_records,
):

    result = trainer.train_step(sample_records)

    for value in result.values():
        assert torch.isfinite(torch.tensor(value))


def test_train_step_updates_policy_parameters(
    trainer,
    sample_records,
):

    before = [
        parameter.detach().clone()
        for parameter in trainer.policy_model.parameters()
    ]

    trainer.train_step(sample_records)

    after = list(
        trainer.policy_model.parameters()
    )

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )


def test_train_step_does_not_update_reference_model(
    trainer,
    sample_records,
):

    before = [
        parameter.detach().clone()
        for parameter in trainer.reference_model.parameters()
    ]

    trainer.train_step(sample_records)

    after = list(
        trainer.reference_model.parameters()
    )

    assert all(
        torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )


def test_train_step_increments_optimizer_steps(
    trainer,
    sample_records,
):

    trainer.train_step(sample_records)

    assert trainer.optimizer_steps == 1


def test_train_step_empty_records_raises_error(trainer):

    with pytest.raises(ValueError):
        trainer.train_step([])


def test_train_step_sets_policy_to_training_mode(
    trainer,
    sample_records,
):

    trainer.policy_model.eval()

    trainer.train_step(sample_records)

    assert trainer.policy_model.training is True


def test_train_step_keeps_reference_in_eval_mode(
    trainer,
    sample_records,
):

    trainer.reference_model.train()

    trainer.train_step(sample_records)

    assert trainer.reference_model.training is False


def test_train_step_with_optimizer_step_disabled(
    trainer,
    sample_records,
):

    before = [
        parameter.detach().clone()
        for parameter in trainer.policy_model.parameters()
    ]

    result = trainer.train_step(
        sample_records,
        optimizer_step=False,
    )

    after = list(
        trainer.policy_model.parameters()
    )

    assert trainer.optimizer_steps == 0

    assert all(
        torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )

    assert result["gradient_norm"] == 0.0


def test_train_step_with_zero_grad_disabled(
    trainer,
    sample_records,
):

    trainer.train_step(
        sample_records,
        optimizer_step=False,
    )

    existing_gradients = [
        parameter.grad.clone()
        for parameter in trainer.policy_model.parameters()
        if parameter.grad is not None
    ]

    assert existing_gradients

    trainer.train_step(
        sample_records,
        zero_grad=False,
        optimizer_step=False,
    )

    assert any(
        parameter.grad is not None
        for parameter in trainer.policy_model.parameters()
    )


def test_train_step_with_loss_scale(
    trainer,
    sample_records,
):

    result = trainer.train_step(
        sample_records,
        loss_scale=0.5,
        optimizer_step=False,
    )

    assert torch.isfinite(torch.tensor(result["loss"]))


def test_train_step_rejects_invalid_loss_scale(
    trainer,
    sample_records,
):

    with pytest.raises(ValueError):
        trainer.train_step(
            sample_records,
            loss_scale=0,
        )


# ==========================================================
# Gradient Accumulation Tests
# ==========================================================

def test_gradient_accumulation_four_batches(
    policy_model,
    reference_model,
    tokenizer,
    sample_records,
):

    trainer = DPOTrainer(
        policy_model,
        reference_model,
        tokenizer,
        gradient_accumulation_steps=4,
    )

    dataset = sample_records * 2

    trainer.train_epoch(
        dataset,
        batch_size=1,
        shuffle=False,
    )

    assert trainer.optimizer_steps == 2


def test_gradient_accumulation_single_update(
    policy_model,
    reference_model,
    tokenizer,
    sample_records,
):

    trainer = DPOTrainer(
        policy_model,
        reference_model,
        tokenizer,
        gradient_accumulation_steps=4,
    )

    trainer.train_epoch(
        sample_records,
        batch_size=1,
        shuffle=False,
    )

    assert trainer.optimizer_steps == 1


def test_gradient_accumulation_partial_group(
    policy_model,
    reference_model,
    tokenizer,
    sample_records,
):

    trainer = DPOTrainer(
        policy_model,
        reference_model,
        tokenizer,
        gradient_accumulation_steps=3,
    )

    trainer.train_epoch(
        sample_records,
        batch_size=1,
        shuffle=False,
    )

    assert trainer.optimizer_steps == 2


def test_gradient_accumulation_one_behaves_normally(
    policy_model,
    reference_model,
    tokenizer,
    sample_records,
):

    trainer = DPOTrainer(
        policy_model,
        reference_model,
        tokenizer,
        gradient_accumulation_steps=1,
    )

    trainer.train_epoch(
        sample_records,
        batch_size=1,
        shuffle=False,
    )

    assert trainer.optimizer_steps == len(sample_records)


def test_gradient_accumulation_counts_optimizer_updates(
    policy_model,
    reference_model,
    tokenizer,
    sample_records,
):

    trainer = DPOTrainer(
        policy_model,
        reference_model,
        tokenizer,
        gradient_accumulation_steps=2,
    )

    trainer.train_epoch(
        sample_records,
        batch_size=1,
        shuffle=False,
    )

    assert trainer.optimizer_steps == 2


def test_gradient_accumulation_with_uneven_final_batch(
    policy_model,
    reference_model,
    tokenizer,
    sample_records,
):

    trainer = DPOTrainer(
        policy_model,
        reference_model,
        tokenizer,
        gradient_accumulation_steps=2,
    )

    trainer.train_epoch(
        sample_records,
        batch_size=3,
        shuffle=False,
    )

    # Two micro-batches form one accumulation group.
    assert trainer.optimizer_steps == 1


# ==========================================================
# Epoch Training Tests
# ==========================================================

def test_train_epoch_returns_metrics(
    trainer,
    sample_records,
):

    result = trainer.train_epoch(
        sample_records,
        batch_size=2,
        shuffle=False,
    )

    assert isinstance(result, dict)


def test_train_epoch_returns_expected_metric_keys(
    trainer,
    sample_records,
):

    result = trainer.train_epoch(
        sample_records,
        batch_size=2,
        shuffle=False,
    )

    assert set(result.keys()) == {
        "loss",
        "preference_accuracy",
        "mean_chosen_reward",
        "mean_rejected_reward",
        "mean_reward_margin",
        "gradient_norm",
    }


def test_train_epoch_metrics_are_finite(
    trainer,
    sample_records,
):

    result = trainer.train_epoch(
        sample_records,
        batch_size=2,
        shuffle=False,
    )

    for value in result.values():
        assert torch.isfinite(torch.tensor(value))


def test_train_epoch_updates_training_history(
    trainer,
    sample_records,
):

    trainer.train_epoch(
        sample_records,
        batch_size=2,
        shuffle=False,
    )

    assert len(trainer.training_history) == 1


def test_train_epoch_empty_dataset_raises_error(trainer):

    with pytest.raises(ValueError, match="cannot be empty"):
        trainer.train_epoch([])


def test_train_epoch_invalid_batch_size_raises_error(
    trainer,
    sample_records,
):

    with pytest.raises(ValueError):
        trainer.train_epoch(
            sample_records,
            batch_size=0,
        )


def test_train_epoch_negative_batch_size_raises_error(
    trainer,
    sample_records,
):

    with pytest.raises(ValueError):
        trainer.train_epoch(
            sample_records,
            batch_size=-1,
        )


def test_train_epoch_without_shuffle(
    trainer,
    sample_records,
):

    result = trainer.train_epoch(
        sample_records,
        batch_size=2,
        shuffle=False,
    )

    assert torch.isfinite(torch.tensor(result["loss"]))


def test_multiple_epochs_append_history(
    trainer,
    sample_records,
):

    trainer.train_epoch(
        sample_records,
        batch_size=2,
        shuffle=False,
    )

    trainer.train_epoch(
        sample_records,
        batch_size=2,
        shuffle=False,
    )

    assert len(trainer.training_history) == 2


# ==========================================================
# Checkpoint Tests
# ==========================================================

def test_save_checkpoint_creates_file(
    trainer,
    tmp_path,
):

    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(str(checkpoint_path))

    assert checkpoint_path.exists()


def test_save_checkpoint_creates_parent_directories(
    trainer,
    tmp_path,
):

    checkpoint_path = (
        tmp_path / "nested" / "directory" / "checkpoint.pt"
    )

    trainer.save_checkpoint(str(checkpoint_path))

    assert checkpoint_path.exists()


def test_saved_checkpoint_contains_expected_keys(
    trainer,
    tmp_path,
):

    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.train_step(
        [
            {
                "prompt": "Question",
                "chosen": "Good answer",
                "rejected": "Bad answer",
            }
        ]
    )

    trainer.save_checkpoint(
        str(checkpoint_path),
        epoch=5,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert set(checkpoint.keys()) == {
        "epoch",
        "optimizer_steps",
        "policy_model_state_dict",
        "optimizer_state_dict",
        "training_history",
    }


def test_checkpoint_saves_epoch(
    trainer,
    tmp_path,
):

    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
        epoch=5,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["epoch"] == 5


def test_checkpoint_saves_optimizer_steps(
    trainer,
    sample_records,
    tmp_path,
):

    trainer.train_step(sample_records)

    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(str(checkpoint_path))

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["optimizer_steps"] == 1


def test_checkpoint_saves_policy_weights(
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

    saved_state = checkpoint["policy_model_state_dict"]

    current_state = trainer.policy_model.state_dict()

    for key in current_state:
        assert torch.equal(
            saved_state[key],
            current_state[key],
        )


def test_checkpoint_saves_training_history(
    trainer,
    sample_records,
    tmp_path,
):

    trainer.train_epoch(
        sample_records,
        batch_size=2,
        shuffle=False,
    )

    checkpoint_path = tmp_path / "checkpoint.pt"

    trainer.save_checkpoint(str(checkpoint_path))

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert len(checkpoint["training_history"]) == 1
