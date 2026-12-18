
import pytest
import torch
import torch.nn as nn

from unittest.mock import MagicMock

from src.reward.reward_evaluator import RewardModelEvaluator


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
            tokens = [
                (ord(char) % 50) + 1
                for char in text[:max_length]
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
        self.grad_enabled_during_forward = []

    def forward(
        self,
        input_ids,
        attention_mask=None,
    ):
        self.forward_calls += 1

        self.grad_enabled_during_forward.append(
            torch.is_grad_enabled()
        )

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
def evaluator(model, tokenizer):
    return RewardModelEvaluator(
        model=model,
        tokenizer=tokenizer,
        max_length=64,
    )


@pytest.fixture
def valid_records():
    return [
        {
            "prompt": "Explain AI",
            "chosen": "Artificial intelligence is useful.",
            "rejected": "No.",
        },
        {
            "prompt": "Explain ML",
            "chosen": "Machine learning uses data.",
            "rejected": "Unknown.",
        },
    ]


# --------------------------------------------------
# Initialization Tests
# --------------------------------------------------

def test_initialization(evaluator, model, tokenizer):
    assert evaluator.model is model
    assert evaluator.tokenizer is tokenizer
    assert evaluator.max_length == 64
    assert evaluator.device == torch.device("cpu")


def test_invalid_max_length(model, tokenizer):
    with pytest.raises(
        ValueError,
        match="max_length must be positive",
    ):
        RewardModelEvaluator(
            model=model,
            tokenizer=tokenizer,
            max_length=0,
        )


def test_negative_max_length(model, tokenizer):
    with pytest.raises(ValueError):
        RewardModelEvaluator(
            model=model,
            tokenizer=tokenizer,
            max_length=-1,
        )


def test_missing_pad_token(model, tokenizer):
    tokenizer.pad_token_id = None

    with pytest.raises(
        ValueError,
        match="Tokenizer must have a pad token",
    ):
        RewardModelEvaluator(
            model=model,
            tokenizer=tokenizer,
        )


# --------------------------------------------------
# Input Preparation Tests
# --------------------------------------------------

def test_prepare_inputs(evaluator, valid_records):
    inputs = evaluator._prepare_inputs(valid_records)

    assert "chosen" in inputs
    assert "rejected" in inputs

    assert "input_ids" in inputs["chosen"]
    assert "attention_mask" in inputs["chosen"]

    assert "input_ids" in inputs["rejected"]
    assert "attention_mask" in inputs["rejected"]


def test_prepare_inputs_returns_tensors(
    evaluator,
    valid_records,
):
    inputs = evaluator._prepare_inputs(valid_records)

    for group in ("chosen", "rejected"):
        for value in inputs[group].values():
            assert isinstance(value, torch.Tensor)


def test_prepare_inputs_device(
    evaluator,
    valid_records,
):
    inputs = evaluator._prepare_inputs(valid_records)

    for group in ("chosen", "rejected"):
        for value in inputs[group].values():
            assert value.device == evaluator.device


def test_prepare_inputs_batch_size(
    evaluator,
    valid_records,
):
    inputs = evaluator._prepare_inputs(valid_records)

    assert inputs["chosen"]["input_ids"].shape[0] == 2
    assert inputs["rejected"]["input_ids"].shape[0] == 2


def test_prepare_inputs_tokenizer_called_twice(
    evaluator,
    valid_records,
    tokenizer,
):
    evaluator._prepare_inputs(valid_records)

    assert len(tokenizer.calls) == 2


def test_prepare_inputs_tokenizer_configuration(
    evaluator,
    valid_records,
    tokenizer,
):
    evaluator._prepare_inputs(valid_records)

    for call in tokenizer.calls:
        assert call["padding"] is True
        assert call["truncation"] is True
        assert call["max_length"] == 64
        assert call["return_tensors"] == "pt"


def test_prepare_inputs_combines_prompt_and_response(
    evaluator,
    tokenizer,
):
    records = [{
        "prompt": "Question",
        "chosen": "Good answer",
        "rejected": "Bad answer",
    }]

    evaluator._prepare_inputs(records)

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
def test_missing_required_field(evaluator, field):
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
        evaluator._prepare_inputs([record])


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
    evaluator,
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
        evaluator._prepare_inputs([record])


@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_empty_field(evaluator, field):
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
        evaluator._prepare_inputs([record])


@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_whitespace_field(evaluator, field):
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
        evaluator._prepare_inputs([record])


# --------------------------------------------------
# Evaluate Batch Tests
# --------------------------------------------------

def test_evaluate_batch_returns_expected_keys(
    evaluator,
    valid_records,
):
    metrics = evaluator.evaluate_batch(valid_records)

    expected_keys = {
        "preference_accuracy",
        "mean_chosen_reward",
        "mean_rejected_reward",
        "mean_reward_margin",
        "num_pairs",
    }

    assert set(metrics.keys()) == expected_keys


def test_evaluate_batch_num_pairs(
    evaluator,
    valid_records,
):
    metrics = evaluator.evaluate_batch(valid_records)

    assert metrics["num_pairs"] == 2


def test_evaluate_batch_metrics_are_finite(
    evaluator,
    valid_records,
):
    metrics = evaluator.evaluate_batch(valid_records)

    for key in (
        "preference_accuracy",
        "mean_chosen_reward",
        "mean_rejected_reward",
        "mean_reward_margin",
    ):
        assert torch.isfinite(
            torch.tensor(metrics[key])
        )


def test_evaluate_batch_accuracy_range(
    evaluator,
    valid_records,
):
    metrics = evaluator.evaluate_batch(valid_records)

    assert 0.0 <= metrics["preference_accuracy"] <= 1.0


def test_evaluate_batch_performs_two_forward_passes(
    evaluator,
    model,
    valid_records,
):
    evaluator.evaluate_batch(valid_records)

    assert model.forward_calls == 2


def test_evaluate_batch_sets_eval_mode(
    evaluator,
    model,
    valid_records,
):
    model.train()

    evaluator.evaluate_batch(valid_records)

    assert model.training is False


def test_evaluate_batch_uses_inference_mode(
    evaluator,
    model,
    valid_records,
):
    evaluator.evaluate_batch(valid_records)

    assert len(model.grad_enabled_during_forward) == 2

    assert all(
        enabled is False
        for enabled in model.grad_enabled_during_forward
    )


def test_evaluate_batch_does_not_create_gradients(
    evaluator,
    model,
    valid_records,
):
    evaluator.evaluate_batch(valid_records)

    for parameter in model.parameters():
        assert parameter.grad is None


def test_evaluate_batch_empty_records(evaluator):
    with pytest.raises(
        ValueError,
        match="Evaluation batch cannot be empty",
    ):
        evaluator.evaluate_batch([])


def test_evaluate_batch_single_record(evaluator):
    records = [{
        "prompt": "Question",
        "chosen": "Good answer",
        "rejected": "Bad answer",
    }]

    metrics = evaluator.evaluate_batch(records)

    assert metrics["num_pairs"] == 1


# --------------------------------------------------
# Preference Accuracy Tests
# --------------------------------------------------

def test_tied_rewards_give_half_accuracy():
    model = DummyRewardModel()

    # Constant reward irrespective of token IDs.
    with torch.no_grad():
        model.weight.zero_()
        model.bias.fill_(2.0)

    tokenizer = DummyTokenizer()

    evaluator = RewardModelEvaluator(
        model=model,
        tokenizer=tokenizer,
    )

    records = [
        {
            "prompt": "Question 1",
            "chosen": "Answer A",
            "rejected": "Answer B",
        },
        {
            "prompt": "Question 2",
            "chosen": "Answer C",
            "rejected": "Answer D",
        },
    ]

    metrics = evaluator.evaluate_batch(records)

    assert metrics["preference_accuracy"] == pytest.approx(0.5)


def test_strictly_higher_chosen_reward_accuracy():
    model = DummyRewardModel()

    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()

    # Configure a model that gives equal scores for all
    # records; tie accuracy should be 0.5.
    evaluator = RewardModelEvaluator(
        model=model,
        tokenizer=DummyTokenizer(),
    )

    records = [{
        "prompt": "Question",
        "chosen": "Good",
        "rejected": "Bad",
    }]

    metrics = evaluator.evaluate_batch(records)

    assert metrics["preference_accuracy"] == pytest.approx(0.5)


# --------------------------------------------------
# Complete Dataset Evaluation
# --------------------------------------------------

def test_evaluate_returns_expected_keys(
    evaluator,
    valid_records,
):
    metrics = evaluator.evaluate(
        valid_records,
        batch_size=2,
    )

    expected_keys = {
        "total_pairs",
        "preference_accuracy",
        "mean_chosen_reward",
        "mean_rejected_reward",
        "mean_reward_margin",
    }

    assert set(metrics.keys()) == expected_keys


def test_evaluate_total_pairs(
    evaluator,
    valid_records,
):
    metrics = evaluator.evaluate(
        valid_records,
        batch_size=2,
    )

    assert metrics["total_pairs"] == 2


def test_evaluate_metrics_are_finite(
    evaluator,
    valid_records,
):
    metrics = evaluator.evaluate(
        valid_records,
        batch_size=2,
    )

    for value in metrics.values():
        assert torch.isfinite(
            torch.tensor(value)
        )


def test_evaluate_accuracy_range(
    evaluator,
    valid_records,
):
    metrics = evaluator.evaluate(
        valid_records,
        batch_size=2,
    )

    assert 0.0 <= metrics["preference_accuracy"] <= 1.0


def test_evaluate_multiple_batches(
    evaluator,
    valid_records,
):
    records = valid_records * 3

    metrics = evaluator.evaluate(
        records,
        batch_size=2,
    )

    assert metrics["total_pairs"] == 6


def test_evaluate_partial_last_batch(
    evaluator,
    valid_records,
):
    records = valid_records * 2

    records.append({
        "prompt": "Question 5",
        "chosen": "Good answer",
        "rejected": "Bad answer",
    })

    metrics = evaluator.evaluate(
        records,
        batch_size=2,
    )

    assert metrics["total_pairs"] == 5


@pytest.mark.parametrize(
    "batch_size",
    [0, -1],
)
def test_invalid_batch_size(
    evaluator,
    valid_records,
    batch_size,
):
    with pytest.raises(
        ValueError,
        match="batch_size must be positive",
    ):
        evaluator.evaluate(
            valid_records,
            batch_size=batch_size,
        )


def test_empty_dataset(evaluator):
    with pytest.raises(
        ValueError,
        match="Evaluation dataset is empty",
    ):
        evaluator.evaluate([], batch_size=2)


def test_evaluate_single_record(evaluator):
    records = [{
        "prompt": "Question",
        "chosen": "Good",
        "rejected": "Bad",
    }]

    metrics = evaluator.evaluate(
        records,
        batch_size=4,
    )

    assert metrics["total_pairs"] == 1


# --------------------------------------------------
# Batch Aggregation Tests
# --------------------------------------------------

def test_evaluate_matches_single_batch_result(
    evaluator,
    valid_records,
):
    single_batch_metrics = evaluator.evaluate_batch(
        valid_records
    )

    full_metrics = evaluator.evaluate(
        valid_records,
        batch_size=2,
    )

    assert full_metrics["total_pairs"] == 2

    assert full_metrics["preference_accuracy"] == pytest.approx(
        single_batch_metrics["preference_accuracy"]
    )

    assert full_metrics["mean_chosen_reward"] == pytest.approx(
        single_batch_metrics["mean_chosen_reward"]
    )

    assert full_metrics["mean_rejected_reward"] == pytest.approx(
        single_batch_metrics["mean_rejected_reward"]
    )

    assert full_metrics["mean_reward_margin"] == pytest.approx(
        single_batch_metrics["mean_reward_margin"]
    )


def test_evaluate_batch_size_consistency(
    evaluator,
    valid_records,
):
    records = valid_records * 3

    result_batch_2 = evaluator.evaluate(
        records,
        batch_size=2,
    )

    result_batch_4 = evaluator.evaluate(
        records,
        batch_size=4,
    )

    for key in (
        "preference_accuracy",
        "mean_chosen_reward",
        "mean_rejected_reward",
        "mean_reward_margin",
    ):
        assert result_batch_2[key] == pytest.approx(
            result_batch_4[key],
            abs=1e-5,
        )


# --------------------------------------------------
# Model State and Device Tests
# --------------------------------------------------

def test_model_remains_on_cpu(evaluator, valid_records):
    evaluator.evaluate_batch(valid_records)

    assert next(
        evaluator.model.parameters()
    ).device.type == "cpu"


def test_evaluate_uses_eval_mode(
    evaluator,
    model,
    valid_records,
):
    model.train()

    evaluator.evaluate(
        valid_records,
        batch_size=2,
    )

    assert model.training is False


# --------------------------------------------------
# Large Dataset Test
# --------------------------------------------------

def test_large_dataset(evaluator):
    records = [
        {
            "prompt": f"Question {index}",
            "chosen": f"Good response {index}",
            "rejected": f"Bad response {index}",
        }
        for index in range(100)
    ]

    metrics = evaluator.evaluate(
        records,
        batch_size=8,
    )

    assert metrics["total_pairs"] == 100
