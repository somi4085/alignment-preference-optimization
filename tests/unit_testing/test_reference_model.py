
import pytest
import torch
import torch.nn as nn

from types import SimpleNamespace
from unittest.mock import patch

from src.models.reference_model import ReferenceModel


# --------------------------------------------------
# Dummy Model
# --------------------------------------------------

class DummyCausalLM(nn.Module):

    def __init__(self, vocab_size=20):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, 8)
        self.linear = nn.Linear(8, vocab_size)

        self.config = SimpleNamespace(
            vocab_size=vocab_size
        )

        self.forward_calls = 0
        self.last_input_ids = None
        self.last_attention_mask = None
        self.last_return_dict = None

    def forward(
        self,
        input_ids,
        attention_mask=None,
        return_dict=True,
    ):

        self.forward_calls += 1
        self.last_input_ids = input_ids
        self.last_attention_mask = attention_mask
        self.last_return_dict = return_dict

        hidden = self.embedding(input_ids)
        logits = self.linear(hidden)

        return SimpleNamespace(logits=logits)


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def dummy_model():
    return DummyCausalLM()


@pytest.fixture
def reference_model():
    return ReferenceModel()


@pytest.fixture
def loaded_reference_model(dummy_model):
    reference = ReferenceModel()
    reference.model = dummy_model
    dummy_model.eval()

    for parameter in dummy_model.parameters():
        parameter.requires_grad = False

    return reference


@pytest.fixture
def sample_inputs():
    input_ids = torch.tensor([
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ])

    attention_mask = torch.tensor([
        [1, 1, 1, 1],
        [1, 1, 1, 0],
    ])

    return input_ids, attention_mask


# --------------------------------------------------
# Initialization Tests
# --------------------------------------------------

def test_default_initialization():

    reference = ReferenceModel()

    assert reference.model_name == "openai-community/gpt2"
    assert reference.device == torch.device("cpu")
    assert reference.model is None


def test_custom_model_name():

    reference = ReferenceModel(
        model_name="custom-model"
    )

    assert reference.model_name == "custom-model"


def test_custom_device():

    reference = ReferenceModel(device="cpu")

    assert reference.device == torch.device("cpu")


def test_model_initially_not_loaded(reference_model):

    assert reference_model.model is None


# --------------------------------------------------
# Model Loading Tests
# --------------------------------------------------

@patch("src.models.reference_model.AutoModelForCausalLM.from_pretrained")
def test_load_model_calls_from_pretrained(
    mock_from_pretrained,
    dummy_model,
):

    mock_from_pretrained.return_value = dummy_model

    reference = ReferenceModel(
        model_name="test-model"
    )

    reference.load_model()

    mock_from_pretrained.assert_called_once_with(
        "test-model"
    )


@patch("src.models.reference_model.AutoModelForCausalLM.from_pretrained")
def test_load_model_returns_model(
    mock_from_pretrained,
    dummy_model,
):

    mock_from_pretrained.return_value = dummy_model

    reference = ReferenceModel()

    result = reference.load_model()

    assert result is dummy_model


@patch("src.models.reference_model.AutoModelForCausalLM.from_pretrained")
def test_load_model_stores_model(
    mock_from_pretrained,
    dummy_model,
):

    mock_from_pretrained.return_value = dummy_model

    reference = ReferenceModel()

    reference.load_model()

    assert reference.model is dummy_model


@patch("src.models.reference_model.AutoModelForCausalLM.from_pretrained")
def test_load_model_freezes_all_parameters(
    mock_from_pretrained,
    dummy_model,
):

    mock_from_pretrained.return_value = dummy_model

    reference = ReferenceModel()

    reference.load_model()

    for parameter in reference.model.parameters():
        assert parameter.requires_grad is False


@patch("src.models.reference_model.AutoModelForCausalLM.from_pretrained")
def test_load_model_sets_eval_mode(
    mock_from_pretrained,
    dummy_model,
):

    mock_from_pretrained.return_value = dummy_model

    reference = ReferenceModel()

    reference.load_model()

    assert reference.model.training is False


@patch("src.models.reference_model.AutoModelForCausalLM.from_pretrained")
def test_load_model_moves_model_to_device(
    mock_from_pretrained,
    dummy_model,
):

    mock_from_pretrained.return_value = dummy_model

    reference = ReferenceModel(device="cpu")

    reference.load_model()

    for parameter in reference.model.parameters():
        assert parameter.device == torch.device("cpu")


@patch("src.models.reference_model.AutoModelForCausalLM.from_pretrained")
def test_load_model_returns_nn_module(
    mock_from_pretrained,
    dummy_model,
):

    mock_from_pretrained.return_value = dummy_model

    reference = ReferenceModel()

    result = reference.load_model()

    assert isinstance(result, nn.Module)


@patch("src.models.reference_model.AutoModelForCausalLM.from_pretrained")
def test_load_model_failure_raises_runtime_error(
    mock_from_pretrained,
):

    mock_from_pretrained.side_effect = OSError(
        "Model download failed"
    )

    reference = ReferenceModel()

    with pytest.raises(RuntimeError, match="Failed to load reference model"):
        reference.load_model()


@patch("src.models.reference_model.AutoModelForCausalLM.from_pretrained")
def test_load_model_failure_preserves_original_exception(
    mock_from_pretrained,
):

    original_error = OSError("Download failed")

    mock_from_pretrained.side_effect = original_error

    reference = ReferenceModel()

    with pytest.raises(RuntimeError) as exc_info:
        reference.load_model()

    assert exc_info.value.__cause__ is original_error


# --------------------------------------------------
# get_model Tests
# --------------------------------------------------

def test_get_model_before_loading_raises_error(reference_model):

    with pytest.raises(
        RuntimeError,
        match="Reference model has not been loaded",
    ):
        reference_model.get_model()


def test_get_model_returns_loaded_model(loaded_reference_model):

    result = loaded_reference_model.get_model()

    assert result is loaded_reference_model.model


# --------------------------------------------------
# get_logits Tests
# --------------------------------------------------

def test_get_logits_output_shape(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    logits = loaded_reference_model.get_logits(
        input_ids,
        attention_mask,
    )

    assert logits.shape == (2, 4, 20)


def test_get_logits_without_attention_mask(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, _ = sample_inputs

    logits = loaded_reference_model.get_logits(
        input_ids
    )

    assert logits.shape == (2, 4, 20)


def test_get_logits_passes_input_ids(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    loaded_reference_model.get_logits(
        input_ids,
        attention_mask,
    )

    assert torch.equal(
        loaded_reference_model.model.last_input_ids,
        input_ids,
    )


def test_get_logits_passes_attention_mask(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    loaded_reference_model.get_logits(
        input_ids,
        attention_mask,
    )

    assert torch.equal(
        loaded_reference_model.model.last_attention_mask,
        attention_mask,
    )


def test_get_logits_passes_none_attention_mask(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, _ = sample_inputs

    loaded_reference_model.get_logits(input_ids)

    assert loaded_reference_model.model.last_attention_mask is None


def test_get_logits_uses_return_dict(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    loaded_reference_model.get_logits(
        input_ids,
        attention_mask,
    )

    assert loaded_reference_model.model.last_return_dict is True


def test_get_logits_sets_eval_mode(
    loaded_reference_model,
    sample_inputs,
):

    loaded_reference_model.model.train()

    input_ids, attention_mask = sample_inputs

    loaded_reference_model.get_logits(
        input_ids,
        attention_mask,
    )

    assert loaded_reference_model.model.training is False


def test_get_logits_inference_mode(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    logits = loaded_reference_model.get_logits(
        input_ids,
        attention_mask,
    )

    assert logits.requires_grad is False


def test_get_logits_increments_forward_calls(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    loaded_reference_model.get_logits(
        input_ids,
        attention_mask,
    )

    assert loaded_reference_model.model.forward_calls == 1


def test_get_logits_multiple_calls(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    loaded_reference_model.get_logits(
        input_ids,
        attention_mask,
    )

    loaded_reference_model.get_logits(
        input_ids,
        attention_mask,
    )

    assert loaded_reference_model.model.forward_calls == 2


def test_get_logits_before_loading_raises_error(
    reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    with pytest.raises(RuntimeError):
        reference_model.get_logits(
            input_ids,
            attention_mask,
        )


# --------------------------------------------------
# get_log_probabilities Tests
# --------------------------------------------------

def test_get_log_probabilities_output_shape(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    log_probs = loaded_reference_model.get_log_probabilities(
        input_ids,
        attention_mask,
    )

    assert log_probs.shape == (2, 4, 20)


def test_get_log_probabilities_returns_tensor(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    result = loaded_reference_model.get_log_probabilities(
        input_ids,
        attention_mask,
    )

    assert isinstance(result, torch.Tensor)


def test_get_log_probabilities_are_float32(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    result = loaded_reference_model.get_log_probabilities(
        input_ids,
        attention_mask,
    )

    assert result.dtype == torch.float32


def test_log_probabilities_are_normalized(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    log_probs = loaded_reference_model.get_log_probabilities(
        input_ids,
        attention_mask,
    )

    probabilities = torch.exp(log_probs)

    sums = probabilities.sum(dim=-1)

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
        atol=1e-6,
    )


def test_log_probabilities_are_non_positive(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    log_probs = loaded_reference_model.get_log_probabilities(
        input_ids,
        attention_mask,
    )

    assert torch.all(log_probs <= 0)


def test_log_probabilities_are_finite(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    log_probs = loaded_reference_model.get_log_probabilities(
        input_ids,
        attention_mask,
    )

    assert torch.isfinite(log_probs).all()


def test_log_probabilities_do_not_require_grad(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    log_probs = loaded_reference_model.get_log_probabilities(
        input_ids,
        attention_mask,
    )

    assert log_probs.requires_grad is False


def test_log_probabilities_matches_manual_calculation(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    logits = loaded_reference_model.get_logits(
        input_ids,
        attention_mask,
    )

    expected = torch.log_softmax(
        logits.float(),
        dim=-1,
    )

    actual = loaded_reference_model.get_log_probabilities(
        input_ids,
        attention_mask,
    )

    assert torch.allclose(actual, expected)


def test_log_probabilities_without_attention_mask(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, _ = sample_inputs

    result = loaded_reference_model.get_log_probabilities(
        input_ids
    )

    assert result.shape == (2, 4, 20)


# --------------------------------------------------
# Frozen State Tests
# --------------------------------------------------

def test_is_frozen_returns_true(
    loaded_reference_model,
):

    assert loaded_reference_model.is_frozen() is True


def test_is_frozen_returns_false_when_parameter_trainable(
    loaded_reference_model,
):

    parameter = next(
        loaded_reference_model.model.parameters()
    )

    parameter.requires_grad = True

    assert loaded_reference_model.is_frozen() is False


def test_is_frozen_after_loading(
    dummy_model,
):

    reference = ReferenceModel()
    reference.model = dummy_model

    for parameter in dummy_model.parameters():
        parameter.requires_grad = False

    assert reference.is_frozen() is True


def test_is_frozen_before_loading_raises_error(
    reference_model,
):

    with pytest.raises(RuntimeError):
        reference_model.is_frozen()


# --------------------------------------------------
# Device Tests
# --------------------------------------------------

def test_get_device_returns_torch_device(
    reference_model,
):

    assert isinstance(
        reference_model.get_device(),
        torch.device,
    )


def test_get_device_returns_cpu(
    reference_model,
):

    assert reference_model.get_device() == torch.device("cpu")


# --------------------------------------------------
# Reference Model State Tests
# --------------------------------------------------

def test_reference_model_remains_frozen_after_logits(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    loaded_reference_model.get_logits(
        input_ids,
        attention_mask,
    )

    assert loaded_reference_model.is_frozen() is True


def test_reference_model_remains_in_eval_mode_after_logits(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    loaded_reference_model.model.train()

    loaded_reference_model.get_logits(
        input_ids,
        attention_mask,
    )

    assert loaded_reference_model.model.training is False


def test_log_probabilities_does_not_change_model_parameters(
    loaded_reference_model,
    sample_inputs,
):

    input_ids, attention_mask = sample_inputs

    before = [
        parameter.detach().clone()
        for parameter in loaded_reference_model.model.parameters()
    ]

    loaded_reference_model.get_log_probabilities(
        input_ids,
        attention_mask,
    )

    after = list(
        loaded_reference_model.model.parameters()
    )

    for old, new in zip(before, after):
        assert torch.equal(old, new)
