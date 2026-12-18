
import pytest
import torch

from unittest.mock import MagicMock, patch

from src.models.base_model import (
    BaseModel,
    BaseModelError,
    ModelLoadError,
    TokenizerLoadError,
    GenerationError,
)


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def base_model():
    return BaseModel(model_name="openai-community/gpt2", device="cpu")


@pytest.fixture
def mock_model():
    model = MagicMock()
    model.config.model_type = "gpt2"
    model.config.vocab_size = 50257
    model.config.hidden_size = 768
    model.config.num_hidden_layers = 12
    model.config.num_attention_heads = 12
    model.config.max_position_embeddings = 1024
    return model


@pytest.fixture
def mock_tokenizer():
    tokenizer = MagicMock()
    tokenizer.pad_token = None
    tokenizer.eos_token = "<|endoftext|>"
    tokenizer.pad_token_id = 50256

    tokenizer.return_value = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    }

    tokenizer.batch_decode.return_value = ["Hello world"]

    return tokenizer


@pytest.fixture
def loaded_model(base_model, mock_model, mock_tokenizer):
    base_model.model = mock_model
    base_model.tokenizer = mock_tokenizer
    base_model.is_loaded = True
    return base_model


# --------------------------------------------------
# Initialization Tests
# --------------------------------------------------

def test_default_initialization():
    model = BaseModel()

    assert model.model_name == "openai-community/gpt2"
    assert model.device.type in {"cpu", "cuda"}
    assert model.model is None
    assert model.tokenizer is None
    assert model.is_loaded is False


def test_custom_initialization():
    model = BaseModel(
        model_name="custom-model",
        device="cpu",
    )

    assert model.model_name == "custom-model"
    assert model.device == torch.device("cpu")


@pytest.mark.parametrize("model_name", ["", "   ", None, 123])
def test_invalid_model_name(model_name):
    with pytest.raises((ValueError, TypeError)):
        BaseModel(model_name=model_name)


def test_invalid_trust_remote_code():
    with pytest.raises(TypeError):
        BaseModel(trust_remote_code="True")


def test_invalid_torch_dtype():
    with pytest.raises(TypeError):
        BaseModel(torch_dtype="float16")


# --------------------------------------------------
# Device Tests
# --------------------------------------------------

def test_cpu_device():
    model = BaseModel(device="cpu")

    assert model.device == torch.device("cpu")


def test_invalid_device():
    with pytest.raises(ValueError):
        BaseModel(device="invalid_device")


def test_empty_device():
    with pytest.raises(ValueError):
        BaseModel(device="")


def test_cuda_unavailable():
    with patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(ValueError):
            BaseModel(device="cuda")


def test_unsupported_device():
    with pytest.raises(ValueError):
        BaseModel(device="meta")


# --------------------------------------------------
# Model Loading Tests
# --------------------------------------------------

@patch("src.models.base_model.AutoModelForCausalLM.from_pretrained")
def test_load_model_success(mock_from_pretrained, base_model, mock_model):
    mock_from_pretrained.return_value = mock_model

    base_model.load_model()

    mock_from_pretrained.assert_called_once_with(
        "openai-community/gpt2",
        trust_remote_code=False,
    )

    mock_model.to.assert_called_once_with(torch.device("cpu"))
    mock_model.eval.assert_called_once()

    assert base_model.model is mock_model


@patch("src.models.base_model.AutoModelForCausalLM.from_pretrained")
def test_load_model_with_dtype(
    mock_from_pretrained,
    mock_model,
):
    model = BaseModel(torch_dtype=torch.float32)
    mock_from_pretrained.return_value = mock_model

    model.load_model()

    mock_from_pretrained.assert_called_once_with(
        "openai-community/gpt2",
        trust_remote_code=False,
        torch_dtype=torch.float32,
    )


@patch("src.models.base_model.AutoModelForCausalLM.from_pretrained")
def test_load_model_failure(mock_from_pretrained, base_model):
    mock_from_pretrained.side_effect = RuntimeError("Model unavailable")

    with pytest.raises(ModelLoadError):
        base_model.load_model()

    assert base_model.model is None
    assert base_model.is_loaded is False


# --------------------------------------------------
# Tokenizer Loading Tests
# --------------------------------------------------

@patch("src.models.base_model.AutoTokenizer.from_pretrained")
def test_load_tokenizer_success(
    mock_from_pretrained,
    base_model,
    mock_tokenizer,
):
    mock_from_pretrained.return_value = mock_tokenizer

    base_model.load_tokenizer()

    mock_from_pretrained.assert_called_once_with(
        "openai-community/gpt2",
        trust_remote_code=False,
    )

    assert base_model.tokenizer is mock_tokenizer
    assert mock_tokenizer.pad_token == mock_tokenizer.eos_token


@patch("src.models.base_model.AutoTokenizer.from_pretrained")
def test_load_tokenizer_existing_pad_token(
    mock_from_pretrained,
    base_model,
    mock_tokenizer,
):
    mock_tokenizer.pad_token = "[PAD]"
    mock_from_pretrained.return_value = mock_tokenizer

    base_model.load_tokenizer()

    assert mock_tokenizer.pad_token == "[PAD]"


@patch("src.models.base_model.AutoTokenizer.from_pretrained")
def test_load_tokenizer_failure(mock_from_pretrained, base_model):
    mock_from_pretrained.side_effect = RuntimeError("Tokenizer unavailable")

    with pytest.raises(TokenizerLoadError):
        base_model.load_tokenizer()

    assert base_model.tokenizer is None
    assert base_model.is_loaded is False


# --------------------------------------------------
# Combined Loading Tests
# --------------------------------------------------

@patch("src.models.base_model.AutoTokenizer.from_pretrained")
@patch("src.models.base_model.AutoModelForCausalLM.from_pretrained")
def test_load_success(
    mock_model_loader,
    mock_tokenizer_loader,
    base_model,
    mock_model,
    mock_tokenizer,
):
    mock_model_loader.return_value = mock_model
    mock_tokenizer_loader.return_value = mock_tokenizer

    result = base_model.load()

    assert result is base_model
    assert base_model.model is mock_model
    assert base_model.tokenizer is mock_tokenizer
    assert base_model.is_loaded is True


@patch("src.models.base_model.AutoModelForCausalLM.from_pretrained")
def test_load_failure(mock_model_loader, base_model):
    mock_model_loader.side_effect = RuntimeError("Loading failed")

    with pytest.raises(ModelLoadError):
        base_model.load()

    assert base_model.is_loaded is False


@patch("src.models.base_model.AutoTokenizer.from_pretrained")
@patch("src.models.base_model.AutoModelForCausalLM.from_pretrained")
def test_load_tokenizer_failure_after_model_loaded(
    mock_model_loader,
    mock_tokenizer_loader,
    base_model,
    mock_model,
):
    mock_model_loader.return_value = mock_model
    mock_tokenizer_loader.side_effect = RuntimeError("Tokenizer failed")

    with pytest.raises(TokenizerLoadError):
        base_model.load()

    assert base_model.model is mock_model
    assert base_model.tokenizer is None
    assert base_model.is_loaded is False


# --------------------------------------------------
# Generation Tests
# --------------------------------------------------

def test_generate_before_loading(base_model):
    with pytest.raises(GenerationError):
        base_model.generate("Hello")


def test_generate_success(loaded_model):
    result = loaded_model.generate("Hello")

    assert result == "Hello world"

    loaded_model.tokenizer.assert_called_once_with(
        "Hello",
        return_tensors="pt",
    )

    loaded_model.model.generate.assert_called_once()


def test_generate_returns_multiple_sequences(
    loaded_model,
):
    loaded_model.tokenizer.batch_decode.return_value = [
        "First output",
        "Second output",
    ]

    result = loaded_model.generate(
        "Hello",
        do_sample=True,
        num_return_sequences=2,
    )

    assert result == ["First output", "Second output"]


def test_generate_sampling_arguments(loaded_model):
    loaded_model.generate(
        "Hello",
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

    kwargs = loaded_model.model.generate.call_args.kwargs

    assert kwargs["do_sample"] is True
    assert kwargs["temperature"] == 0.7
    assert kwargs["top_p"] == 0.9


@pytest.mark.parametrize(
    "prompt",
    ["", "   ", None, 123],
)
def test_generate_invalid_prompt(loaded_model, prompt):
    with pytest.raises(ValueError):
        loaded_model.generate(prompt)


@pytest.mark.parametrize(
    "max_new_tokens",
    [0, -1, 1.5, True, "10"],
)
def test_generate_invalid_max_new_tokens(
    loaded_model,
    max_new_tokens,
):
    with pytest.raises(ValueError):
        loaded_model.generate(
            "Hello",
            max_new_tokens=max_new_tokens,
        )


@pytest.mark.parametrize(
    "temperature",
    [0, -1, -0.5, "high", True],
)
def test_generate_invalid_temperature(
    loaded_model,
    temperature,
):
    with pytest.raises(ValueError):
        loaded_model.generate(
            "Hello",
            temperature=temperature,
        )


@pytest.mark.parametrize(
    "top_p",
    [0, -0.1, 1.1, 2, "0.9", True],
)
def test_generate_invalid_top_p(loaded_model, top_p):
    with pytest.raises(ValueError):
        loaded_model.generate(
            "Hello",
            top_p=top_p,
        )


@pytest.mark.parametrize(
    "num_return_sequences",
    [0, -1, 1.5, True, "2"],
)
def test_generate_invalid_num_return_sequences(
    loaded_model,
    num_return_sequences,
):
    with pytest.raises(ValueError):
        loaded_model.generate(
            "Hello",
            num_return_sequences=num_return_sequences,
        )


def test_multiple_sequences_without_sampling(loaded_model):
    with pytest.raises(ValueError):
        loaded_model.generate(
            "Hello",
            do_sample=False,
            num_return_sequences=2,
        )


def test_invalid_do_sample(loaded_model):
    with pytest.raises(TypeError):
        loaded_model.generate(
            "Hello",
            do_sample="True",
        )


def test_generation_failure(loaded_model):
    loaded_model.model.generate.side_effect = RuntimeError(
        "Generation failed"
    )

    with pytest.raises(GenerationError):
        loaded_model.generate("Hello")


# --------------------------------------------------
# Model Configuration Tests
# --------------------------------------------------

def test_get_model_config(loaded_model):
    config = loaded_model.get_model_config()

    assert config["model_name"] == "openai-community/gpt2"
    assert config["model_type"] == "gpt2"
    assert config["vocab_size"] == 50257
    assert config["hidden_size"] == 768
    assert config["num_hidden_layers"] == 12
    assert config["num_attention_heads"] == 12
    assert config["max_position_embeddings"] == 1024
    assert config["device"] == "cpu"
    assert config["is_loaded"] is True


def test_get_model_config_before_loading(base_model):
    with pytest.raises(BaseModelError):
        base_model.get_model_config()


# --------------------------------------------------
# Unload Tests
# --------------------------------------------------

def test_unload(loaded_model):
    loaded_model.unload()

    assert loaded_model.model is None
    assert loaded_model.tokenizer is None
    assert loaded_model.is_loaded is False


def test_unload_cpu_device(loaded_model):
    loaded_model.unload()

    assert loaded_model.model is None
    assert loaded_model.tokenizer is None


# --------------------------------------------------
# State Tests
# --------------------------------------------------

def test_load_model_does_not_mark_fully_loaded(
    base_model,
    mock_model,
):
    with patch(
        "src.models.base_model.AutoModelForCausalLM.from_pretrained",
        return_value=mock_model,
    ):
        base_model.load_model()

    assert base_model.model is mock_model
    assert base_model.is_loaded is False


def test_load_tokenizer_does_not_mark_fully_loaded(
    base_model,
    mock_tokenizer,
):
    with patch(
        "src.models.base_model.AutoTokenizer.from_pretrained",
        return_value=mock_tokenizer,
    ):
        base_model.load_tokenizer()

    assert base_model.tokenizer is mock_tokenizer
    assert base_model.is_loaded is False
