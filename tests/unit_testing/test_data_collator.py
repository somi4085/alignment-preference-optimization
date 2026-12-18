
import pytest
import torch

from unittest.mock import MagicMock

from src.data.data_collator import PreferenceDataCollator


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def mock_tokenizer():
    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0

    def tokenize_side_effect(texts, **kwargs):
        max_length = kwargs["max_length"]

        tokenized = [
            list(range(1, min(len(text.split()), max_length) + 1))
            for text in texts
        ]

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

    tokenizer.side_effect = tokenize_side_effect

    return tokenizer


@pytest.fixture
def collator(mock_tokenizer):
    return PreferenceDataCollator(
        tokenizer=mock_tokenizer,
        max_length=10,
    )


@pytest.fixture
def valid_batch():
    return [
        {
            "prompt": "What is AI?",
            "chosen": "AI is artificial intelligence.",
            "rejected": "I do not know.",
        },
        {
            "prompt": "What is ML?",
            "chosen": "ML is machine learning.",
            "rejected": "No idea.",
        },
    ]


# --------------------------------------------------
# Initialization
# --------------------------------------------------

def test_initialization(mock_tokenizer):
    collator = PreferenceDataCollator(
        mock_tokenizer,
        max_length=128,
    )

    assert collator.tokenizer is mock_tokenizer
    assert collator.max_length == 128


def test_default_max_length(mock_tokenizer):
    collator = PreferenceDataCollator(mock_tokenizer)

    assert collator.max_length == 512


@pytest.mark.parametrize("max_length", [0, -1])
def test_invalid_max_length(mock_tokenizer, max_length):
    with pytest.raises(ValueError):
        PreferenceDataCollator(
            mock_tokenizer,
            max_length=max_length,
        )


def test_boolean_max_length(mock_tokenizer):
    collator = PreferenceDataCollator(
        mock_tokenizer,
        max_length=True,
    )

    assert collator.max_length is True


def test_float_max_length(mock_tokenizer):
    collator = PreferenceDataCollator(
        mock_tokenizer,
        max_length=10.5,
    )

    assert collator.max_length == 10.5


def test_missing_pad_token(mock_tokenizer):
    mock_tokenizer.pad_token_id = None

    with pytest.raises(ValueError):
        PreferenceDataCollator(mock_tokenizer)


# --------------------------------------------------
# Tokenization
# --------------------------------------------------

def test_tokenize_batch(collator, mock_tokenizer):
    result = collator._tokenize_batch([
        "Hello world",
        "Machine learning",
    ])

    assert isinstance(result["input_ids"], torch.Tensor)
    assert isinstance(result["attention_mask"], torch.Tensor)

    mock_tokenizer.assert_called_once_with(
        ["Hello world", "Machine learning"],
        padding=True,
        truncation=True,
        max_length=10,
        return_tensors="pt",
    )


def test_tokenize_batch_empty_list(collator, mock_tokenizer):
    # _tokenize_batch does not reject empty lists itself.
    # The public __call__ method rejects empty batches.
    with pytest.raises(ValueError):
        collator([])


# --------------------------------------------------
# Batch Validation
# --------------------------------------------------

def test_empty_batch(collator):
    with pytest.raises(ValueError, match="Batch cannot be empty"):
        collator([])


@pytest.mark.parametrize(
    "record",
    [None, [], (), "invalid", 123, True],
)
def test_invalid_record_type(collator, record):
    with pytest.raises(ValueError, match="must be a dictionary"):
        collator([record])


@pytest.mark.parametrize(
    "record, field",
    [
        ({"chosen": "Good", "rejected": "Bad"}, "prompt"),
        ({"prompt": "Question", "rejected": "Bad"}, "chosen"),
        ({"prompt": "Question", "chosen": "Good"}, "rejected"),
    ],
)
def test_missing_required_field(collator, record, field):
    with pytest.raises(ValueError, match=f"Missing field '{field}'"):
        collator([record])


def test_missing_field_in_second_record(collator):
    batch = [
        {
            "prompt": "Question",
            "chosen": "Good",
            "rejected": "Bad",
        },
        {
            "prompt": "Question 2",
            "chosen": "Good",
        },
    ]

    with pytest.raises(ValueError, match="index 1"):
        collator(batch)


@pytest.mark.parametrize(
    "field, value",
    [
        ("prompt", 123),
        ("chosen", None),
        ("rejected", []),
        ("prompt", {}),
        ("chosen", True),
    ],
)
def test_invalid_field_type(collator, valid_batch, field, value):
    valid_batch[0][field] = value

    with pytest.raises(TypeError, match="must be a string"):
        collator(valid_batch)


@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_empty_string_field(collator, valid_batch, field):
    valid_batch[0][field] = ""

    with pytest.raises(ValueError, match="cannot be empty"):
        collator(valid_batch)


@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_whitespace_only_field(collator, valid_batch, field):
    valid_batch[0][field] = "   \n\t "

    with pytest.raises(ValueError, match="cannot be empty"):
        collator(valid_batch)


# --------------------------------------------------
# Successful Collation
# --------------------------------------------------

def test_collate_valid_batch(collator, valid_batch):
    result = collator(valid_batch)

    assert set(result.keys()) == {
        "prompt_input_ids",
        "prompt_attention_mask",
        "chosen_input_ids",
        "chosen_attention_mask",
        "rejected_input_ids",
        "rejected_attention_mask",
    }


def test_output_values_are_tensors(collator, valid_batch):
    result = collator(valid_batch)

    for value in result.values():
        assert isinstance(value, torch.Tensor)


def test_output_tensors_are_two_dimensional(collator, valid_batch):
    result = collator(valid_batch)

    for value in result.values():
        assert value.ndim == 2


def test_batch_size_is_preserved(collator, valid_batch):
    result = collator(valid_batch)

    for value in result.values():
        assert value.shape[0] == 2


def test_input_ids_dtype(collator, valid_batch):
    result = collator(valid_batch)

    for key in (
        "prompt_input_ids",
        "chosen_input_ids",
        "rejected_input_ids",
    ):
        assert result[key].dtype == torch.long


def test_attention_mask_dtype(collator, valid_batch):
    result = collator(valid_batch)

    for key in (
        "prompt_attention_mask",
        "chosen_attention_mask",
        "rejected_attention_mask",
    ):
        assert result[key].dtype == torch.long


def test_attention_mask_values(collator, valid_batch):
    result = collator(valid_batch)

    for key in (
        "prompt_attention_mask",
        "chosen_attention_mask",
        "rejected_attention_mask",
    ):
        mask = result[key]

        assert torch.all((mask == 0) | (mask == 1))


# --------------------------------------------------
# Padding
# --------------------------------------------------

def test_padding_attention_mask(collator):
    result = collator._tokenize_batch([
        "Hello world",
        "Hello",
    ])

    assert result["input_ids"].shape == (2, 2)

    assert result["attention_mask"].tolist() == [
        [1, 1],
        [1, 0],
    ]


# --------------------------------------------------
# Tokenizer Configuration
# --------------------------------------------------

def test_tokenizer_called_three_times(collator, valid_batch):
    collator(valid_batch)

    assert collator.tokenizer.call_count == 3


def test_max_length_is_passed(collator, valid_batch):
    collator(valid_batch)

    for tokenizer_call in collator.tokenizer.call_args_list:
        assert tokenizer_call.kwargs["max_length"] == 10
        assert tokenizer_call.kwargs["truncation"] is True


def test_padding_enabled(collator, valid_batch):
    collator(valid_batch)

    for tokenizer_call in collator.tokenizer.call_args_list:
        assert tokenizer_call.kwargs["padding"] is True


def test_return_tensors_is_pt(collator, valid_batch):
    collator(valid_batch)

    for tokenizer_call in collator.tokenizer.call_args_list:
        assert tokenizer_call.kwargs["return_tensors"] == "pt"


def test_tokenizer_receives_correct_text_groups(
    collator,
    valid_batch,
):
    collator(valid_batch)

    calls = collator.tokenizer.call_args_list

    assert calls[0].args[0] == [
        record["prompt"] for record in valid_batch
    ]

    assert calls[1].args[0] == [
        record["chosen"] for record in valid_batch
    ]

    assert calls[2].args[0] == [
        record["rejected"] for record in valid_batch
    ]


# --------------------------------------------------
# Extra Fields
# --------------------------------------------------

def test_extra_fields_are_ignored(collator, valid_batch):
    valid_batch[0]["metadata"] = {"source": "test"}

    result = collator(valid_batch)

    assert "metadata" not in result


# --------------------------------------------------
# Single Record
# --------------------------------------------------

def test_single_record_batch(collator):
    batch = [{
        "prompt": "Question",
        "chosen": "Good answer",
        "rejected": "Bad answer",
    }]

    result = collator(batch)

    assert result["prompt_input_ids"].shape[0] == 1
    assert result["chosen_input_ids"].shape[0] == 1
    assert result["rejected_input_ids"].shape[0] == 1


# --------------------------------------------------
# Tokenizer Failures
# --------------------------------------------------

def test_tokenizer_failure(collator, valid_batch):
    collator.tokenizer.side_effect = RuntimeError(
        "Tokenizer failure"
    )

    with pytest.raises(RuntimeError, match="Tokenizer failure"):
        collator(valid_batch)


def test_tokenizer_missing_output_key(collator, valid_batch):
    collator.tokenizer.side_effect = lambda *args, **kwargs: {
        "input_ids": torch.tensor([[1, 2]])
    }

    with pytest.raises(KeyError):
        collator(valid_batch)


# --------------------------------------------------
# Large Batch
# --------------------------------------------------

def test_large_batch(collator):
    batch = [
        {
            "prompt": f"Question {index}",
            "chosen": f"Good answer {index}",
            "rejected": f"Bad answer {index}",
        }
        for index in range(100)
    ]

    result = collator(batch)

    assert result["prompt_input_ids"].shape[0] == 100
    assert result["chosen_input_ids"].shape[0] == 100
    assert result["rejected_input_ids"].shape[0] == 100


# --------------------------------------------------
# Unicode
# --------------------------------------------------

def test_unicode_batch(collator):
    batch = [{
        "prompt": "भारत में AI क्या है?",
        "chosen": "AI एक तकनीक है।",
        "rejected": "मुझे नहीं पता।",
    }]

    result = collator(batch)

    assert isinstance(result["prompt_input_ids"], torch.Tensor)
