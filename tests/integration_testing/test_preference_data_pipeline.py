
import pytest
import torch

from src.data.dataset_loader import PreferenceDatasetLoader
from src.data.preference_processor import PreferenceProcessor
from src.data.data_validator import PreferenceDataValidator
from src.data.data_collator import PreferenceDataCollator


# =========================================================
# MOCK DATASET
# =========================================================

class FakeDataset(list):

    @property
    def column_names(self):
        if not self:
            return []

        return list(self[0].keys())


# =========================================================
# MOCK TOKENIZER
# =========================================================

class FakeTokenizer:

    def __init__(self):
        self.pad_token_id = 0
        self.vocabulary = {}
        self.next_id = 1

    def _encode(self, text):

        tokens = text.split()
        token_ids = []

        for token in tokens:

            if token not in self.vocabulary:
                self.vocabulary[token] = self.next_id
                self.next_id += 1

            token_ids.append(self.vocabulary[token])

        return token_ids

    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        max_length=None,
        return_tensors=None,
    ):

        encoded = []

        for text in texts:

            token_ids = self._encode(text)

            if truncation and max_length is not None:
                token_ids = token_ids[:max_length]

            encoded.append(token_ids)

        if padding:

            max_size = max(
                len(sequence) for sequence in encoded
            )

            padded = []
            masks = []

            for sequence in encoded:

                padding_length = max_size - len(sequence)

                padded.append(
                    sequence + [self.pad_token_id] * padding_length
                )

                masks.append(
                    [1] * len(sequence) + [0] * padding_length
                )

            encoded = padded

        else:
            masks = [
                [1] * len(sequence)
                for sequence in encoded
            ]

        return {
            "input_ids": torch.tensor(
                encoded,
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                masks,
                dtype=torch.long,
            ),
        }


# =========================================================
# TEST DATA
# =========================================================

@pytest.fixture
def raw_records():

    return FakeDataset([
        {
            "prompt": "What is Python?",
            "chosen": "Python is a programming language.",
            "rejected": "Python is a database.",
        },
        {
            "prompt": [
                {"role": "user", "content": "Explain machine learning."}
            ],
            "chosen": [
                {
                    "role": "assistant",
                    "content": "Machine learning learns patterns."
                }
            ],
            "rejected": [
                {
                    "role": "assistant",
                    "content": "Machine learning is a database."
                }
            ],
        },
        {
            "prompt": "Explain AI.",
            "chosen": "AI means artificial intelligence.",
            "rejected": "AI means automobile insurance.",
        },
    ])


@pytest.fixture
def pipeline(raw_records, monkeypatch):

    import src.data.dataset_loader as loader_module

    monkeypatch.setattr(
        loader_module,
        "load_dataset",
        lambda *args, **kwargs: raw_records,
    )

    loader = PreferenceDatasetLoader(
        dataset_name="test/preference-dataset",
        split="train",
    )

    processor = PreferenceProcessor()

    validator = PreferenceDataValidator()

    tokenizer = FakeTokenizer()

    collator = PreferenceDataCollator(
        tokenizer=tokenizer,
        max_length=64,
    )

    return {
        "loader": loader,
        "processor": processor,
        "validator": validator,
        "collator": collator,
        "tokenizer": tokenizer,
    }


# =========================================================
# 1. LOADER -> PROCESSOR
# =========================================================

def test_loader_to_processor(pipeline):

    loader = pipeline["loader"]
    processor = pipeline["processor"]

    dataset = loader.load_dataset()

    processed = processor.process_dataset(dataset)

    assert len(dataset) == 3
    assert len(processed) == 3

    assert all(
        isinstance(record[field], str)
        for record in processed
        for field in ("prompt", "chosen", "rejected")
    )


def test_loader_caches_dataset(pipeline):

    loader = pipeline["loader"]

    first = loader.load_dataset()
    second = loader.load_dataset()

    assert first is second


def test_loader_dataset_info(pipeline):

    loader = pipeline["loader"]

    info = loader.get_dataset_info()

    assert info["dataset_name"] == "test/preference-dataset"
    assert info["split"] == "train"
    assert info["num_rows"] == 3

    assert "prompt" in info["columns"]
    assert "chosen" in info["columns"]
    assert "rejected" in info["columns"]


# =========================================================
# 2. PROCESSOR -> VALIDATOR
# =========================================================

def test_processor_to_validator(pipeline):

    dataset = pipeline["loader"].load_dataset()

    processed = pipeline["processor"].process_dataset(dataset)

    report = pipeline["validator"].validate_dataset(processed)

    assert report["total_records"] == 3
    assert report["valid_records"] == 3
    assert report["invalid_records"] == 0
    assert report["validation_passed"] is True


def test_processor_normalizes_conversation_records(pipeline):

    dataset = pipeline["loader"].load_dataset()

    processed = pipeline["processor"].process_dataset(dataset)

    conversation_record = processed[1]

    assert isinstance(conversation_record["prompt"], str)
    assert "user:" in conversation_record["prompt"]

    assert isinstance(conversation_record["chosen"], str)
    assert "assistant:" in conversation_record["chosen"]


def test_processor_report_after_integration(pipeline):

    dataset = pipeline["loader"].load_dataset()

    processor = pipeline["processor"]

    processor.process_dataset(dataset)

    report = processor.get_processing_report()

    assert report["total_records"] == 3
    assert report["processed_records"] == 3
    assert report["failed_records"] == 0
    assert report["success_rate"] == 100.0


# =========================================================
# 3. VALIDATOR -> COLLATOR
# =========================================================

def test_validator_to_collator(pipeline):

    dataset = pipeline["loader"].load_dataset()

    processed = pipeline["processor"].process_dataset(dataset)

    report = pipeline["validator"].validate_dataset(processed)

    assert report["validation_passed"] is True

    batch = pipeline["collator"](processed)

    assert len(batch["prompt_input_ids"]) == 3
    assert len(batch["chosen_input_ids"]) == 3
    assert len(batch["rejected_input_ids"]) == 3


def test_collator_returns_expected_keys(pipeline):

    dataset = pipeline["loader"].load_dataset()

    processed = pipeline["processor"].process_dataset(dataset)

    batch = pipeline["collator"](processed)

    expected_keys = {
        "prompt_input_ids",
        "prompt_attention_mask",
        "chosen_input_ids",
        "chosen_attention_mask",
        "rejected_input_ids",
        "rejected_attention_mask",
    }

    assert set(batch.keys()) == expected_keys


def test_collator_returns_tensors(pipeline):

    dataset = pipeline["loader"].load_dataset()

    processed = pipeline["processor"].process_dataset(dataset)

    batch = pipeline["collator"](processed)

    for tensor in batch.values():

        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.long
        assert tensor.ndim == 2


def test_collator_attention_masks_are_valid(pipeline):

    dataset = pipeline["loader"].load_dataset()

    processed = pipeline["processor"].process_dataset(dataset)

    batch = pipeline["collator"](processed)

    for key in (
        "prompt_attention_mask",
        "chosen_attention_mask",
        "rejected_attention_mask",
    ):

        mask = batch[key]

        assert torch.all(
            (mask == 0) | (mask == 1)
        ).item()

        assert torch.all(mask.sum(dim=1) > 0).item()


def test_collator_padding_matches_attention_mask(pipeline):

    dataset = pipeline["loader"].load_dataset()

    processed = pipeline["processor"].process_dataset(dataset)

    batch = pipeline["collator"](processed)

    pad_id = pipeline["tokenizer"].pad_token_id

    pairs = [
        ("prompt_input_ids", "prompt_attention_mask"),
        ("chosen_input_ids", "chosen_attention_mask"),
        ("rejected_input_ids", "rejected_attention_mask"),
    ]

    for ids_key, mask_key in pairs:

        input_ids = batch[ids_key]
        attention_mask = batch[mask_key]

        padding_positions = attention_mask == 0

        assert torch.all(
            input_ids[padding_positions] == pad_id
        ).item()


# =========================================================
# 4. COMPLETE DATA PIPELINE
# =========================================================

def test_complete_preference_data_pipeline(pipeline):

    # Step 1: Load
    dataset = pipeline["loader"].load_dataset()

    # Step 2: Normalize
    processed = pipeline["processor"].process_dataset(
        dataset,
        skip_invalid=True,
    )

    # Step 3: Validate
    report = pipeline["validator"].validate_dataset(processed)

    assert report["validation_passed"] is True

    # Step 4: Collate
    batch = pipeline["collator"](processed)

    # Final checks
    batch_size = len(processed)

    assert batch["prompt_input_ids"].shape[0] == batch_size
    assert batch["chosen_input_ids"].shape[0] == batch_size
    assert batch["rejected_input_ids"].shape[0] == batch_size

    assert all(
        torch.isfinite(tensor.float()).all().item()
        for tensor in batch.values()
    )


# =========================================================
# 5. INVALID DATA HANDLING
# =========================================================

def test_pipeline_skips_invalid_records(pipeline):

    dataset = FakeDataset([
        {
            "prompt": "Valid prompt",
            "chosen": "Good answer",
            "rejected": "Bad answer",
        },
        {
            "prompt": "",
            "chosen": "Answer",
            "rejected": "Other answer",
        },
        {
            "prompt": "Another valid prompt",
            "chosen": "Correct response",
            "rejected": "Incorrect response",
        },
    ])

    processor = pipeline["processor"]

    processed = processor.process_dataset(
        dataset,
        skip_invalid=True,
    )

    report = processor.get_processing_report()

    assert len(processed) == 2
    assert report["total_records"] == 3
    assert report["processed_records"] == 2
    assert report["failed_records"] == 1

    validation = pipeline["validator"].validate_dataset(processed)

    assert validation["validation_passed"] is True


def test_pipeline_rejects_identical_responses(pipeline):

    dataset = FakeDataset([
        {
            "prompt": "Question",
            "chosen": "Same answer",
            "rejected": "Same answer",
        }
    ])

    processed = pipeline["processor"].process_dataset(dataset)

    assert len(processed) == 0

    report = pipeline["processor"].get_processing_report()

    assert report["failed_records"] == 1


def test_pipeline_fails_when_invalid_record_not_skipped(pipeline):

    dataset = FakeDataset([
        {
            "prompt": "",
            "chosen": "Answer",
            "rejected": "Different answer",
        }
    ])

    with pytest.raises(ValueError):

        pipeline["processor"].process_dataset(
            dataset,
            skip_invalid=False,
        )


# =========================================================
# 6. DATA INTEGRITY
# =========================================================

def test_pipeline_does_not_modify_raw_dataset(pipeline):

    dataset = pipeline["loader"].load_dataset()

    original_prompt = dataset[0]["prompt"]

    pipeline["processor"].process_dataset(dataset)

    assert dataset[0]["prompt"] == original_prompt


def test_pipeline_preserves_record_order(pipeline):

    dataset = pipeline["loader"].load_dataset()

    processed = pipeline["processor"].process_dataset(dataset)

    assert processed[0]["prompt"] == "What is Python?"

    assert "Explain machine learning." in processed[1]["prompt"]

    assert processed[2]["prompt"] == "Explain AI."


def test_pipeline_batch_sizes_are_consistent(pipeline):

    dataset = pipeline["loader"].load_dataset()

    processed = pipeline["processor"].process_dataset(dataset)

    batch = pipeline["collator"](processed)

    sizes = {
        tensor.shape[0]
        for tensor in batch.values()
    }

    assert sizes == {len(processed)}
