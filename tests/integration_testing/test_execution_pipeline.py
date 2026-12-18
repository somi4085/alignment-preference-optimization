import sys
import json
import random
import torch
from pathlib import Path
from unittest.mock import patch
from unittest.mock import MagicMock, patch
import pytest
from datasets import Dataset


from scripts import prepare_dataset as preparation
from scripts import download_model as downloader


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture
def sample_records():
    return [
        {
            "prompt": f"Prompt {i}",
            "chosen": f"Preferred response {i}",
            "rejected": f"Rejected response {i}",
        }
        for i in range(10)
    ]


@pytest.fixture
def raw_dataset(sample_records):
    return Dataset.from_list(sample_records)


@pytest.fixture
def output_dir(tmp_path):
    return tmp_path / "processed"


# ---------------------------------------------------------
# 1. Complete Dataset Preparation
# ---------------------------------------------------------

def test_prepare_dataset_success(
    raw_dataset,
    output_dir,
):
    with patch.object(
        preparation,
        "load_dataset",
        return_value=raw_dataset,
    ) as mock_load:

        report = preparation.prepare_dataset(
            dataset_name="test/preference-dataset",
            split="train",
            output_dir=str(output_dir),
            validation_ratio=0.2,
            seed=42,
        )

    mock_load.assert_called_once_with(
        "test/preference-dataset",
        split="train",
        cache_dir=None,
    )

    assert report["total_records"] == 10
    assert report["valid_records"] == 10
    assert report["invalid_records"] == 0
    assert report["train_records"] == 8
    assert report["validation_records"] == 2

    assert (output_dir / "train.jsonl").exists()
    assert (output_dir / "validation.jsonl").exists()
    assert (output_dir / "failed_records.json").exists()
    assert (output_dir / "dataset_report.json").exists()


# ---------------------------------------------------------
# 2. Invalid Records Handling
# ---------------------------------------------------------

def test_prepare_dataset_with_invalid_records(
    output_dir,
):
    records = [
        {
            "prompt": "Prompt 1",
            "chosen": "Good response",
            "rejected": "Bad response",
        },
        {
            "prompt": "Prompt 2",
            "chosen": "",
            "rejected": "Bad response",
        },
        {
            "prompt": "Prompt 3",
            "chosen": "Same response",
            "rejected": "Same response",
        },
        {
            "prompt": "Prompt 4",
            "chosen": "Good response",
            "rejected": "Bad response",
        },
    ]

    raw_data = Dataset.from_list(records)

    with patch.object(
        preparation,
        "load_dataset",
        return_value=raw_data,
    ):

        report = preparation.prepare_dataset(
            output_dir=str(output_dir),
            validation_ratio=0.5,
        )

    assert report["total_records"] == 4
    assert report["valid_records"] == 2
    assert report["invalid_records"] == 2

    failure_file = output_dir / "failed_records.json"

    with failure_file.open(
        "r",
        encoding="utf-8",
    ) as file:
        failures = json.load(file)

    assert failures["total_failures"] == 2
    assert len(failures["failures"]) == 2

    failed_indices = {
        item["record_index"]
        for item in failures["failures"]
    }

    assert failed_indices == {1, 2}


# ---------------------------------------------------------
# 3. Actual JSONL Content Validation
# ---------------------------------------------------------

def test_saved_dataset_content(
    raw_dataset,
    output_dir,
):
    with patch.object(
        preparation,
        "load_dataset",
        return_value=raw_dataset,
    ):

        preparation.prepare_dataset(
            output_dir=str(output_dir),
            validation_ratio=0.2,
            seed=42,
        )

    train_file = output_dir / "train.jsonl"
    validation_file = output_dir / "validation.jsonl"

    with train_file.open(
        "r",
        encoding="utf-8",
    ) as file:
        train_records = [
            json.loads(line)
            for line in file
        ]

    with validation_file.open(
        "r",
        encoding="utf-8",
    ) as file:
        validation_records = [
            json.loads(line)
            for line in file
        ]

    assert len(train_records) == 8
    assert len(validation_records) == 2

    for record in train_records + validation_records:
        assert set(record.keys()) == {
            "prompt",
            "chosen",
            "rejected",
        }

        assert record["prompt"]
        assert record["chosen"]
        assert record["rejected"]


# ---------------------------------------------------------
# 4. Dataset Split Integrity
# ---------------------------------------------------------

def test_dataset_split_has_no_overlap(
    raw_dataset,
    output_dir,
):
    with patch.object(
        preparation,
        "load_dataset",
        return_value=raw_dataset,
    ):

        preparation.prepare_dataset(
            output_dir=str(output_dir),
            validation_ratio=0.2,
            seed=42,
        )

    with (output_dir / "train.jsonl").open(
        "r",
        encoding="utf-8",
    ) as file:
        train_records = [
            json.loads(line)
            for line in file
        ]

    with (output_dir / "validation.jsonl").open(
        "r",
        encoding="utf-8",
    ) as file:
        validation_records = [
            json.loads(line)
            for line in file
        ]

    train_prompts = {
        record["prompt"]
        for record in train_records
    }

    validation_prompts = {
        record["prompt"]
        for record in validation_records
    }

    assert train_prompts.isdisjoint(validation_prompts)

    combined_prompts = train_prompts | validation_prompts

    assert len(combined_prompts) == 10


# ---------------------------------------------------------
# 5. Reproducibility
# ---------------------------------------------------------

def test_dataset_split_reproducibility(
    sample_records,
):
    train_1, validation_1 = preparation.split_dataset(
        sample_records,
        validation_ratio=0.2,
        seed=42,
    )

    train_2, validation_2 = preparation.split_dataset(
        sample_records,
        validation_ratio=0.2,
        seed=42,
    )

    assert train_1.to_list() == train_2.to_list()
    assert validation_1.to_list() == validation_2.to_list()


def test_dataset_split_changes_with_different_seed(
    sample_records,
):
    train_1, validation_1 = preparation.split_dataset(
        sample_records,
        validation_ratio=0.3,
        seed=42,
    )

    train_2, validation_2 = preparation.split_dataset(
        sample_records,
        validation_ratio=0.3,
        seed=99,
    )

    first_split = (
        train_1.to_list(),
        validation_1.to_list(),
    )

    second_split = (
        train_2.to_list(),
        validation_2.to_list(),
    )

    assert first_split != second_split


# ---------------------------------------------------------
# 6. Failure: Dataset Loading
# ---------------------------------------------------------

def test_prepare_dataset_loading_failure(
    output_dir,
):
    with patch.object(
        preparation,
        "load_dataset",
        side_effect=RuntimeError("Dataset download failed"),
    ):

        with pytest.raises(
            RuntimeError,
            match="Dataset download failed",
        ):
            preparation.prepare_dataset(
                output_dir=str(output_dir),
            )


# ---------------------------------------------------------
# 7. Failure: Insufficient Valid Records
# ---------------------------------------------------------

def test_prepare_dataset_insufficient_valid_records(
    output_dir,
):
    records = [
        {
            "prompt": "Prompt 1",
            "chosen": "Good",
            "rejected": "Bad",
        },
        {
            "prompt": "Prompt 2",
            "chosen": "",
            "rejected": "Bad",
        },
    ]

    raw_data = Dataset.from_list(records)

    with patch.object(
        preparation,
        "load_dataset",
        return_value=raw_data,
    ):

        with pytest.raises(
            RuntimeError,
            match="Not enough valid records",
        ):
            preparation.prepare_dataset(
                output_dir=str(output_dir),
            )


# ---------------------------------------------------------
# 8. Invalid Dataset Configuration
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "dataset_name",
    ["", "   ", None],
)
def test_invalid_dataset_name(dataset_name):
    with pytest.raises(ValueError):
        preparation.prepare_dataset(
            dataset_name=dataset_name,
        )


@pytest.mark.parametrize(
    "split",
    ["", "   ", None],
)
def test_invalid_dataset_split(split):
    with pytest.raises(ValueError):
        preparation.prepare_dataset(
            split=split,
        )


@pytest.mark.parametrize(
    "seed",
    [-1, 1.5, True, "42"],
)
def test_invalid_seed(seed):
    with pytest.raises(ValueError):
        preparation.prepare_dataset(
            seed=seed,
        )


@pytest.mark.parametrize(
    "validation_ratio",
    [0, 1, -0.1, 1.1],
)
def test_invalid_validation_ratio(
    validation_ratio,
    output_dir,
):
    raw_data = Dataset.from_list([
        {
            "prompt": "Prompt 1",
            "chosen": "Good 1",
            "rejected": "Bad 1",
        },
        {
            "prompt": "Prompt 2",
            "chosen": "Good 2",
            "rejected": "Bad 2",
        },
    ])

    with patch.object(
        preparation,
        "load_dataset",
        return_value=raw_data,
    ):

        with pytest.raises(ValueError):
            preparation.prepare_dataset(
                output_dir=str(output_dir),
                validation_ratio=validation_ratio,
            )


# ---------------------------------------------------------
# 9. Output Directory Handling
# ---------------------------------------------------------

def test_relative_output_directory(
    raw_dataset,
    tmp_path,
    monkeypatch,
):
    project_dir = tmp_path / "project"

    project_dir.mkdir()

    monkeypatch.setattr(
        preparation,
        "PROJECT_ROOT",
        project_dir,
    )

    with patch.object(
        preparation,
        "load_dataset",
        return_value=raw_dataset,
    ):

        report = preparation.prepare_dataset(
            output_dir="data/processed",
            validation_ratio=0.2,
        )

    expected_dir = project_dir / "data" / "processed"

    assert expected_dir.exists()

    assert Path(
        report["train_file"]
    ).exists()

    assert Path(
        report["validation_file"]
    ).exists()


def test_absolute_output_directory(
    raw_dataset,
    tmp_path,
):
    absolute_dir = tmp_path / "absolute_output"

    with patch.object(
        preparation,
        "load_dataset",
        return_value=raw_dataset,
    ):

        report = preparation.prepare_dataset(
            output_dir=str(absolute_dir),
            validation_ratio=0.2,
        )

    assert Path(report["train_file"]).parent == absolute_dir


# ---------------------------------------------------------
# 10. Dataset Loading Arguments
# ---------------------------------------------------------

def test_dataset_loading_arguments(
    raw_dataset,
    output_dir,
):
    with patch.object(
        preparation,
        "load_dataset",
        return_value=raw_dataset,
    ) as mock_load:

        preparation.prepare_dataset(
            dataset_name="custom/dataset",
            split="test",
            output_dir=str(output_dir),
            cache_dir="custom/cache",
        )

    mock_load.assert_called_once_with(
        "custom/dataset",
        split="test",
        cache_dir="custom/cache",
    )


# ---------------------------------------------------------
# 11. Processing Report Integrity
# ---------------------------------------------------------

def test_processing_report_content(
    raw_dataset,
    output_dir,
):
    with patch.object(
        preparation,
        "load_dataset",
        return_value=raw_dataset,
    ):

        report = preparation.prepare_dataset(
            dataset_name="test/dataset",
            split="train",
            output_dir=str(output_dir),
            validation_ratio=0.2,
            seed=42,
        )

    report_path = output_dir / "dataset_report.json"

    with report_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        saved_report = json.load(file)

    assert saved_report == report

    assert report["dataset_name"] == "test/dataset"
    assert report["source_split"] == "train"
    assert report["total_records"] == 10
    assert report["valid_records"] == 10
    assert report["invalid_records"] == 0
    assert report["seed"] == 42
    assert report["validation_ratio"] == 0.2


# ---------------------------------------------------------
# 12. Conversation Normalization
# ---------------------------------------------------------

def test_chat_conversation_normalization():
    conversation = [
        {
            "role": "user",
            "content": "  Explain AI.  ",
        },
        {
            "role": "assistant",
            "content": "  AI means Artificial Intelligence.  ",
        },
    ]

    result = preparation.convert_conversation(
        conversation
    )

    assert result == (
        "user: Explain AI.\n"
        "assistant: AI means Artificial Intelligence."
    )


def test_string_conversation_normalization():
    result = preparation.convert_conversation(
        "  Explain AI.  "
    )

    assert result == "Explain AI."


def test_invalid_chat_message():
    conversation = [
        {
            "role": "user",
            "content": "",
        }
    ]

    with pytest.raises(
        ValueError,
        match="Message content cannot be empty",
    ):
        preparation.convert_conversation(
            conversation
        )




# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture
def mock_tokenizer():
    tokenizer = MagicMock()
    tokenizer.pad_token = None
    tokenizer.eos_token = "<|endoftext|>"
    tokenizer.save_pretrained = MagicMock()
    return tokenizer


@pytest.fixture
def mock_model():
    model = MagicMock()
    model.to.return_value = model
    model.eval.return_value = model
    model.save_pretrained = MagicMock()
    return model


# ---------------------------------------------------------
# 1. Successful Download Pipeline
# ---------------------------------------------------------

def test_download_model_success(
    tmp_path,
    mock_tokenizer,
    mock_model,
):
    output_dir = tmp_path / "model"

    with (
        patch.object(
            downloader.AutoTokenizer,
            "from_pretrained",
            return_value=mock_tokenizer,
        ) as tokenizer_loader,
        patch.object(
            downloader.AutoModelForCausalLM,
            "from_pretrained",
            return_value=mock_model,
        ) as model_loader,
        patch.object(
            downloader,
            "resolve_device",
            return_value=torch.device("cpu"),
        ),
    ):

        result = downloader.download_model(
            model_name="test/model",
            output_dir=str(output_dir),
            device="cpu",
        )

    assert result == output_dir.resolve()

    tokenizer_loader.assert_called_once_with(
        "test/model",
        force_download=False,
    )

    model_loader.assert_called_once_with(
        "test/model",
        force_download=False,
    )

    mock_model.to.assert_called_once_with(
        torch.device("cpu")
    )

    mock_model.eval.assert_called_once()

    mock_tokenizer.save_pretrained.assert_called_once_with(
        output_dir.resolve()
    )

    mock_model.save_pretrained.assert_called_once_with(
        output_dir.resolve(),
        safe_serialization=True,
    )


# ---------------------------------------------------------
# 2. PAD Token Handling
# ---------------------------------------------------------

def test_missing_pad_token_is_initialized(
    tmp_path,
    mock_tokenizer,
    mock_model,
):
    assert mock_tokenizer.pad_token is None

    with (
        patch.object(
            downloader.AutoTokenizer,
            "from_pretrained",
            return_value=mock_tokenizer,
        ),
        patch.object(
            downloader.AutoModelForCausalLM,
            "from_pretrained",
            return_value=mock_model,
        ),
        patch.object(
            downloader,
            "resolve_device",
            return_value=torch.device("cpu"),
        ),
    ):

        downloader.download_model(
            output_dir=str(tmp_path / "model"),
        )

    assert mock_tokenizer.pad_token == "<|endoftext|>"


def test_existing_pad_token_is_preserved(
    tmp_path,
    mock_tokenizer,
    mock_model,
):
    mock_tokenizer.pad_token = "<PAD>"

    with (
        patch.object(
            downloader.AutoTokenizer,
            "from_pretrained",
            return_value=mock_tokenizer,
        ),
        patch.object(
            downloader.AutoModelForCausalLM,
            "from_pretrained",
            return_value=mock_model,
        ),
        patch.object(
            downloader,
            "resolve_device",
            return_value=torch.device("cpu"),
        ),
    ):

        downloader.download_model(
            output_dir=str(tmp_path / "model"),
        )

    assert mock_tokenizer.pad_token == "<PAD>"


# ---------------------------------------------------------
# 3. Existing Output Directory
# ---------------------------------------------------------

def test_existing_directory_skips_download(
    tmp_path,
):
    output_dir = tmp_path / "existing_model"
    output_dir.mkdir()

    existing_file = output_dir / "existing.txt"
    existing_file.write_text(
        "Existing model",
        encoding="utf-8",
    )

    with (
        patch.object(
            downloader.AutoTokenizer,
            "from_pretrained",
        ) as tokenizer_loader,
        patch.object(
            downloader.AutoModelForCausalLM,
            "from_pretrained",
        ) as model_loader,
        patch.object(
            downloader,
            "resolve_device",
            return_value=torch.device("cpu"),
        ),
    ):

        result = downloader.download_model(
            output_dir=str(output_dir),
        )

    assert result == output_dir.resolve()

    tokenizer_loader.assert_not_called()
    model_loader.assert_not_called()

    assert existing_file.read_text(
        encoding="utf-8"
    ) == "Existing model"


# ---------------------------------------------------------
# 4. Force Download
# ---------------------------------------------------------

def test_force_download_loads_model_again(
    tmp_path,
    mock_tokenizer,
    mock_model,
):
    output_dir = tmp_path / "existing_model"
    output_dir.mkdir()

    (output_dir / "existing.txt").write_text(
        "Old file",
        encoding="utf-8",
    )

    with (
        patch.object(
            downloader.AutoTokenizer,
            "from_pretrained",
            return_value=mock_tokenizer,
        ) as tokenizer_loader,
        patch.object(
            downloader.AutoModelForCausalLM,
            "from_pretrained",
            return_value=mock_model,
        ) as model_loader,
        patch.object(
            downloader,
            "resolve_device",
            return_value=torch.device("cpu"),
        ),
    ):

        downloader.download_model(
            output_dir=str(output_dir),
            force_download=True,
        )

    tokenizer_loader.assert_called_once_with(
        downloader.DEFAULT_MODEL_NAME,
        force_download=True,
    )

    model_loader.assert_called_once_with(
        downloader.DEFAULT_MODEL_NAME,
        force_download=True,
    )


# ---------------------------------------------------------
# 5. Invalid Model Configuration
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "model_name",
    ["", "   ", None],
)
def test_invalid_model_name(
    model_name,
    tmp_path,
):
    with pytest.raises(ValueError):
        downloader.download_model(
            model_name=model_name,
            output_dir=str(tmp_path / "model"),
        )


@pytest.mark.parametrize(
    "force_download",
    ["true", 1, None],
)
def test_invalid_force_download_type(
    force_download,
    tmp_path,
):
    with pytest.raises(TypeError):
        downloader.download_model(
            output_dir=str(tmp_path / "model"),
            force_download=force_download,
        )


# ---------------------------------------------------------
# 6. Device Resolution
# ---------------------------------------------------------

def test_resolve_auto_device_cpu():
    with patch.object(
        downloader.torch.cuda,
        "is_available",
        return_value=False,
    ):
        device = downloader.resolve_device("auto")

    assert device == torch.device("cpu")


def test_resolve_auto_device_cuda():
    with patch.object(
        downloader.torch.cuda,
        "is_available",
        return_value=True,
    ):
        device = downloader.resolve_device("auto")

    assert device == torch.device("cuda")


def test_resolve_cpu_device():
    device = downloader.resolve_device("cpu")

    assert device == torch.device("cpu")


def test_resolve_cuda_unavailable():
    with (
        patch.object(
            downloader.torch.cuda,
            "is_available",
            return_value=False,
        ),
        pytest.raises(
            RuntimeError,
            match="CUDA was requested",
        ),
    ):
        downloader.resolve_device("cuda")


def test_resolve_invalid_device():
    with pytest.raises(
        ValueError,
        match="Invalid device",
    ):
        downloader.resolve_device("invalid-device")


def test_resolve_unsupported_device_type():
    with pytest.raises(
        ValueError,
        match="Only CPU and CUDA",
    ):
        downloader.resolve_device("mps")


def test_resolve_nonexistent_cuda_index():
    with (
        patch.object(
            downloader.torch.cuda,
            "is_available",
            return_value=True,
        ),
        patch.object(
            downloader.torch.cuda,
            "device_count",
            return_value=1,
        ),
        pytest.raises(
            ValueError,
            match="does not exist",
        ),
    ):
        downloader.resolve_device("cuda:1")


# ---------------------------------------------------------
# 7. Tokenizer Download Failure
# ---------------------------------------------------------

def test_tokenizer_download_failure(
    tmp_path,
):
    with (
        patch.object(
            downloader.AutoTokenizer,
            "from_pretrained",
            side_effect=RuntimeError(
                "Tokenizer download failed"
            ),
        ),
        patch.object(
            downloader,
            "resolve_device",
            return_value=torch.device("cpu"),
        ),
        pytest.raises(
            RuntimeError,
            match="Tokenizer download failed",
        ),
    ):

        downloader.download_model(
            output_dir=str(tmp_path / "model"),
        )


# ---------------------------------------------------------
# 8. Model Download Failure
# ---------------------------------------------------------

def test_model_download_failure(
    tmp_path,
    mock_tokenizer,
):
    with (
        patch.object(
            downloader.AutoTokenizer,
            "from_pretrained",
            return_value=mock_tokenizer,
        ),
        patch.object(
            downloader.AutoModelForCausalLM,
            "from_pretrained",
            side_effect=RuntimeError(
                "Model download failed"
            ),
        ),
        patch.object(
            downloader,
            "resolve_device",
            return_value=torch.device("cpu"),
        ),
        pytest.raises(
            RuntimeError,
            match="Model download failed",
        ),
    ):

        downloader.download_model(
            output_dir=str(tmp_path / "model"),
        )


# ---------------------------------------------------------
# 9. Model Saving Failure
# ---------------------------------------------------------

def test_model_saving_failure(
    tmp_path,
    mock_tokenizer,
    mock_model,
):
    mock_model.save_pretrained.side_effect = OSError(
        "Model saving failed"
    )

    with (
        patch.object(
            downloader.AutoTokenizer,
            "from_pretrained",
            return_value=mock_tokenizer,
        ),
        patch.object(
            downloader.AutoModelForCausalLM,
            "from_pretrained",
            return_value=mock_model,
        ),
        patch.object(
            downloader,
            "resolve_device",
            return_value=torch.device("cpu"),
        ),
        pytest.raises(
            OSError,
            match="Model saving failed",
        ),
    ):

        downloader.download_model(
            output_dir=str(tmp_path / "model"),
        )


# ---------------------------------------------------------
# 10. CLI Argument Parsing
# ---------------------------------------------------------

def test_parse_arguments_defaults():
    with patch.object(
        sys,
        "argv",
        ["download_model.py"],
    ):
        args = downloader.parse_arguments()

    assert args.model_name == downloader.DEFAULT_MODEL_NAME
    assert args.output_dir is None
    assert args.device == "auto"
    assert args.force_download is False


def test_parse_arguments_custom_values():
    arguments = [
        "download_model.py",
        "--model-name",
        "test/custom-model",
        "--output-dir",
        "custom/models",
        "--device",
        "cpu",
        "--force-download",
    ]

    with patch.object(
        sys,
        "argv",
        arguments,
    ):
        args = downloader.parse_arguments()

    assert args.model_name == "test/custom-model"
    assert args.output_dir == "custom/models"
    assert args.device == "cpu"
    assert args.force_download is True


# ---------------------------------------------------------
# 11. Main Function
# ---------------------------------------------------------

def test_main_success():
    with (
        patch.object(
            downloader,
            "configure_logging",
        ),
        patch.object(
            downloader,
            "parse_arguments",
            return_value=MagicMock(
                model_name="test/model",
                output_dir="models/test",
                device="cpu",
                force_download=False,
            ),
        ),
        patch.object(
            downloader,
            "download_model",
        ) as download,
    ):

        result = downloader.main()

    assert result == 0
    download.assert_called_once_with(
        model_name="test/model",
        output_dir="models/test",
        device="cpu",
        force_download=False,
    )


def test_main_failure():
    with (
        patch.object(
            downloader,
            "configure_logging",
        ),
        patch.object(
            downloader,
            "parse_arguments",
            return_value=MagicMock(
                model_name="test/model",
                output_dir="models/test",
                device="cpu",
                force_download=False,
            ),
        ),
        patch.object(
            downloader,
            "download_model",
            side_effect=RuntimeError("Download failed"),
        ),
    ):

        result = downloader.main()

    assert result == 1
