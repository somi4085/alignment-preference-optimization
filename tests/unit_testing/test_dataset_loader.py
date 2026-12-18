
import pytest

from unittest.mock import patch, MagicMock

from datasets import Dataset, DatasetDict

from src.data.dataset_loader import PreferenceDatasetLoader


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def loader():
    return PreferenceDatasetLoader(
        dataset_name="test/preference-dataset",
        split="train",
    )


@pytest.fixture
def mock_dataset():
    return Dataset.from_dict({
        "prompt": ["Question 1", "Question 2"],
        "chosen": ["Good answer 1", "Good answer 2"],
        "rejected": ["Bad answer 1", "Bad answer 2"],
    })


@pytest.fixture
def mock_dataset_dict():
    train_dataset = Dataset.from_dict({
        "prompt": ["Train question"],
        "chosen": ["Train answer"],
        "rejected": ["Train bad answer"],
    })

    test_dataset = Dataset.from_dict({
        "prompt": ["Test question"],
        "chosen": ["Test answer"],
        "rejected": ["Test bad answer"],
    })

    return DatasetDict({
        "train": train_dataset,
        "test": test_dataset,
    })


# --------------------------------------------------
# Initialization Tests
# --------------------------------------------------

def test_default_initialization():
    loader = PreferenceDatasetLoader()

    assert loader.dataset_name == "HuggingFaceH4/ultrafeedback_binarized"
    assert loader.split == "train"
    assert loader.cache_dir is None
    assert loader.dataset is None


def test_custom_initialization():
    loader = PreferenceDatasetLoader(
        dataset_name="custom/dataset",
        split="test",
        cache_dir="cache",
    )

    assert loader.dataset_name == "custom/dataset"
    assert loader.split == "test"
    assert loader.cache_dir == "cache"
    assert loader.dataset is None


# --------------------------------------------------
# Dataset Loading Tests
# --------------------------------------------------

@patch("src.data.dataset_loader.load_dataset")
def test_load_dataset_success(
    mock_load_dataset,
    loader,
    mock_dataset,
):
    mock_load_dataset.return_value = mock_dataset

    result = loader.load_dataset()

    assert result is mock_dataset
    assert loader.dataset is mock_dataset

    mock_load_dataset.assert_called_once_with(
        "test/preference-dataset",
        split="train",
        cache_dir=None,
    )


@patch("src.data.dataset_loader.load_dataset")
def test_load_dataset_with_cache_dir(
    mock_load_dataset,
    mock_dataset,
):
    loader = PreferenceDatasetLoader(
        dataset_name="test/dataset",
        split="train",
        cache_dir="custom_cache",
    )

    mock_load_dataset.return_value = mock_dataset

    loader.load_dataset()

    mock_load_dataset.assert_called_once_with(
        "test/dataset",
        split="train",
        cache_dir="custom_cache",
    )


@patch("src.data.dataset_loader.load_dataset")
def test_load_dataset_failure(mock_load_dataset, loader):
    mock_load_dataset.side_effect = ConnectionError(
        "Network unavailable"
    )

    with pytest.raises(RuntimeError) as exc_info:
        loader.load_dataset()

    assert "Failed to load dataset" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, ConnectionError)
    assert loader.dataset is None


@patch("src.data.dataset_loader.load_dataset")
def test_load_dataset_called_only_once(
    mock_load_dataset,
    loader,
    mock_dataset,
):
    mock_load_dataset.return_value = mock_dataset

    first_result = loader.load_dataset()
    second_result = loader.load_dataset()

    assert first_result is second_result
    assert mock_load_dataset.call_count == 1


@patch("src.data.dataset_loader.load_dataset")
def test_load_dataset_retry_after_failure(
    mock_load_dataset,
    loader,
    mock_dataset,
):
    mock_load_dataset.side_effect = [
        RuntimeError("Temporary failure"),
        mock_dataset,
    ]

    with pytest.raises(RuntimeError):
        loader.load_dataset()

    result = loader.load_dataset()

    assert result is mock_dataset
    assert loader.dataset is mock_dataset
    assert mock_load_dataset.call_count == 2


# --------------------------------------------------
# get_split Tests - Dataset
# --------------------------------------------------

def test_get_split_from_dataset(
    loader,
    mock_dataset,
):
    loader.dataset = mock_dataset

    result = loader.get_split()

    assert result is mock_dataset


def test_get_split_custom_matching_split(
    mock_dataset,
):
    loader = PreferenceDatasetLoader(split="train")
    loader.dataset = mock_dataset

    result = loader.get_split("train")

    assert result is mock_dataset


def test_get_split_unavailable_split(
    loader,
    mock_dataset,
):
    loader.dataset = mock_dataset

    with pytest.raises(ValueError) as exc_info:
        loader.get_split("test")

    assert "Only split 'train' is loaded" in str(exc_info.value)


def test_get_split_empty_string_uses_default(
    loader,
    mock_dataset,
):
    loader.dataset = mock_dataset

    result = loader.get_split("")

    assert result is mock_dataset


# --------------------------------------------------
# get_split Tests - DatasetDict
# --------------------------------------------------

def test_get_split_from_dataset_dict(
    loader,
    mock_dataset_dict,
):
    loader.dataset = mock_dataset_dict

    result = loader.get_split("train")

    assert result is mock_dataset_dict["train"]


def test_get_test_split_from_dataset_dict(
    loader,
    mock_dataset_dict,
):
    loader.dataset = mock_dataset_dict

    result = loader.get_split("test")

    assert result is mock_dataset_dict["test"]


def test_get_split_missing_from_dataset_dict(
    loader,
    mock_dataset_dict,
):
    loader.dataset = mock_dataset_dict

    with pytest.raises(ValueError) as exc_info:
        loader.get_split("validation")

    assert "validation" in str(exc_info.value)
    assert "train" in str(exc_info.value)
    assert "test" in str(exc_info.value)


@patch("src.data.dataset_loader.load_dataset")
def test_get_split_loads_dataset_if_not_loaded(
    mock_load_dataset,
    loader,
    mock_dataset,
):
    mock_load_dataset.return_value = mock_dataset

    result = loader.get_split()

    assert result is mock_dataset
    mock_load_dataset.assert_called_once()


@patch("src.data.dataset_loader.load_dataset")
def test_get_split_propagates_loading_error(
    mock_load_dataset,
    loader,
):
    mock_load_dataset.side_effect = ConnectionError("Network error")

    with pytest.raises(RuntimeError):
        loader.get_split()


# --------------------------------------------------
# Dataset Information Tests
# --------------------------------------------------

def test_get_dataset_info(
    loader,
    mock_dataset,
):
    loader.dataset = mock_dataset

    info = loader.get_dataset_info()

    assert info["dataset_name"] == "test/preference-dataset"
    assert info["split"] == "train"
    assert info["num_rows"] == 2
    assert info["columns"] == [
        "prompt",
        "chosen",
        "rejected",
    ]


def test_get_dataset_info_dataset_dict(
    loader,
    mock_dataset_dict,
):
    loader.dataset = mock_dataset_dict

    info = loader.get_dataset_info()

    assert info["dataset_name"] == "test/preference-dataset"
    assert "splits" in info

    assert info["splits"]["train"]["num_rows"] == 1
    assert info["splits"]["test"]["num_rows"] == 1

    assert info["splits"]["train"]["columns"] == [
        "prompt",
        "chosen",
        "rejected",
    ]


@patch("src.data.dataset_loader.load_dataset")
def test_get_dataset_info_loads_if_not_loaded(
    mock_load_dataset,
    loader,
    mock_dataset,
):
    mock_load_dataset.return_value = mock_dataset

    info = loader.get_dataset_info()

    assert info["num_rows"] == 2
    mock_load_dataset.assert_called_once()


def test_get_dataset_info_empty_dataset(loader):
    empty_dataset = Dataset.from_dict({
        "prompt": [],
        "chosen": [],
        "rejected": [],
    })

    loader.dataset = empty_dataset

    info = loader.get_dataset_info()

    assert info["num_rows"] == 0
    assert info["columns"] == [
        "prompt",
        "chosen",
        "rejected",
    ]


# --------------------------------------------------
# Dataset Content Tests
# --------------------------------------------------

def test_loaded_dataset_content(
    loader,
    mock_dataset,
):
    loader.dataset = mock_dataset

    dataset = loader.get_split()

    assert dataset[0]["prompt"] == "Question 1"
    assert dataset[0]["chosen"] == "Good answer 1"
    assert dataset[0]["rejected"] == "Bad answer 1"


def test_dataset_length(
    loader,
    mock_dataset,
):
    loader.dataset = mock_dataset

    assert len(loader.get_split()) == 2


# --------------------------------------------------
# DatasetDict Information Edge Cases
# --------------------------------------------------

def test_dataset_dict_with_empty_split(loader):
    empty_dataset = Dataset.from_dict({
        "prompt": [],
        "chosen": [],
        "rejected": [],
    })

    dataset_dict = DatasetDict({
        "train": empty_dataset,
    })

    loader.dataset = dataset_dict

    info = loader.get_dataset_info()

    assert info["splits"]["train"]["num_rows"] == 0


def test_dataset_dict_split_names(loader):
    train_dataset = Dataset.from_dict({
        "prompt": ["A"],
    })

    test_dataset = Dataset.from_dict({
        "prompt": ["B"],
    })

    loader.dataset = DatasetDict({
        "train": train_dataset,
        "test": test_dataset,
    })

    assert loader.get_split("train") is loader.dataset["train"]
    assert loader.get_split("test") is loader.dataset["test"]
