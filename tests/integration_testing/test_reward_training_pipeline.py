
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from scripts import train_reward_model as script


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture
def sample_records():
    return [
        {
            "prompt": "Explain AI.",
            "chosen": "AI means Artificial Intelligence.",
            "rejected": "AI is a fruit.",
        },
        {
            "prompt": "Explain ML.",
            "chosen": "ML is Machine Learning.",
            "rejected": "ML is a programming language.",
        },
        {
            "prompt": "Explain NLP.",
            "chosen": "NLP processes human language.",
            "rejected": "NLP is a database.",
        },
        {
            "prompt": "Explain Python.",
            "chosen": "Python is a programming language.",
            "rejected": "Python is an operating system.",
        },
    ]


@pytest.fixture
def dataset_files(tmp_path, sample_records):
    train_file = tmp_path / "train.jsonl"
    validation_file = tmp_path / "validation.jsonl"

    with train_file.open("w", encoding="utf-8") as file:
        for record in sample_records:
            file.write(json.dumps(record) + "\n")

    with validation_file.open("w", encoding="utf-8") as file:
        for record in sample_records[:2]:
            file.write(json.dumps(record) + "\n")

    return train_file, validation_file


@pytest.fixture
def mock_logger():
    logger = MagicMock()
    logger.close = MagicMock()
    return logger


@pytest.fixture
def mock_tokenizer():
    tokenizer = MagicMock()
    tokenizer.pad_token = None
    tokenizer.eos_token = "<EOS>"
    return tokenizer


@pytest.fixture
def mock_reward_model():
    model = torch.nn.Linear(2, 1)
    model.to = MagicMock(return_value=model)
    model.train = MagicMock()
    model.eval = MagicMock()
    return model


@pytest.fixture
def mock_trainer():
    trainer = MagicMock()
    trainer.train_epoch.return_value = {
        "loss": 0.45,
        "preference_accuracy": 0.80,
        "reward_margin": 1.2,
    }
    return trainer


@pytest.fixture
def mock_evaluator():
    evaluator = MagicMock()
    evaluator.evaluate.return_value = {
        "preference_accuracy": 0.85,
        "mean_chosen_reward": 1.5,
        "mean_rejected_reward": 0.5,
        "mean_reward_margin": 1.0,
    }
    return evaluator


@pytest.fixture
def mock_checkpoint_manager():
    manager = MagicMock()
    manager.save_best_checkpoint.return_value = True
    return manager


# ---------------------------------------------------------
# 1. JSONL Dataset Loading
# ---------------------------------------------------------

def test_load_preference_data_success(dataset_files):
    train_file, _ = dataset_files

    records = script.load_preference_data(train_file)

    assert len(records) == 4

    for record in records:
        assert set(record) == {
            "prompt",
            "chosen",
            "rejected",
        }


def test_load_preference_data_missing_file(tmp_path):
    missing_file = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError):
        script.load_preference_data(missing_file)


def test_load_preference_data_invalid_json(tmp_path):
    file_path = tmp_path / "invalid.jsonl"

    valid_record = {
        "prompt": "Question",
        "chosen": "Good answer",
        "rejected": "Bad answer",
    }

    file_path.write_text(
        json.dumps(valid_record) + "\n"
        + "invalid json\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Invalid JSON at line 2",
    ):
        script.load_preference_data(file_path)


def test_load_preference_data_non_dictionary_record(tmp_path):
    file_path = tmp_path / "invalid.jsonl"

    file_path.write_text(
        '"plain string"\n',
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="must be a dictionary",
    ):
        script.load_preference_data(file_path)


@pytest.mark.parametrize(
    "record",
    [
        {
            "prompt": "",
            "chosen": "Good",
            "rejected": "Bad",
        },
        {
            "prompt": "Question",
            "chosen": "",
            "rejected": "Bad",
        },
        {
            "prompt": "Question",
            "chosen": "Good",
            "rejected": "",
        },
        {
            "prompt": "Question",
            "chosen": "Same",
            "rejected": "Same",
        },
        {
            "prompt": "Question",
            "chosen": None,
            "rejected": "Bad",
        },
    ],
)
def test_load_preference_data_invalid_record(
    tmp_path,
    record,
):
    file_path = tmp_path / "invalid_record.jsonl"

    file_path.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        script.load_preference_data(file_path)


def test_load_preference_data_empty_file(tmp_path):
    file_path = tmp_path / "empty.jsonl"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="No valid records",
    ):
        script.load_preference_data(file_path)


def test_load_preference_data_skips_blank_lines(tmp_path):
    file_path = tmp_path / "records.jsonl"

    record = {
        "prompt": "Question",
        "chosen": "Good",
        "rejected": "Bad",
    }

    file_path.write_text(
        "\n" + json.dumps(record) + "\n\n",
        encoding="utf-8",
    )

    records = script.load_preference_data(file_path)

    assert len(records) == 1


# ---------------------------------------------------------
# 2. Training Configuration Validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "config",
    [
        {"epochs": 0, "learning_rate": 1e-5, "seed": 42},
        {"epochs": -1, "learning_rate": 1e-5, "seed": 42},
        {"epochs": True, "learning_rate": 1e-5, "seed": 42},
        {"epochs": 1.5, "learning_rate": 1e-5, "seed": 42},
        {"epochs": 1, "learning_rate": 0, "seed": 42},
        {"epochs": 1, "learning_rate": -1e-5, "seed": 42},
        {"epochs": 1, "learning_rate": 1e-5, "seed": -1},
        {"epochs": 1, "learning_rate": 1e-5, "seed": True},
    ],
)
def test_invalid_training_configuration(config):
    with pytest.raises(ValueError):
        script.validate_training_config(config)


def test_valid_training_configuration():
    config = {
        "epochs": 3,
        "learning_rate": 1e-5,
        "seed": 42,
    }

    script.validate_training_config(config)


# ---------------------------------------------------------
# 3. YAML Configuration Loading
# ---------------------------------------------------------

def test_load_config_success(tmp_path):
    config_file = tmp_path / "config.yaml"

    config_file.write_text(
        "epochs: 5\nlearning_rate: 0.0001\nseed: 42\n",
        encoding="utf-8",
    )

    config = script.load_config(str(config_file))

    assert config["epochs"] == 5
    assert config["learning_rate"] == 0.0001
    assert config["seed"] == 42


def test_load_config_default():
    assert script.load_config(None) == {}


def test_load_config_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        script.load_config(
            str(tmp_path / "missing.yaml")
        )


def test_load_config_non_dictionary(tmp_path):
    config_file = tmp_path / "config.yaml"

    config_file.write_text(
        "- item1\n- item2\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="YAML dictionary",
    ):
        script.load_config(str(config_file))


# ---------------------------------------------------------
# 4. Device Resolution
# ---------------------------------------------------------

def test_resolve_device_cpu():
    device = script.resolve_device("cpu")

    assert device == torch.device("cpu")


def test_resolve_device_auto_cpu():
    with patch.object(
        script.torch.cuda,
        "is_available",
        return_value=False,
    ):
        device = script.resolve_device("auto")

    assert device == torch.device("cpu")


def test_resolve_device_auto_cuda():
    with patch.object(
        script.torch.cuda,
        "is_available",
        return_value=True,
    ):
        device = script.resolve_device("auto")

    assert device == torch.device("cuda")


def test_resolve_device_cuda_unavailable():
    with (
        patch.object(
            script.torch.cuda,
            "is_available",
            return_value=False,
        ),
        pytest.raises(
            RuntimeError,
            match="CUDA requested",
        ),
    ):
        script.resolve_device("cuda")


# ---------------------------------------------------------
# 5. Complete Reward Model Training Pipeline
# ---------------------------------------------------------

def test_reward_training_pipeline_success(
    tmp_path,
    dataset_files,
    mock_logger,
    mock_tokenizer,
    mock_reward_model,
    mock_trainer,
    mock_evaluator,
    mock_checkpoint_manager,
):
    train_file, validation_file = dataset_files

    checkpoint_dir = tmp_path / "checkpoints"
    log_dir = tmp_path / "logs"

    project_root = tmp_path / "project"

    with (
        patch.object(
            script,
            "PROJECT_ROOT",
            project_root,
        ),
        patch.object(
            script,
            "get_project_logger",
            return_value=mock_logger,
        ) as logger_factory,
        patch.object(
            script,
            "seed_everything",
            return_value=MagicMock(
                get_reproducibility_report=MagicMock(
                    return_value={"seed": 42}
                )
            ),
        ) as seed_mock,
        patch.object(
            script.AutoTokenizer,
            "from_pretrained",
            return_value=mock_tokenizer,
        ) as tokenizer_loader,
        patch.object(
            script,
            "RewardModel",
            return_value=mock_reward_model,
        ) as reward_model_factory,
        patch.object(
            script,
            "RewardModelTrainer",
            return_value=mock_trainer,
        ) as trainer_factory,
        patch.object(
            script,
            "RewardModelEvaluator",
            return_value=mock_evaluator,
        ) as evaluator_factory,
        patch.object(
            script,
            "CheckpointManager",
            return_value=mock_checkpoint_manager,
        ) as checkpoint_factory,
    ):

        report = script.train_reward_model(
            model_name="test/model",
            train_file=train_file,
            validation_file=validation_file,
            checkpoint_dir=checkpoint_dir,
            log_dir=log_dir,
            epochs=2,
            learning_rate=1e-5,
            seed=42,
            device="cpu",
        )

    # Model and tokenizer
    tokenizer_loader.assert_called_once_with("test/model")

    assert mock_tokenizer.pad_token == mock_tokenizer.eos_token

    reward_model_factory.assert_called_once_with(
        model_name="test/model",
        freeze_backbone=False,
    )

    mock_reward_model.to.assert_called_once_with(
        torch.device("cpu")
    )

    # Trainer and evaluator
    trainer_factory.assert_called_once_with(
        mock_reward_model,
        mock_tokenizer,
        learning_rate=1e-5,
    )

    evaluator_factory.assert_called_once_with(
        mock_reward_model,
        mock_tokenizer,
    )

    # Training and validation
    assert mock_trainer.train_epoch.call_count == 2
    assert mock_evaluator.evaluate.call_count == 2

    assert mock_reward_model.train.call_count == 2
    assert mock_reward_model.eval.call_count == 2

    # Checkpoints
    checkpoint_factory.assert_called_once_with(
        checkpoint_dir=str(checkpoint_dir)
    )

    assert mock_checkpoint_manager.save_best_checkpoint.call_count == 2
    assert mock_checkpoint_manager.save_checkpoint.call_count == 2

    # Reproducibility
    seed_mock.assert_called_once_with(
        seed=42,
        deterministic=True,
    )

    # Final report
    assert report["model_name"] == "test/model"
    assert report["device"] == "cpu"
    assert report["epochs_completed"] == 2
    assert report["training_records"] == 4
    assert report["validation_records"] == 2
    assert report["best_validation_accuracy"] == 0.85
    assert len(report["history"]) == 2

    report_path = (
        project_root
        / "experiments"
        / "reward_model"
        / "training_report.json"
    )

    assert report_path.exists()

    with report_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        saved_report = json.load(file)

    assert saved_report == report

    # Logger cleanup
    mock_logger.close.assert_called_once()


# ---------------------------------------------------------
# 6. Best Checkpoint Behavior
# ---------------------------------------------------------

def test_best_checkpoint_tracks_best_accuracy(
    tmp_path,
    dataset_files,
    mock_logger,
    mock_tokenizer,
    mock_reward_model,
    mock_trainer,
    mock_evaluator,
    mock_checkpoint_manager,
):
    train_file, validation_file = dataset_files

    mock_evaluator.evaluate.side_effect = [
        {"preference_accuracy": 0.70},
        {"preference_accuracy": 0.90},
        {"preference_accuracy": 0.80},
    ]

    mock_checkpoint_manager.save_best_checkpoint.side_effect = [
        True,
        True,
        False,
    ]

    with (
        patch.object(
            script,
            "PROJECT_ROOT",
            tmp_path / "project",
        ),
        patch.object(
            script,
            "get_project_logger",
            return_value=mock_logger,
        ),
        patch.object(
            script,
            "seed_everything",
            return_value=MagicMock(
                get_reproducibility_report=MagicMock(
                    return_value={}
                )
            ),
        ),
        patch.object(
            script.AutoTokenizer,
            "from_pretrained",
            return_value=mock_tokenizer,
        ),
        patch.object(
            script,
            "RewardModel",
            return_value=mock_reward_model,
        ),
        patch.object(
            script,
            "RewardModelTrainer",
            return_value=mock_trainer,
        ),
        patch.object(
            script,
            "RewardModelEvaluator",
            return_value=mock_evaluator,
        ),
        patch.object(
            script,
            "CheckpointManager",
            return_value=mock_checkpoint_manager,
        ),
    ):

        report = script.train_reward_model(
            train_file=train_file,
            validation_file=validation_file,
            checkpoint_dir=tmp_path / "checkpoints",
            log_dir=tmp_path / "logs",
            epochs=3,
            device="cpu",
        )

    assert report["best_validation_accuracy"] == 0.90


# ---------------------------------------------------------
# 7. Evaluator Output Validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "metrics",
    [
        {},
        {"preference_accuracy": None},
        {"preference_accuracy": "0.9"},
        {"preference_accuracy": float("nan")},
        {"preference_accuracy": float("inf")},
    ],
)
def test_invalid_evaluator_metrics(
    tmp_path,
    dataset_files,
    mock_logger,
    mock_tokenizer,
    mock_reward_model,
    mock_trainer,
    mock_evaluator,
    mock_checkpoint_manager,
    metrics,
):
    train_file, validation_file = dataset_files

    mock_evaluator.evaluate.return_value = metrics

    with (
        patch.object(
            script,
            "PROJECT_ROOT",
            tmp_path / "project",
        ),
        patch.object(
            script,
            "get_project_logger",
            return_value=mock_logger,
        ),
        patch.object(
            script,
            "seed_everything",
            return_value=MagicMock(
                get_reproducibility_report=MagicMock(
                    return_value={}
                )
            ),
        ),
        patch.object(
            script.AutoTokenizer,
            "from_pretrained",
            return_value=mock_tokenizer,
        ),
        patch.object(
            script,
            "RewardModel",
            return_value=mock_reward_model,
        ),
        patch.object(
            script,
            "RewardModelTrainer",
            return_value=mock_trainer,
        ),
        patch.object(
            script,
            "RewardModelEvaluator",
            return_value=mock_evaluator,
        ),
        patch.object(
            script,
            "CheckpointManager",
            return_value=mock_checkpoint_manager,
        ),
    ):

        with pytest.raises(
            (KeyError, TypeError, ValueError)
        ):
            script.train_reward_model(
                train_file=train_file,
                validation_file=validation_file,
                checkpoint_dir=tmp_path / "checkpoints",
                log_dir=tmp_path / "logs",
                epochs=1,
                device="cpu",
            )

    mock_logger.close.assert_called_once()


# ---------------------------------------------------------
# 8. Dataset Loading Failure and Logger Cleanup
# ---------------------------------------------------------

def test_training_dataset_loading_failure(
    tmp_path,
    mock_logger,
):
    with (
        patch.object(
            script,
            "get_project_logger",
            return_value=mock_logger,
        ),
        patch.object(
            script,
            "seed_everything",
            return_value=MagicMock(
                get_reproducibility_report=MagicMock(
                    return_value={}
                )
            ),
        ),
    ):

        with pytest.raises(FileNotFoundError):
            script.train_reward_model(
                train_file=tmp_path / "missing_train.jsonl",
                validation_file=tmp_path / "missing_validation.jsonl",
                checkpoint_dir=tmp_path / "checkpoints",
                log_dir=tmp_path / "logs",
                device="cpu",
            )

    mock_logger.close.assert_called_once()


# ---------------------------------------------------------
# 9. Trainer Failure
# ---------------------------------------------------------

def test_training_failure_closes_logger(
    tmp_path,
    dataset_files,
    mock_logger,
    mock_tokenizer,
    mock_reward_model,
    mock_trainer,
):
    train_file, validation_file = dataset_files

    mock_trainer.train_epoch.side_effect = RuntimeError(
        "Training failed"
    )

    with (
        patch.object(
            script,
            "get_project_logger",
            return_value=mock_logger,
        ),
        patch.object(
            script,
            "seed_everything",
            return_value=MagicMock(
                get_reproducibility_report=MagicMock(
                    return_value={}
                )
            ),
        ),
        patch.object(
            script.AutoTokenizer,
            "from_pretrained",
            return_value=mock_tokenizer,
        ),
        patch.object(
            script,
            "RewardModel",
            return_value=mock_reward_model,
        ),
        patch.object(
            script,
            "RewardModelTrainer",
            return_value=mock_trainer,
        ),
    ):

        with pytest.raises(
            RuntimeError,
            match="Training failed",
        ):
            script.train_reward_model(
                train_file=train_file,
                validation_file=validation_file,
                checkpoint_dir=tmp_path / "checkpoints",
                log_dir=tmp_path / "logs",
                epochs=1,
                device="cpu",
            )

    mock_logger.close.assert_called_once()


# ---------------------------------------------------------
# 10. CLI Arguments
# ---------------------------------------------------------

def test_parse_arguments_defaults():
    with patch(
        "sys.argv",
        ["train_reward_model.py"],
    ):
        args = script.parse_arguments()

    assert args.model_name == script.DEFAULT_MODEL_NAME
    assert args.epochs == 3
    assert args.learning_rate == 1e-5
    assert args.seed == 42
    assert args.device == "auto"
    assert args.freeze_backbone is False


def test_parse_arguments_custom_values():
    arguments = [
        "train_reward_model.py",
        "--model-name",
        "test/model",
        "--epochs",
        "5",
        "--learning-rate",
        "0.0001",
        "--seed",
        "123",
        "--device",
        "cpu",
        "--freeze-backbone",
    ]

    with patch("sys.argv", arguments):
        args = script.parse_arguments()

    assert args.model_name == "test/model"
    assert args.epochs == 5
    assert args.learning_rate == 0.0001
    assert args.seed == 123
    assert args.device == "cpu"
    assert args.freeze_backbone is True


# ---------------------------------------------------------
# 11. Main Function
# ---------------------------------------------------------

def test_main_success(
    tmp_path,
):
    expected_report = {
        "model_name": "test/model",
        "epochs_completed": 2,
    }

    args = MagicMock(
        config=None,
        model_name="test/model",
        train_file=str(tmp_path / "train.jsonl"),
        validation_file=str(tmp_path / "validation.jsonl"),
        checkpoint_dir=str(tmp_path / "checkpoints"),
        log_dir=str(tmp_path / "logs"),
        epochs=2,
        learning_rate=1e-5,
        seed=42,
        device="cpu",
        freeze_backbone=False,
    )

    with (
        patch.object(
            script,
            "parse_arguments",
            return_value=args,
        ),
        patch.object(
            script,
            "train_reward_model",
            return_value=expected_report,
        ) as train,
    ):

        result = script.main()

    assert result == 0

    train.assert_called_once_with(
        model_name="test/model",
        train_file=Path(args.train_file),
        validation_file=Path(args.validation_file),
        checkpoint_dir=Path(args.checkpoint_dir),
        log_dir=Path(args.log_dir),
        epochs=2,
        learning_rate=1e-5,
        seed=42,
        device="cpu",
        freeze_backbone=False,
    )


def test_main_failure():
    args = MagicMock(
        config=None,
        model_name="test/model",
        train_file="train.jsonl",
        validation_file="validation.jsonl",
        checkpoint_dir="checkpoints",
        log_dir="logs",
        epochs=2,
        learning_rate=1e-5,
        seed=42,
        device="cpu",
        freeze_backbone=False,
    )

    with (
        patch.object(
            script,
            "parse_arguments",
            return_value=args,
        ),
        patch.object(
            script,
            "train_reward_model",
            side_effect=RuntimeError("Training failed"),
        ),
    ):

        result = script.main()

    assert result == 1
