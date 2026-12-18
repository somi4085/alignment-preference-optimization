
import logging
import random

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

from src.utils.logging import ProjectLogger
from src.utils.checkpoint import CheckpointManager
from src.utils.reproducibility import ReproducibilityManager
from src.utils.config_loader import ConfigLoader


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture
def model():
    torch.manual_seed(10)
    return nn.Linear(4, 2)


@pytest.fixture
def optimizer(model):
    return Adam(model.parameters(), lr=0.001)


@pytest.fixture
def scheduler(optimizer):
    return StepLR(optimizer, step_size=1, gamma=0.5)


@pytest.fixture
def checkpoint_manager(tmp_path):
    return CheckpointManager(str(tmp_path / "checkpoints"))


@pytest.fixture
def config_loader():
    return ConfigLoader()


@pytest.fixture
def reproducibility_manager():
    return ReproducibilityManager(seed=42, deterministic=True)


# ---------------------------------------------------------
# ConfigLoader Integration Tests
# ---------------------------------------------------------

def test_config_loader_loads_yaml(config_loader, tmp_path):
    config_path = tmp_path / "config.yaml"

    config_data = {
        "seed": 42,
        "training": {
            "epochs": 3,
            "optimizer": {
                "learning_rate": 0.001
            }
        }
    }

    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config_data, file)

    result = config_loader.load(config_path)

    assert result == config_data
    assert config_loader.config_path == config_path


def test_config_loader_nested_access(config_loader, tmp_path):
    config_path = tmp_path / "config.yaml"

    config_path.write_text(
        "training:\n"
        "  optimizer:\n"
        "    learning_rate: 0.001\n",
        encoding="utf-8",
    )

    config_loader.load(config_path)

    assert (
        config_loader.get_nested(
            "training.optimizer.learning_rate"
        )
        == pytest.approx(0.001)
    )


def test_config_loader_validates_required_keys(
    config_loader,
    tmp_path,
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("seed: 42\n", encoding="utf-8")

    config_loader.load(config_path)

    config_loader.validate_required_keys(["seed"])

    with pytest.raises(Exception):
        config_loader.validate_required_keys(
            ["seed", "training"]
        )


def test_config_loader_validates_nested_keys(
    config_loader,
    tmp_path,
):
    config_path = tmp_path / "config.yaml"

    config_path.write_text(
        "training:\n"
        "  epochs: 3\n",
        encoding="utf-8",
    )

    config_loader.load(config_path)

    config_loader.validate_nested_keys(
        ["training.epochs"]
    )

    with pytest.raises(Exception):
        config_loader.validate_nested_keys(
            ["training.optimizer.learning_rate"]
        )


def test_config_loader_returns_default_for_missing_key(
    config_loader,
    tmp_path,
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("seed: 42\n", encoding="utf-8")

    config_loader.load(config_path)

    assert config_loader.get("missing", 100) == 100
    assert config_loader.get_nested("missing.value", 50) == 50


def test_config_loader_rejects_invalid_root(
    config_loader,
    tmp_path,
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("- item1\n- item2\n", encoding="utf-8")

    with pytest.raises(Exception):
        config_loader.load(config_path)


# ---------------------------------------------------------
# ReproducibilityManager Integration Tests
# ---------------------------------------------------------

def test_reproducibility_manager_sets_same_random_sequences():
    manager = ReproducibilityManager(seed=123)

    python_first = random.random()
    numpy_first = np.random.random()
    torch_first = torch.rand(1)

    manager.set_seed()

    python_second = random.random()
    numpy_second = np.random.random()
    torch_second = torch.rand(1)

    assert python_first == python_second
    assert numpy_first == numpy_second
    assert torch.equal(torch_first, torch_second)


def test_reproducibility_manager_rng_state_restore(
    reproducibility_manager,
):
    state = reproducibility_manager.get_rng_state()

    expected_python = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(3)

    reproducibility_manager.restore_rng_state(state)

    actual_python = random.random()
    actual_numpy = np.random.random()
    actual_torch = torch.rand(3)

    assert expected_python == actual_python
    assert expected_numpy == actual_numpy
    assert torch.equal(expected_torch, actual_torch)


def test_reproducibility_manager_create_generator():
    manager = ReproducibilityManager(seed=42)

    generator_one = manager.create_generator(offset=5)
    generator_two = manager.create_generator(offset=5)

    values_one = torch.rand(5, generator=generator_one)
    values_two = torch.rand(5, generator=generator_two)

    assert torch.equal(values_one, values_two)


def test_reproducibility_manager_report(
    reproducibility_manager,
):
    report = (
        reproducibility_manager.get_reproducibility_report()
    )

    assert report["seed"] == 42
    assert report["deterministic"] is True
    assert report["python_seed_set"] is True
    assert report["numpy_seed_set"] is True
    assert report["torch_seed_set"] is True
    assert "pytorch_version" in report
    assert "numpy_version" in report


def test_reproducibility_manager_rejects_invalid_seed():
    with pytest.raises(ValueError):
        ReproducibilityManager(seed=-1)

    with pytest.raises(TypeError):
        ReproducibilityManager(seed=1.5)


# ---------------------------------------------------------
# ProjectLogger Integration Tests
# ---------------------------------------------------------

def test_project_logger_writes_to_file(tmp_path):
    logger = ProjectLogger(
        name="integration_file_logger",
        log_dir=str(tmp_path),
        log_file="test.log",
        console=False,
        file_logging=True,
    )

    try:
        logger.info("Integration test message")
    finally:
        logger.close()

    log_path = tmp_path / "test.log"

    assert log_path.exists()
    assert "Integration test message" in log_path.read_text(
        encoding="utf-8"
    )


def test_project_logger_respects_log_level(tmp_path):
    logger = ProjectLogger(
        name="integration_level_logger",
        log_dir=str(tmp_path),
        log_file="level.log",
        level="WARNING",
        console=False,
        file_logging=True,
    )

    try:
        logger.info("This should not appear")
        logger.warning("This warning should appear")
    finally:
        logger.close()

    content = (tmp_path / "level.log").read_text(
        encoding="utf-8"
    )

    assert "This should not appear" not in content
    assert "This warning should appear" in content


def test_project_logger_dynamic_level_change(tmp_path):
    logger = ProjectLogger(
        name="integration_dynamic_logger",
        log_dir=str(tmp_path),
        log_file="dynamic.log",
        level="ERROR",
        console=False,
        file_logging=True,
    )

    try:
        logger.set_level("DEBUG")
        logger.debug("Debug after level change")
    finally:
        logger.close()

    content = (tmp_path / "dynamic.log").read_text(
        encoding="utf-8"
    )

    assert "Debug after level change" in content


def test_project_logger_rejects_both_outputs_disabled():
    with pytest.raises(ValueError):
        ProjectLogger(
            name="disabled_logger",
            console=False,
            file_logging=False,
        )


# ---------------------------------------------------------
# CheckpointManager Integration Tests
# ---------------------------------------------------------

def test_checkpoint_save_and_load(
    checkpoint_manager,
    model,
    optimizer,
    scheduler,
):
    checkpoint_manager.save_checkpoint(
        model=model,
        filename="integration.pt",
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=5,
        global_step=100,
        metrics={"loss": 0.25},
        extra_state={"seed": 42},
    )

    expected_parameters = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10)

    result = checkpoint_manager.load_checkpoint(
        model=model,
        filename="integration.pt",
        optimizer=optimizer,
        scheduler=scheduler,
    )

    assert result["epoch"] == 5
    assert result["global_step"] == 100
    assert result["metrics"]["loss"] == pytest.approx(0.25)
    assert result["extra_state"]["seed"] == 42

    for actual, expected in zip(
        model.parameters(),
        expected_parameters,
    ):
        assert torch.equal(actual, expected)


def test_checkpoint_load_restores_optimizer_state(
    checkpoint_manager,
    model,
    optimizer,
):
    inputs = torch.randn(4, 4)
    loss = model(inputs).sum()

    loss.backward()
    optimizer.step()

    checkpoint_manager.save_checkpoint(
        model=model,
        optimizer=optimizer,
        filename="optimizer.pt",
    )

    expected_state = optimizer.state_dict()

    new_optimizer = Adam(model.parameters(), lr=0.01)

    checkpoint_manager.load_checkpoint(
        model=model,
        optimizer=new_optimizer,
        filename="optimizer.pt",
    )

    assert (
        new_optimizer.state_dict()["state"].keys()
        == expected_state["state"].keys()
    )


def test_checkpoint_load_restores_scheduler_state(
    checkpoint_manager,
    model,
    optimizer,
    scheduler,
):
    scheduler.step()

    expected_last_epoch = scheduler.last_epoch

    checkpoint_manager.save_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        filename="scheduler.pt",
    )

    new_scheduler = StepLR(
        optimizer,
        step_size=1,
        gamma=0.5,
    )

    checkpoint_manager.load_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=new_scheduler,
        filename="scheduler.pt",
    )

    assert new_scheduler.last_epoch == expected_last_epoch


def test_checkpoint_rejects_missing_file(
    checkpoint_manager,
    model,
):
    with pytest.raises(FileNotFoundError):
        checkpoint_manager.load_checkpoint(
            model=model,
            filename="missing.pt",
        )


def test_checkpoint_best_metric_management(
    checkpoint_manager,
    model,
):
    first = checkpoint_manager.save_best_checkpoint(
        model=model,
        metric_value=0.5,
        mode="max",
    )

    second = checkpoint_manager.save_best_checkpoint(
        model=model,
        metric_value=0.4,
        mode="max",
    )

    third = checkpoint_manager.save_best_checkpoint(
        model=model,
        metric_value=0.7,
        mode="max",
    )

    assert first is True
    assert second is False
    assert third is True
    assert checkpoint_manager.best_metric == pytest.approx(0.7)


# ---------------------------------------------------------
# Complete Utility Pipeline Integration
# ---------------------------------------------------------

def test_complete_utility_pipeline(tmp_path):
    # 1. Load configuration.
    config_path = tmp_path / "training_config.yaml"

    config_data = {
        "seed": 123,
        "training": {
            "epochs": 2,
            "learning_rate": 0.001,
        },
    }

    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config_data, file)

    config_loader = ConfigLoader()
    config = config_loader.load(config_path)

    # 2. Configure reproducibility.
    seed = config_loader.get("seed")
    reproducibility = ReproducibilityManager(seed=seed)

    assert reproducibility.get_reproducibility_report()["seed"] == 123

    # 3. Configure logging.
    logger = ProjectLogger(
        name="complete_utility_pipeline",
        log_dir=str(tmp_path / "logs"),
        log_file="pipeline.log",
        console=False,
        file_logging=True,
    )

    # 4. Initialize model and optimizer.
    model = nn.Linear(4, 2)

    optimizer = Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
    )

    scheduler = StepLR(
        optimizer,
        step_size=1,
        gamma=0.5,
    )

    try:
        logger.info("Training pipeline started")

        # Simulate one training update.
        inputs = torch.randn(4, 4)
        loss = model(inputs).sum()

        loss.backward()
        optimizer.step()
        scheduler.step()

        # 5. Save checkpoint.
        checkpoint_manager = CheckpointManager(
            str(tmp_path / "checkpoints")
        )

        checkpoint_manager.save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            filename="pipeline.pt",
            epoch=1,
            global_step=10,
            metrics={"loss": loss.item()},
            extra_state={
                "seed": seed,
                "config": config,
            },
        )

        logger.info("Checkpoint saved")

        # 6. Verify checkpoint restoration.
        expected_parameters = [
            parameter.detach().clone()
            for parameter in model.parameters()
        ]

        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(5)

        checkpoint_result = checkpoint_manager.load_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            filename="pipeline.pt",
        )

        for actual, expected in zip(
            model.parameters(),
            expected_parameters,
        ):
            assert torch.equal(actual, expected)

        assert checkpoint_result["epoch"] == 1
        assert checkpoint_result["global_step"] == 10
        assert checkpoint_result["extra_state"]["seed"] == 123

        logger.info("Checkpoint restored successfully")

    finally:
        logger.close()

    log_content = (
        tmp_path / "logs" / "pipeline.log"
    ).read_text(encoding="utf-8")

    assert "Training pipeline started" in log_content
    assert "Checkpoint saved" in log_content
    assert "Checkpoint restored successfully" in log_content
