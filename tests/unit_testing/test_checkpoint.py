
import math
import pytest
import torch
import torch.nn as nn

from pathlib import Path
from unittest.mock import patch

from src.utils.checkpoint import CheckpointManager


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def manager(tmp_path):
    return CheckpointManager(
        checkpoint_dir=str(tmp_path / "checkpoints")
    )


@pytest.fixture
def model():
    return nn.Linear(4, 2)


@pytest.fixture
def optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=0.001)


@pytest.fixture
def scheduler(optimizer):
    return torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=2,
        gamma=0.5,
    )


# --------------------------------------------------
# 1. Initialization
# --------------------------------------------------

def test_checkpoint_manager_initialization(tmp_path):
    directory = tmp_path / "checkpoints"

    manager = CheckpointManager(str(directory))

    assert manager.checkpoint_dir == directory
    assert directory.exists()
    assert manager.best_metric is None


def test_checkpoint_manager_creates_nested_directory(tmp_path):
    directory = tmp_path / "nested" / "checkpoints"

    manager = CheckpointManager(str(directory))

    assert manager.checkpoint_dir.exists()


@pytest.mark.parametrize(
    "invalid_directory",
    ["", "   ", None, 123],
)
def test_invalid_checkpoint_directory(invalid_directory):
    with pytest.raises(ValueError):
        CheckpointManager(invalid_directory)


# --------------------------------------------------
# 2. Model validation
# --------------------------------------------------

def test_save_rejects_invalid_model(manager):
    with pytest.raises(TypeError):
        manager.save_checkpoint(model="invalid")


def test_load_rejects_invalid_model(manager):
    with pytest.raises(TypeError):
        manager.load_checkpoint(model="invalid")


def test_save_rejects_invalid_optimizer(manager, model):
    with pytest.raises(TypeError):
        manager.save_checkpoint(
            model=model,
            optimizer="invalid",
        )


def test_load_rejects_invalid_optimizer(manager, model):
    with pytest.raises(TypeError):
        manager.load_checkpoint(
            model=model,
            optimizer="invalid",
        )


# --------------------------------------------------
# 3. Epoch and global step validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "invalid_epoch",
    [-1, 1.5, "1", True],
)
def test_invalid_epoch_during_save(manager, model, invalid_epoch):
    with pytest.raises((TypeError, ValueError)):
        manager.save_checkpoint(
            model=model,
            epoch=invalid_epoch,
        )


@pytest.mark.parametrize(
    "invalid_step",
    [-1, 1.5, "10", True],
)
def test_invalid_global_step_during_save(manager, model, invalid_step):
    with pytest.raises((TypeError, ValueError)):
        manager.save_checkpoint(
            model=model,
            global_step=invalid_step,
        )


# --------------------------------------------------
# 4. Filename validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "invalid_filename",
    [
        "",
        "   ",
        "../checkpoint.pt",
        "folder/checkpoint.pt",
        "folder\\checkpoint.pt",
        "/absolute/checkpoint.pt",
        "checkpoint.pth",
        "checkpoint",
    ],
)
def test_invalid_checkpoint_filename(
    manager,
    model,
    invalid_filename,
):
    with pytest.raises(ValueError):
        manager.save_checkpoint(
            model=model,
            filename=invalid_filename,
        )


def test_absolute_filename_rejected(manager, model, tmp_path):
    filename = str(tmp_path / "outside.pt")

    with pytest.raises(ValueError):
        manager.save_checkpoint(
            model=model,
            filename=filename,
        )


# --------------------------------------------------
# 5. Basic checkpoint saving
# --------------------------------------------------

def test_save_checkpoint_creates_file(manager, model):
    path = manager.save_checkpoint(model)

    assert path.exists()
    assert path.name == "latest.pt"


def test_save_checkpoint_returns_path(manager, model):
    path = manager.save_checkpoint(
        model=model,
        filename="custom.pt",
    )

    assert isinstance(path, Path)
    assert path == manager.checkpoint_dir / "custom.pt"


def test_saved_checkpoint_contains_required_keys(manager, model):
    path = manager.save_checkpoint(model)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    expected_keys = {
        "checkpoint_version",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "epoch",
        "global_step",
        "metrics",
        "extra_state",
    }

    assert expected_keys.issubset(checkpoint.keys())


def test_saved_checkpoint_contains_metadata(manager, model):
    manager.save_checkpoint(
        model=model,
        epoch=5,
        global_step=500,
        metrics={"loss": 0.25},
        extra_state={"experiment": "test"},
    )

    checkpoint = torch.load(
        manager.checkpoint_dir / "latest.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["epoch"] == 5
    assert checkpoint["global_step"] == 500
    assert checkpoint["metrics"]["loss"] == 0.25
    assert checkpoint["extra_state"]["experiment"] == "test"


def test_default_metadata_is_empty(manager, model):
    manager.save_checkpoint(model)

    checkpoint = torch.load(
        manager.checkpoint_dir / "latest.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["metrics"] == {}
    assert checkpoint["extra_state"] == {}


# --------------------------------------------------
# 6. Optimizer and scheduler saving
# --------------------------------------------------

def test_save_checkpoint_with_optimizer(
    manager,
    model,
    optimizer,
):
    manager.save_checkpoint(
        model=model,
        optimizer=optimizer,
    )

    checkpoint = torch.load(
        manager.checkpoint_dir / "latest.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["optimizer_state_dict"] is not None


def test_save_checkpoint_with_scheduler(
    manager,
    model,
    optimizer,
    scheduler,
):
    manager.save_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    checkpoint = torch.load(
        manager.checkpoint_dir / "latest.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["scheduler_state_dict"] is not None


def test_invalid_scheduler_rejected(manager, model):
    with pytest.raises(TypeError):
        manager.save_checkpoint(
            model=model,
            scheduler="invalid",
        )


def test_invalid_metrics_rejected(manager, model):
    with pytest.raises(TypeError):
        manager.save_checkpoint(
            model=model,
            metrics=["invalid"],
        )


def test_invalid_extra_state_rejected(manager, model):
    with pytest.raises(TypeError):
        manager.save_checkpoint(
            model=model,
            extra_state="invalid",
        )


# --------------------------------------------------
# 7. Model checkpoint loading
# --------------------------------------------------

def test_load_checkpoint_restores_model_weights(manager, model):
    original_weights = {
        key: value.clone()
        for key, value in model.state_dict().items()
    }

    manager.save_checkpoint(model)

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10)

    manager.load_checkpoint(model)

    for key, value in model.state_dict().items():
        assert torch.equal(value, original_weights[key])


def test_load_checkpoint_returns_metadata(manager, model):
    manager.save_checkpoint(
        model=model,
        epoch=10,
        global_step=1000,
        metrics={"loss": 0.15},
        extra_state={"run": 1},
    )

    result = manager.load_checkpoint(model)

    assert result["epoch"] == 10
    assert result["global_step"] == 1000
    assert result["metrics"]["loss"] == 0.15
    assert result["extra_state"]["run"] == 1


def test_load_checkpoint_restores_optimizer_state(
    manager,
    model,
    optimizer,
):
    loss = model(torch.randn(4, 4)).sum()
    loss.backward()
    optimizer.step()

    manager.save_checkpoint(
        model=model,
        optimizer=optimizer,
    )

    new_model = nn.Linear(4, 2)
    new_optimizer = torch.optim.Adam(
        new_model.parameters(),
        lr=0.001,
    )

    manager.load_checkpoint(
        model=new_model,
        optimizer=new_optimizer,
    )

    assert len(new_optimizer.state) > 0


def test_load_checkpoint_restores_scheduler_state(
    manager,
    model,
    optimizer,
    scheduler,
):
    scheduler.step()

    manager.save_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    new_model = nn.Linear(4, 2)
    new_optimizer = torch.optim.Adam(
        new_model.parameters(),
        lr=0.001,
    )
    new_scheduler = torch.optim.lr_scheduler.StepLR(
        new_optimizer,
        step_size=2,
        gamma=0.5,
    )

    manager.load_checkpoint(
        model=new_model,
        optimizer=new_optimizer,
        scheduler=new_scheduler,
    )

    assert new_scheduler.last_epoch == scheduler.last_epoch


def test_loading_optimizer_when_state_missing(
    manager,
    model,
    optimizer,
):
    manager.save_checkpoint(model)

    with pytest.raises(ValueError, match="optimizer state"):
        manager.load_checkpoint(
            model=model,
            optimizer=optimizer,
        )


def test_loading_scheduler_when_state_missing(
    manager,
    model,
    optimizer,
    scheduler,
):
    manager.save_checkpoint(
        model=model,
        optimizer=optimizer,
    )

    with pytest.raises(ValueError, match="scheduler state"):
        manager.load_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )


# --------------------------------------------------
# 8. Missing and corrupted checkpoints
# --------------------------------------------------

def test_missing_checkpoint_raises_error(manager, model):
    with pytest.raises(FileNotFoundError):
        manager.load_checkpoint(
            model=model,
            filename="missing.pt",
        )


def test_corrupted_checkpoint_raises_error(manager, model):
    path = manager.checkpoint_dir / "corrupted.pt"
    path.write_bytes(b"invalid checkpoint data")

    with pytest.raises(RuntimeError, match="Failed to load"):
        manager.load_checkpoint(
            model=model,
            filename="corrupted.pt",
        )


def test_invalid_checkpoint_format(manager, model):
    path = manager.checkpoint_dir / "invalid.pt"

    torch.save(
        ["invalid", "checkpoint"],
        path,
    )

    with pytest.raises(ValueError, match="Invalid checkpoint format"):
        manager.load_checkpoint(
            model=model,
            filename="invalid.pt",
        )


def test_checkpoint_missing_required_key(manager, model):
    path = manager.checkpoint_dir / "missing_key.pt"

    torch.save(
        {"checkpoint_version": 1},
        path,
    )

    with pytest.raises(ValueError, match="missing keys"):
        manager.load_checkpoint(
            model=model,
            filename="missing_key.pt",
        )


def test_unsupported_checkpoint_version(manager, model):
    path = manager.checkpoint_dir / "version.pt"

    torch.save(
        {
            "checkpoint_version": 999,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": None,
            "scheduler_state_dict": None,
            "epoch": 1,
            "global_step": 1,
            "metrics": {},
            "extra_state": {},
        },
        path,
    )

    with pytest.raises(ValueError, match="Unsupported checkpoint version"):
        manager.load_checkpoint(
            model=model,
            filename="version.pt",
        )


def test_invalid_model_state_dictionary(manager, model):
    path = manager.checkpoint_dir / "invalid_model.pt"

    torch.save(
        {
            "checkpoint_version": 1,
            "model_state_dict": [],
            "optimizer_state_dict": None,
            "scheduler_state_dict": None,
            "epoch": 1,
            "global_step": 1,
            "metrics": {},
            "extra_state": {},
        },
        path,
    )

    with pytest.raises(ValueError, match="Invalid model state"):
        manager.load_checkpoint(
            model=model,
            filename="invalid_model.pt",
        )


# --------------------------------------------------
# 9. Strict model loading
# --------------------------------------------------

def test_strict_loading_rejects_incompatible_model(manager, model):
    manager.save_checkpoint(model)

    incompatible_model = nn.Linear(4, 3)

    with pytest.raises(RuntimeError):
        manager.load_checkpoint(
            model=incompatible_model,
            strict=True,
        )


def test_non_strict_loading_accepts_missing_keys(manager):
    original_model = nn.Linear(4, 2)
    manager.save_checkpoint(original_model)

    expanded_model = nn.Sequential(
        nn.Linear(4, 2),
        nn.Linear(2, 1),
    )

    result = manager.load_checkpoint(
        model=expanded_model,
        strict=False,
    )

    assert result["epoch"] == 0


# --------------------------------------------------
# 10. Best checkpoint management
# --------------------------------------------------

def test_first_best_checkpoint_is_saved(manager, model):
    result = manager.save_best_checkpoint(
        model=model,
        metric_value=0.8,
    )

    assert result is True
    assert (manager.checkpoint_dir / "best.pt").exists()
    assert manager.best_metric == 0.8


def test_higher_metric_replaces_best_in_max_mode(manager, model):
    manager.save_best_checkpoint(
        model=model,
        metric_value=0.8,
        mode="max",
    )

    result = manager.save_best_checkpoint(
        model=model,
        metric_value=0.9,
        mode="max",
    )

    assert result is True
    assert manager.best_metric == 0.9


def test_lower_metric_does_not_replace_best_in_max_mode(
    manager,
    model,
):
    manager.save_best_checkpoint(
        model=model,
        metric_value=0.9,
        mode="max",
    )

    result = manager.save_best_checkpoint(
        model=model,
        metric_value=0.8,
        mode="max",
    )

    assert result is False
    assert manager.best_metric == 0.9


def test_lower_metric_replaces_best_in_min_mode(manager, model):
    manager.save_best_checkpoint(
        model=model,
        metric_value=0.9,
        mode="min",
    )

    result = manager.save_best_checkpoint(
        model=model,
        metric_value=0.5,
        mode="min",
    )

    assert result is True
    assert manager.best_metric == 0.5


def test_higher_metric_does_not_replace_best_in_min_mode(
    manager,
    model,
):
    manager.save_best_checkpoint(
        model=model,
        metric_value=0.5,
        mode="min",
    )

    result = manager.save_best_checkpoint(
        model=model,
        metric_value=0.8,
        mode="min",
    )

    assert result is False
    assert manager.best_metric == 0.5


@pytest.mark.parametrize(
    "invalid_metric",
    ["0.5", None, True],
)
def test_invalid_best_metric_type(manager, model, invalid_metric):
    with pytest.raises(TypeError):
        manager.save_best_checkpoint(
            model=model,
            metric_value=invalid_metric,
        )


@pytest.mark.parametrize(
    "invalid_metric",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_best_metric(manager, model, invalid_metric):
    with pytest.raises(ValueError):
        manager.save_best_checkpoint(
            model=model,
            metric_value=invalid_metric,
        )


def test_invalid_best_checkpoint_mode(manager, model):
    with pytest.raises(ValueError):
        manager.save_best_checkpoint(
            model=model,
            metric_value=0.8,
            mode="invalid",
        )


# --------------------------------------------------
# 11. Atomic checkpoint saving
# --------------------------------------------------

def test_temporary_file_removed_after_successful_save(
    manager,
    model,
):
    manager.save_checkpoint(model)

    temporary_files = list(
        manager.checkpoint_dir.glob("*.tmp")
    )

    assert temporary_files == []


def test_temporary_file_removed_after_save_failure(
    manager,
    model,
):
    with patch(
        "src.utils.checkpoint.torch.save",
        side_effect=RuntimeError("Simulated save failure"),
    ):
        with pytest.raises(RuntimeError):
            manager.save_checkpoint(model)

    temporary_files = list(
        manager.checkpoint_dir.glob("*.tmp")
    )

    assert temporary_files == []


def test_existing_checkpoint_preserved_when_save_fails(
    manager,
    model,
):
    path = manager.save_checkpoint(model)

    original_content = path.read_bytes()

    with patch(
        "src.utils.checkpoint.torch.save",
        side_effect=RuntimeError("Simulated failure"),
    ):
        with pytest.raises(RuntimeError):
            manager.save_checkpoint(model)

    assert path.read_bytes() == original_content


def test_checkpoint_overwrite(manager, model):
    manager.save_checkpoint(
        model=model,
        epoch=1,
    )

    manager.save_checkpoint(
        model=model,
        epoch=2,
    )

    result = manager.load_checkpoint(model)

    assert result["epoch"] == 2


# --------------------------------------------------
# 12. Device-aware loading
# --------------------------------------------------

def test_checkpoint_loads_on_cpu(manager, model):
    manager.save_checkpoint(model)

    result = manager.load_checkpoint(
        model=model,
        map_location="cpu",
    )

    assert isinstance(result, dict)

    for parameter in model.parameters():
        assert parameter.device.type == "cpu"


# --------------------------------------------------
# 13. Checkpoint version
# --------------------------------------------------

def test_checkpoint_version_matches_manager(manager, model):
    manager.save_checkpoint(model)

    checkpoint = torch.load(
        manager.checkpoint_dir / "latest.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert (
        checkpoint["checkpoint_version"]
        == manager.CHECKPOINT_VERSION
    )
