
import random

import numpy as np
import pytest
import torch

from src.utils.reproducibility import (
    ReproducibilityManager,
    seed_everything,
)


# --------------------------------------------------
# 1. Basic seed reproducibility
# --------------------------------------------------

def test_python_random_reproducibility():
    seed_everything(42)
    first = random.random()

    seed_everything(42)
    second = random.random()

    assert first == second


def test_numpy_random_reproducibility():
    seed_everything(42)
    first = np.random.rand(5)

    seed_everything(42)
    second = np.random.rand(5)

    np.testing.assert_array_equal(first, second)


def test_torch_cpu_reproducibility():
    seed_everything(42)
    first = torch.rand(5)

    seed_everything(42)
    second = torch.rand(5)

    assert torch.equal(first, second)


def test_different_python_seeds_produce_different_results():
    seed_everything(42)
    first = random.random()

    seed_everything(100)
    second = random.random()

    assert first != second


def test_different_numpy_seeds_produce_different_results():
    seed_everything(42)
    first = np.random.rand(5)

    seed_everything(100)
    second = np.random.rand(5)

    assert not np.array_equal(first, second)


def test_different_torch_seeds_produce_different_results():
    seed_everything(42)
    first = torch.rand(5)

    seed_everything(100)
    second = torch.rand(5)

    assert not torch.equal(first, second)


def test_torch_random_tensor_shape():
    seed_everything(42)

    result = torch.rand(3, 4)

    assert result.shape == (3, 4)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_cuda_reproducibility():
    seed_everything(42)
    first = torch.rand(5, device="cuda")

    seed_everything(42)
    second = torch.rand(5, device="cuda")

    assert torch.equal(first, second)


# --------------------------------------------------
# 2. Manager initialization and validation
# --------------------------------------------------

def test_manager_default_initialization():
    manager = ReproducibilityManager()

    assert manager.seed == 42
    assert manager.deterministic is True
    assert manager.warn_only is False


def test_manager_custom_initialization():
    manager = ReproducibilityManager(
        seed=123,
        deterministic=False,
        warn_only=True,
    )

    assert manager.seed == 123
    assert manager.deterministic is False
    assert manager.warn_only is True


@pytest.mark.parametrize(
    "invalid_seed",
    [-1, 1.5, "42", None, True],
)
def test_invalid_seed_raises_error(invalid_seed):
    with pytest.raises((TypeError, ValueError)):
        ReproducibilityManager(seed=invalid_seed)


def test_invalid_deterministic_type():
    with pytest.raises(TypeError):
        ReproducibilityManager(deterministic=1)


def test_invalid_warn_only_type():
    with pytest.raises(TypeError):
        ReproducibilityManager(warn_only="false")


def test_seed_everything_returns_manager():
    manager = seed_everything(42)

    assert isinstance(manager, ReproducibilityManager)


# --------------------------------------------------
# 3. Deterministic configuration
# --------------------------------------------------

def test_deterministic_algorithms_enabled():
    manager = ReproducibilityManager(deterministic=True)

    assert torch.are_deterministic_algorithms_enabled() is True


def test_deterministic_algorithms_disabled():
    manager = ReproducibilityManager(deterministic=False)

    assert torch.are_deterministic_algorithms_enabled() is False


def test_cudnn_deterministic_configuration():
    manager = ReproducibilityManager(deterministic=True)

    if hasattr(torch.backends, "cudnn"):
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False


def test_cudnn_benchmark_configuration():
    manager = ReproducibilityManager(deterministic=False)

    if hasattr(torch.backends, "cudnn"):
        assert torch.backends.cudnn.deterministic is False
        assert torch.backends.cudnn.benchmark is True


# --------------------------------------------------
# 4. DataLoader worker initialization
# --------------------------------------------------

def test_worker_init_fn_reproducibility():
    manager = ReproducibilityManager(seed=42)

    torch.manual_seed(123)
    manager.worker_init_fn(0)
    first = random.random()

    torch.manual_seed(123)
    manager.worker_init_fn(0)
    second = random.random()

    assert first == second


@pytest.mark.parametrize(
    "invalid_worker_id",
    [-1, 1.5, "0", True],
)
def test_invalid_worker_id_raises_error(invalid_worker_id):
    manager = ReproducibilityManager()

    with pytest.raises((TypeError, ValueError)):
        manager.worker_init_fn(invalid_worker_id)


# --------------------------------------------------
# 5. Independent PyTorch generators
# --------------------------------------------------

def test_generator_reproducibility():
    manager = ReproducibilityManager(seed=42)

    generator_one = manager.create_generator()
    generator_two = manager.create_generator()

    first = torch.rand(5, generator=generator_one)
    second = torch.rand(5, generator=generator_two)

    assert torch.equal(first, second)


def test_generator_different_offsets():
    manager = ReproducibilityManager(seed=42)

    generator_one = manager.create_generator(offset=0)
    generator_two = manager.create_generator(offset=10)

    first = torch.rand(5, generator=generator_one)
    second = torch.rand(5, generator=generator_two)

    assert not torch.equal(first, second)


@pytest.mark.parametrize(
    "invalid_offset",
    [-1, 1.5, "5", True],
)
def test_invalid_generator_offset(invalid_offset):
    manager = ReproducibilityManager()

    with pytest.raises((TypeError, ValueError)):
        manager.create_generator(offset=invalid_offset)


# --------------------------------------------------
# 6. RNG state saving and restoration
# --------------------------------------------------

def test_get_rng_state_returns_required_keys():
    manager = ReproducibilityManager(seed=42)

    state = manager.get_rng_state()

    required_keys = {
        "python_rng_state",
        "numpy_rng_state",
        "torch_rng_state",
        "cuda_rng_state_all",
    }

    assert isinstance(state, dict)
    assert required_keys.issubset(state.keys())


def test_restore_rng_state_reproduces_random_values():
    manager = ReproducibilityManager(seed=42)

    saved_state = manager.get_rng_state()

    first_python = random.random()
    first_numpy = np.random.rand(5)
    first_torch = torch.rand(5)

    manager.restore_rng_state(saved_state)

    second_python = random.random()
    second_numpy = np.random.rand(5)
    second_torch = torch.rand(5)

    assert first_python == second_python
    np.testing.assert_array_equal(first_numpy, second_numpy)
    assert torch.equal(first_torch, second_torch)


def test_restore_rng_state_rejects_non_dictionary():
    manager = ReproducibilityManager()

    with pytest.raises(TypeError):
        manager.restore_rng_state([])


def test_restore_rng_state_rejects_missing_keys():
    manager = ReproducibilityManager()

    with pytest.raises(ValueError):
        manager.restore_rng_state({})


def test_restore_rng_state_rejects_cuda_state_without_cuda(
    monkeypatch,
):
    if torch.cuda.is_available():
        pytest.skip("CUDA is available")

    manager = ReproducibilityManager()

    state = manager.get_rng_state()
    state["cuda_rng_state_all"] = [torch.tensor([1, 2, 3])]

    with pytest.raises(RuntimeError, match="Failed to restore"):
        manager.restore_rng_state(state)


# --------------------------------------------------
# 7. Reproducibility report
# --------------------------------------------------

def test_reproducibility_report_contains_required_fields():
    manager = ReproducibilityManager(seed=42)

    report = manager.get_reproducibility_report()

    required_fields = {
        "seed",
        "deterministic",
        "warn_only",
        "python_seed_set",
        "numpy_seed_set",
        "torch_seed_set",
        "cuda_available",
        "cuda_seed_set",
        "cudnn_deterministic",
        "cudnn_benchmark",
        "deterministic_algorithms_enabled",
        "pytorch_version",
        "numpy_version",
    }

    assert required_fields.issubset(report.keys())


def test_reproducibility_report_contains_correct_configuration():
    manager = ReproducibilityManager(
        seed=123,
        deterministic=True,
        warn_only=False,
    )

    report = manager.get_reproducibility_report()

    assert report["seed"] == 123
    assert report["deterministic"] is True
    assert report["warn_only"] is False
    assert report["python_seed_set"] is True
    assert report["numpy_seed_set"] is True
    assert report["torch_seed_set"] is True
    assert report["cuda_available"] == torch.cuda.is_available()


# --------------------------------------------------
# 8. Manual seed reset
# --------------------------------------------------

def test_set_seed_resets_random_sequences():
    manager = ReproducibilityManager(seed=42)

    first = torch.rand(5)

    manager.set_seed()

    second = torch.rand(5)

    assert torch.equal(first, second)
