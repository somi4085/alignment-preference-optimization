
import pytest

from src.rlhf.kl_controller import (
    AdaptiveKLConfig,
    FixedKLController,
    AdaptiveKLController,
)


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture
def adaptive_config():
    return AdaptiveKLConfig(
        initial_kl_coefficient=0.2,
        target_kl=6.0,
        adaptation_horizon=10000,
        min_coefficient=1e-4,
        max_coefficient=10.0,
    )


@pytest.fixture
def adaptive_controller(adaptive_config):
    return AdaptiveKLController(adaptive_config)


@pytest.fixture
def fixed_controller():
    return FixedKLController(coefficient=0.2)


# ==================================================
# AdaptiveKLConfig Tests
# ==================================================

def test_default_config_values():
    config = AdaptiveKLConfig()

    assert config.initial_kl_coefficient == 0.2
    assert config.target_kl == 6.0
    assert config.adaptation_horizon == 10000
    assert config.min_coefficient == 1e-4
    assert config.max_coefficient == 10.0


def test_custom_config_values():
    config = AdaptiveKLConfig(
        initial_kl_coefficient=0.5,
        target_kl=4.0,
        adaptation_horizon=5000,
        min_coefficient=0.001,
        max_coefficient=5.0,
    )

    assert config.initial_kl_coefficient == 0.5
    assert config.target_kl == 4.0
    assert config.adaptation_horizon == 5000
    assert config.min_coefficient == 0.001
    assert config.max_coefficient == 5.0


# ==================================================
# FixedKLController Initialization Tests
# ==================================================

def test_fixed_controller_default_coefficient():
    controller = FixedKLController()

    assert controller.value() == 0.2


def test_fixed_controller_custom_coefficient():
    controller = FixedKLController(coefficient=0.5)

    assert controller.value() == 0.5


@pytest.mark.parametrize(
    "coefficient",
    [-1.0, -0.1],
)
def test_fixed_controller_rejects_negative_coefficient(
    coefficient,
):
    with pytest.raises(
        ValueError,
        match="KL coefficient cannot be negative",
    ):
        FixedKLController(coefficient=coefficient)


def test_fixed_controller_accepts_zero_coefficient():
    controller = FixedKLController(coefficient=0.0)

    assert controller.value() == 0.0


# ==================================================
# FixedKLController Update Tests
# ==================================================

def test_fixed_update_keeps_coefficient_unchanged(
    fixed_controller,
):
    initial = fixed_controller.value()

    result = fixed_controller.update(
        measured_kl=8.0,
        n_steps=10,
    )

    assert result == initial
    assert fixed_controller.value() == initial


def test_fixed_update_with_low_kl(
    fixed_controller,
):
    result = fixed_controller.update(
        measured_kl=1.0,
    )

    assert result == 0.2


def test_fixed_update_with_target_kl(
    fixed_controller,
):
    result = fixed_controller.update(
        measured_kl=6.0,
    )

    assert result == 0.2


def test_fixed_update_with_high_kl(
    fixed_controller,
):
    result = fixed_controller.update(
        measured_kl=100.0,
    )

    assert result == 0.2


def test_fixed_update_with_zero_kl(
    fixed_controller,
):
    result = fixed_controller.update(
        measured_kl=0.0,
    )

    assert result == 0.2


@pytest.mark.parametrize(
    "measured_kl,n_steps",
    [
        (-1.0, 1),
        (1.0, 0),
        (1.0, -1),
        (-0.5, 0),
    ],
)
def test_fixed_update_rejects_invalid_values(
    fixed_controller,
    measured_kl,
    n_steps,
):
    with pytest.raises(ValueError):
        fixed_controller.update(
            measured_kl=measured_kl,
            n_steps=n_steps,
        )


def test_fixed_update_multiple_times(
    fixed_controller,
):
    for measured_kl in [1.0, 3.0, 6.0, 10.0]:
        fixed_controller.update(measured_kl)

    assert fixed_controller.value() == 0.2


# ==================================================
# AdaptiveKLController Initialization Tests
# ==================================================

def test_adaptive_controller_initialization(
    adaptive_controller,
):
    assert adaptive_controller.value() == 0.2


def test_adaptive_controller_stores_config(
    adaptive_controller,
    adaptive_config,
):
    assert adaptive_controller.config is adaptive_config


def test_adaptive_controller_default_config():
    controller = AdaptiveKLController()

    assert controller.value() == 0.2
    assert controller.config.target_kl == 6.0


def test_adaptive_initial_coefficient_clamped_to_minimum():
    config = AdaptiveKLConfig(
        initial_kl_coefficient=0.00001,
        min_coefficient=0.001,
        max_coefficient=10.0,
    )

    controller = AdaptiveKLController(config)

    assert controller.value() == pytest.approx(0.001)


def test_adaptive_initial_coefficient_clamped_to_maximum():
    config = AdaptiveKLConfig(
        initial_kl_coefficient=20.0,
        min_coefficient=0.001,
        max_coefficient=10.0,
    )

    controller = AdaptiveKLController(config)

    assert controller.value() == pytest.approx(10.0)


# ==================================================
# AdaptiveKLController Configuration Validation
# ==================================================

@pytest.mark.parametrize(
    "config",
    [
        AdaptiveKLConfig(initial_kl_coefficient=0.0),
        AdaptiveKLConfig(initial_kl_coefficient=-0.1),
    ],
)
def test_rejects_invalid_initial_coefficient(config):
    with pytest.raises(
        ValueError,
        match="Initial KL coefficient must be positive",
    ):
        AdaptiveKLController(config)


@pytest.mark.parametrize(
    "config",
    [
        AdaptiveKLConfig(target_kl=0.0),
        AdaptiveKLConfig(target_kl=-1.0),
    ],
)
def test_rejects_invalid_target_kl(config):
    with pytest.raises(
        ValueError,
        match="Target KL must be positive",
    ):
        AdaptiveKLController(config)


@pytest.mark.parametrize(
    "config",
    [
        AdaptiveKLConfig(adaptation_horizon=0),
        AdaptiveKLConfig(adaptation_horizon=-1),
    ],
)
def test_rejects_invalid_adaptation_horizon(config):
    with pytest.raises(
        ValueError,
        match="Adaptation horizon must be positive",
    ):
        AdaptiveKLController(config)


@pytest.mark.parametrize(
    "config",
    [
        AdaptiveKLConfig(min_coefficient=0.0),
        AdaptiveKLConfig(min_coefficient=-0.1),
    ],
)
def test_rejects_invalid_minimum_coefficient(config):
    with pytest.raises(
        ValueError,
        match="Minimum coefficient must be positive",
    ):
        AdaptiveKLController(config)


def test_rejects_maximum_less_than_minimum():
    config = AdaptiveKLConfig(
        min_coefficient=2.0,
        max_coefficient=1.0,
    )

    with pytest.raises(
        ValueError,
        match="Maximum coefficient must be >= minimum",
    ):
        AdaptiveKLController(config)


def test_accepts_equal_minimum_and_maximum():
    config = AdaptiveKLConfig(
        initial_kl_coefficient=0.5,
        min_coefficient=0.5,
        max_coefficient=0.5,
    )

    controller = AdaptiveKLController(config)

    assert controller.value() == 0.5


# ==================================================
# Adaptive Update: KL Direction Tests
# ==================================================

def test_high_kl_increases_coefficient(
    adaptive_controller,
):
    initial = adaptive_controller.value()

    updated = adaptive_controller.update(
        measured_kl=12.0,
    )

    assert updated > initial


def test_low_kl_decreases_coefficient(
    adaptive_controller,
):
    initial = adaptive_controller.value()

    updated = adaptive_controller.update(
        measured_kl=3.0,
    )

    assert updated < initial


def test_target_kl_keeps_coefficient_unchanged(
    adaptive_controller,
):
    initial = adaptive_controller.value()

    updated = adaptive_controller.update(
        measured_kl=6.0,
    )

    assert updated == pytest.approx(initial)


def test_zero_kl_decreases_coefficient(
    adaptive_controller,
):
    initial = adaptive_controller.value()

    updated = adaptive_controller.update(
        measured_kl=0.0,
    )

    assert updated < initial


def test_update_returns_float(
    adaptive_controller,
):
    result = adaptive_controller.update(
        measured_kl=8.0,
    )

    assert isinstance(result, float)


# ==================================================
# Adaptive Update: Exact Mathematical Behavior
# ==================================================

def test_high_kl_exact_multiplier(
    adaptive_controller,
):
    initial = adaptive_controller.value()

    # KL = 12, target = 6
    # Error = 12/6 - 1 = 1
    # Clipped error = 0.2
    # Multiplier = 1 + 0.2/10000

    expected = initial * (1.0 + 0.2 / 10000)

    result = adaptive_controller.update(
        measured_kl=12.0,
        n_steps=1,
    )

    assert result == pytest.approx(expected)


def test_low_kl_exact_multiplier(
    adaptive_controller,
):
    initial = adaptive_controller.value()

    # KL = 3, target = 6
    # Error = 3/6 - 1 = -0.5
    # Clipped error = -0.2

    expected = initial * (1.0 - 0.2 / 10000)

    result = adaptive_controller.update(
        measured_kl=3.0,
        n_steps=1,
    )

    assert result == pytest.approx(expected)


def test_n_steps_affects_adaptation(
    adaptive_config,
):
    controller_one = AdaptiveKLController(
        AdaptiveKLConfig(
            initial_kl_coefficient=0.2,
            target_kl=6.0,
            adaptation_horizon=10000,
            min_coefficient=1e-4,
            max_coefficient=10.0,
        )
    )

    controller_many = AdaptiveKLController(
        AdaptiveKLConfig(
            initial_kl_coefficient=0.2,
            target_kl=6.0,
            adaptation_horizon=10000,
            min_coefficient=1e-4,
            max_coefficient=10.0,
        )
    )

    result_one = controller_one.update(
        measured_kl=12.0,
        n_steps=1,
    )

    result_many = controller_many.update(
        measured_kl=12.0,
        n_steps=10,
    )

    assert result_many > result_one


def test_proportional_error_upper_clipping(
    adaptive_config,
):
    controller_one = AdaptiveKLController(
        adaptive_config
    )

    controller_two = AdaptiveKLController(
        AdaptiveKLConfig(
            initial_kl_coefficient=0.2,
            target_kl=6.0,
            adaptation_horizon=10000,
            min_coefficient=1e-4,
            max_coefficient=10.0,
        )
    )

    result_one = controller_one.update(
        measured_kl=12.0,
    )

    result_two = controller_two.update(
        measured_kl=1000.0,
    )

    assert result_one == pytest.approx(result_two)


def test_proportional_error_lower_clipping():
    controller_one = AdaptiveKLController()
    controller_two = AdaptiveKLController()

    result_one = controller_one.update(
        measured_kl=0.0,
    )

    result_two = controller_two.update(
        measured_kl=0.1,
    )

    assert result_one == pytest.approx(result_two)


# ==================================================
# Adaptive Update: Boundary Tests
# ==================================================

def test_coefficient_never_exceeds_maximum():
    config = AdaptiveKLConfig(
        initial_kl_coefficient=9.9,
        target_kl=1.0,
        adaptation_horizon=1,
        min_coefficient=0.001,
        max_coefficient=10.0,
    )

    controller = AdaptiveKLController(config)

    result = controller.update(
        measured_kl=100.0,
        n_steps=100,
    )

    assert result <= 10.0


def test_coefficient_never_falls_below_minimum():
    config = AdaptiveKLConfig(
        initial_kl_coefficient=0.001,
        target_kl=10.0,
        adaptation_horizon=1,
        min_coefficient=0.001,
        max_coefficient=10.0,
    )

    controller = AdaptiveKLController(config)

    result = controller.update(
        measured_kl=0.0,
        n_steps=100,
    )

    assert result >= 0.001


def test_coefficient_stays_at_maximum_after_clamping():
    config = AdaptiveKLConfig(
        initial_kl_coefficient=10.0,
        target_kl=1.0,
        adaptation_horizon=1,
        min_coefficient=0.001,
        max_coefficient=10.0,
    )

    controller = AdaptiveKLController(config)

    controller.update(
        measured_kl=100.0,
        n_steps=100,
    )

    assert controller.value() == 10.0


def test_coefficient_stays_at_minimum_after_clamping():
    config = AdaptiveKLConfig(
        initial_kl_coefficient=0.001,
        target_kl=10.0,
        adaptation_horizon=1,
        min_coefficient=0.001,
        max_coefficient=10.0,
    )

    controller = AdaptiveKLController(config)

    controller.update(
        measured_kl=0.0,
        n_steps=100,
    )

    assert controller.value() == 0.001


# ==================================================
# Adaptive Update: Validation Tests
# ==================================================

@pytest.mark.parametrize(
    "measured_kl,n_steps",
    [
        (-1.0, 1),
        (-0.1, 1),
        (1.0, 0),
        (1.0, -1),
        (-1.0, 0),
    ],
)
def test_adaptive_update_rejects_invalid_values(
    adaptive_controller,
    measured_kl,
    n_steps,
):
    with pytest.raises(ValueError):
        adaptive_controller.update(
            measured_kl=measured_kl,
            n_steps=n_steps,
        )


# ==================================================
# State and Repeated Update Tests
# ==================================================

def test_value_returns_current_coefficient(
    adaptive_controller,
):
    adaptive_controller.update(
        measured_kl=12.0,
    )

    assert adaptive_controller.value() == pytest.approx(
        adaptive_controller.coefficient
    )


def test_multiple_high_kl_updates_increase_coefficient(
    adaptive_controller,
):
    initial = adaptive_controller.value()

    for _ in range(5):
        adaptive_controller.update(
            measured_kl=12.0,
        )

    assert adaptive_controller.value() > initial


def test_multiple_low_kl_updates_decrease_coefficient(
    adaptive_controller,
):
    initial = adaptive_controller.value()

    for _ in range(5):
        adaptive_controller.update(
            measured_kl=0.0,
        )

    assert adaptive_controller.value() < initial


def test_independent_controllers_have_independent_state():
    controller_one = AdaptiveKLController()
    controller_two = AdaptiveKLController()

    controller_one.update(
        measured_kl=12.0,
    )

    assert controller_one.value() != controller_two.value()
    assert controller_two.value() == 0.2
