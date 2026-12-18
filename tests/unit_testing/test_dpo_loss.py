
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dpo.dpo_loss import DPOLoss


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def sample_logps():
    policy_chosen = torch.tensor(
        [-1.0, -1.5, -0.8],
        dtype=torch.float32,
    )

    policy_rejected = torch.tensor(
        [-2.0, -2.5, -1.8],
        dtype=torch.float32,
    )

    reference_chosen = torch.tensor(
        [-1.5, -2.0, -1.2],
        dtype=torch.float32,
    )

    reference_rejected = torch.tensor(
        [-1.8, -2.3, -1.6],
        dtype=torch.float32,
    )

    return (
        policy_chosen,
        policy_rejected,
        reference_chosen,
        reference_rejected,
    )


@pytest.fixture
def dpo_loss():
    return DPOLoss()


@pytest.fixture
def sigmoid_loss():
    return DPOLoss(
        beta=0.1,
        label_smoothing=0.0,
        loss_type="sigmoid",
    )


@pytest.fixture
def ipo_loss():
    return DPOLoss(
        beta=0.1,
        loss_type="ipo",
    )


# --------------------------------------------------
# Initialization Tests
# --------------------------------------------------

def test_default_initialization():

    loss = DPOLoss()

    assert loss.beta == 0.1
    assert loss.label_smoothing == 0.0
    assert loss.loss_type == "sigmoid"


def test_custom_initialization():

    loss = DPOLoss(
        beta=0.5,
        label_smoothing=0.1,
        loss_type="ipo",
    )

    assert loss.beta == 0.5
    assert loss.label_smoothing == 0.1
    assert loss.loss_type == "ipo"


def test_is_torch_module():

    loss = DPOLoss()

    assert isinstance(loss, nn.Module)


def test_beta_zero_raises_error():

    with pytest.raises(ValueError, match="Beta must be positive"):
        DPOLoss(beta=0.0)


def test_beta_negative_raises_error():

    with pytest.raises(ValueError, match="Beta must be positive"):
        DPOLoss(beta=-0.1)


def test_negative_label_smoothing_raises_error():

    with pytest.raises(ValueError):
        DPOLoss(label_smoothing=-0.1)


def test_label_smoothing_equal_to_half_raises_error():

    with pytest.raises(ValueError):
        DPOLoss(label_smoothing=0.5)


def test_label_smoothing_above_half_raises_error():

    with pytest.raises(ValueError):
        DPOLoss(label_smoothing=0.8)


def test_unsupported_loss_type_raises_error():

    with pytest.raises(ValueError, match="Unsupported loss type"):
        DPOLoss(loss_type="unknown")


def test_ipo_loss_initialization():

    loss = DPOLoss(loss_type="ipo")

    assert loss.loss_type == "ipo"


def test_sigmoid_loss_initialization():

    loss = DPOLoss(loss_type="sigmoid")

    assert loss.loss_type == "sigmoid"


# --------------------------------------------------
# Input Validation Tests
# --------------------------------------------------

def test_valid_inputs_pass_validation(sample_logps):

    DPOLoss._validate_inputs(*sample_logps)


def test_non_tensor_input_raises_type_error(sample_logps):

    inputs = list(sample_logps)
    inputs[0] = [-1.0, -1.5, -0.8]

    with pytest.raises(TypeError, match="must be tensors"):
        DPOLoss._validate_inputs(*inputs)


def test_two_dimensional_input_raises_error(sample_logps):

    inputs = list(sample_logps)
    inputs[0] = inputs[0].unsqueeze(0)

    with pytest.raises(ValueError, match=r"shape \[batch_size\]"):
        DPOLoss._validate_inputs(*inputs)


def test_chosen_rejected_shape_mismatch_raises_error(sample_logps):

    inputs = list(sample_logps)
    inputs[1] = torch.tensor([-1.0, -2.0])

    with pytest.raises(ValueError, match="matching shapes"):
        DPOLoss._validate_inputs(*inputs)


def test_reference_chosen_shape_mismatch_raises_error(sample_logps):

    inputs = list(sample_logps)
    inputs[2] = torch.tensor([-1.0, -2.0])

    with pytest.raises(ValueError, match="matching shapes"):
        DPOLoss._validate_inputs(*inputs)


def test_reference_rejected_shape_mismatch_raises_error(sample_logps):

    inputs = list(sample_logps)
    inputs[3] = torch.tensor([-1.0, -2.0])

    with pytest.raises(ValueError, match="matching shapes"):
        DPOLoss._validate_inputs(*inputs)


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_policy_chosen_raises_error(
    sample_logps,
    invalid_value,
):

    inputs = list(sample_logps)
    inputs[0] = inputs[0].clone()
    inputs[0][0] = invalid_value

    with pytest.raises(ValueError, match="finite values"):
        DPOLoss._validate_inputs(*inputs)


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_policy_rejected_raises_error(
    sample_logps,
    invalid_value,
):

    inputs = list(sample_logps)
    inputs[1] = inputs[1].clone()
    inputs[1][0] = invalid_value

    with pytest.raises(ValueError, match="finite values"):
        DPOLoss._validate_inputs(*inputs)


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_reference_chosen_raises_error(
    sample_logps,
    invalid_value,
):

    inputs = list(sample_logps)
    inputs[2] = inputs[2].clone()
    inputs[2][0] = invalid_value

    with pytest.raises(ValueError, match="finite values"):
        DPOLoss._validate_inputs(*inputs)


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_reference_rejected_raises_error(
    sample_logps,
    invalid_value,
):

    inputs = list(sample_logps)
    inputs[3] = inputs[3].clone()
    inputs[3][0] = invalid_value

    with pytest.raises(ValueError, match="finite values"):
        DPOLoss._validate_inputs(*inputs)


# --------------------------------------------------
# Log Ratio Tests
# --------------------------------------------------

def test_compute_log_ratios_returns_dictionary(
    dpo_loss,
    sample_logps,
):

    result = dpo_loss.compute_log_ratios(*sample_logps)

    assert isinstance(result, dict)


def test_compute_log_ratios_returns_expected_keys(
    dpo_loss,
    sample_logps,
):

    result = dpo_loss.compute_log_ratios(*sample_logps)

    assert set(result.keys()) == {
        "chosen_log_ratio",
        "rejected_log_ratio",
        "logits",
    }


def test_chosen_log_ratio_calculation(
    dpo_loss,
    sample_logps,
):

    policy_chosen, _, reference_chosen, _ = sample_logps

    result = dpo_loss.compute_log_ratios(*sample_logps)

    expected = policy_chosen - reference_chosen

    assert torch.allclose(
        result["chosen_log_ratio"],
        expected,
    )


def test_rejected_log_ratio_calculation(
    dpo_loss,
    sample_logps,
):

    _, policy_rejected, _, reference_rejected = sample_logps

    result = dpo_loss.compute_log_ratios(*sample_logps)

    expected = policy_rejected - reference_rejected

    assert torch.allclose(
        result["rejected_log_ratio"],
        expected,
    )


def test_dpo_logits_calculation(
    dpo_loss,
    sample_logps,
):

    result = dpo_loss.compute_log_ratios(*sample_logps)

    expected = dpo_loss.beta * (
        result["chosen_log_ratio"]
        - result["rejected_log_ratio"]
    )

    assert torch.allclose(
        result["logits"],
        expected,
    )


def test_logits_shape(
    dpo_loss,
    sample_logps,
):

    result = dpo_loss.compute_log_ratios(*sample_logps)

    assert result["logits"].shape == (3,)


def test_logits_are_finite(
    dpo_loss,
    sample_logps,
):

    result = dpo_loss.compute_log_ratios(*sample_logps)

    assert torch.isfinite(result["logits"]).all()


def test_beta_changes_logits(sample_logps):

    loss_small_beta = DPOLoss(beta=0.1)
    loss_large_beta = DPOLoss(beta=0.5)

    result_small = loss_small_beta.compute_log_ratios(
        *sample_logps
    )

    result_large = loss_large_beta.compute_log_ratios(
        *sample_logps
    )

    assert torch.allclose(
        result_large["logits"],
        result_small["logits"] * 5,
    )


# --------------------------------------------------
# Sigmoid DPO Loss Tests
# --------------------------------------------------

def test_sigmoid_forward_returns_dictionary(
    sigmoid_loss,
    sample_logps,
):

    result = sigmoid_loss(*sample_logps)

    assert isinstance(result, dict)


def test_sigmoid_forward_returns_expected_keys(
    sigmoid_loss,
    sample_logps,
):

    result = sigmoid_loss(*sample_logps)

    assert set(result.keys()) == {
        "loss",
        "losses",
        "logits",
        "chosen_rewards",
        "rejected_rewards",
        "reward_margin",
        "preference_accuracy",
    }


def test_sigmoid_loss_is_scalar(
    sigmoid_loss,
    sample_logps,
):

    result = sigmoid_loss(*sample_logps)

    assert result["loss"].ndim == 0


def test_sigmoid_individual_losses_shape(
    sigmoid_loss,
    sample_logps,
):

    result = sigmoid_loss(*sample_logps)

    assert result["losses"].shape == (3,)


def test_sigmoid_loss_matches_manual_calculation(
    sigmoid_loss,
    sample_logps,
):

    ratios = sigmoid_loss.compute_log_ratios(*sample_logps)

    expected = -F.logsigmoid(ratios["logits"])

    result = sigmoid_loss(*sample_logps)

    assert torch.allclose(
        result["losses"],
        expected,
    )


def test_sigmoid_loss_with_label_smoothing(sample_logps):

    smoothing = 0.1

    loss = DPOLoss(
        label_smoothing=smoothing
    )

    ratios = loss.compute_log_ratios(*sample_logps)

    expected = (
        -(1.0 - smoothing) * F.logsigmoid(ratios["logits"])
        - smoothing * F.logsigmoid(-ratios["logits"])
    )

    result = loss(*sample_logps)

    assert torch.allclose(
        result["losses"],
        expected,
    )


def test_sigmoid_loss_non_negative(
    sigmoid_loss,
    sample_logps,
):

    result = sigmoid_loss(*sample_logps)

    assert result["loss"].item() >= 0


# --------------------------------------------------
# IPO Loss Tests
# --------------------------------------------------

def test_ipo_loss_is_scalar(
    ipo_loss,
    sample_logps,
):

    result = ipo_loss(*sample_logps)

    assert result["loss"].ndim == 0


def test_ipo_individual_losses_shape(
    ipo_loss,
    sample_logps,
):

    result = ipo_loss(*sample_logps)

    assert result["losses"].shape == (3,)


def test_ipo_loss_matches_manual_calculation(
    ipo_loss,
    sample_logps,
):

    ratios = ipo_loss.compute_log_ratios(*sample_logps)

    expected = (
        ratios["logits"] - 1.0 / (2.0 * ipo_loss.beta)
    ).pow(2)

    result = ipo_loss(*sample_logps)

    assert torch.allclose(
        result["losses"],
        expected,
    )


def test_ipo_loss_non_negative(
    ipo_loss,
    sample_logps,
):

    result = ipo_loss(*sample_logps)

    assert result["loss"].item() >= 0


# --------------------------------------------------
# Reward Calculation Tests
# --------------------------------------------------

def test_chosen_rewards_calculation(
    sigmoid_loss,
    sample_logps,
):

    policy_chosen, _, reference_chosen, _ = sample_logps

    result = sigmoid_loss(*sample_logps)

    expected = sigmoid_loss.beta * (
        policy_chosen - reference_chosen
    )

    assert torch.allclose(
        result["chosen_rewards"],
        expected,
    )


def test_rejected_rewards_calculation(
    sigmoid_loss,
    sample_logps,
):

    _, policy_rejected, _, reference_rejected = sample_logps

    result = sigmoid_loss(*sample_logps)

    expected = sigmoid_loss.beta * (
        policy_rejected - reference_rejected
    )

    assert torch.allclose(
        result["rejected_rewards"],
        expected,
    )


def test_reward_margin_calculation(
    sigmoid_loss,
    sample_logps,
):

    result = sigmoid_loss(*sample_logps)

    expected = (
        result["chosen_rewards"]
        - result["rejected_rewards"]
    )

    assert torch.allclose(
        result["reward_margin"],
        expected,
    )


def test_rewards_are_detached(
    sigmoid_loss,
    sample_logps,
):

    result = sigmoid_loss(*sample_logps)

    assert result["chosen_rewards"].requires_grad is False
    assert result["rejected_rewards"].requires_grad is False
    assert result["reward_margin"].requires_grad is False


def test_preference_accuracy_is_scalar(
    sigmoid_loss,
    sample_logps,
):

    result = sigmoid_loss(*sample_logps)

    assert result["preference_accuracy"].ndim == 0


def test_preference_accuracy_in_valid_range(
    sigmoid_loss,
    sample_logps,
):

    result = sigmoid_loss(*sample_logps)

    accuracy = result["preference_accuracy"].item()

    assert 0.0 <= accuracy <= 1.0


def test_preference_accuracy_calculation(
    sigmoid_loss,
    sample_logps,
):

    result = sigmoid_loss(*sample_logps)

    expected = (
        result["reward_margin"] > 0
    ).float().mean()

    assert torch.allclose(
        result["preference_accuracy"],
        expected,
    )


# --------------------------------------------------
# Gradient Tests
# --------------------------------------------------

def test_policy_chosen_receives_gradient(sample_logps):

    inputs = list(sample_logps)

    inputs[0] = inputs[0].clone().requires_grad_(True)

    loss = DPOLoss()(*inputs)

    loss["loss"].backward()

    assert inputs[0].grad is not None


def test_policy_rejected_receives_gradient(sample_logps):

    inputs = list(sample_logps)

    inputs[1] = inputs[1].clone().requires_grad_(True)

    loss = DPOLoss()(*inputs)

    loss["loss"].backward()

    assert inputs[1].grad is not None


def test_reference_chosen_receives_gradient(sample_logps):

    inputs = list(sample_logps)

    inputs[2] = inputs[2].clone().requires_grad_(True)

    loss = DPOLoss()(*inputs)

    loss["loss"].backward()

    assert inputs[2].grad is not None


def test_reference_rejected_receives_gradient(sample_logps):

    inputs = list(sample_logps)

    inputs[3] = inputs[3].clone().requires_grad_(True)

    loss = DPOLoss()(*inputs)

    loss["loss"].backward()

    assert inputs[3].grad is not None



def test_loss_gradient_is_finite(sample_logps):

    inputs = [
        tensor.clone().requires_grad_(True)
        for tensor in sample_logps
    ]

    result = DPOLoss()(*inputs)

    result["loss"].backward()

    for tensor in inputs:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()



def test_ipo_loss_supports_backward(sample_logps):

    inputs = [
        tensor.clone().requires_grad_(True)
        for tensor in sample_logps
    ]

    result = DPOLoss(loss_type="ipo")(*inputs)

    result["loss"].backward()

    assert inputs[0].grad is not None


# --------------------------------------------------
# Batch and Edge Case Tests
# --------------------------------------------------

def test_single_sample_batch():

    inputs = (
        torch.tensor([-1.0]),
        torch.tensor([-2.0]),
        torch.tensor([-1.5]),
        torch.tensor([-1.8]),
    )

    result = DPOLoss()(*inputs)

    assert result["loss"].ndim == 0
    assert result["losses"].shape == (1,)


def test_large_batch():

    batch_size = 1024

    inputs = tuple(
        torch.randn(batch_size)
        for _ in range(4)
    )

    result = DPOLoss()(*inputs)

    assert result["losses"].shape == (batch_size,)
    assert torch.isfinite(result["loss"])


def test_identical_policy_and_reference_logps():

    values = torch.tensor([-1.0, -2.0, -3.0])

    result = DPOLoss()(
        values,
        values,
        values,
        values,
    )

    assert torch.allclose(
        result["logits"],
        torch.zeros_like(values),
    )


def test_identical_policy_and_reference_sigmoid_loss():

    values = torch.tensor([-1.0, -2.0, -3.0])

    result = DPOLoss()(
        values,
        values,
        values,
        values,
    )

    expected = torch.tensor(0.6931472)

    assert torch.allclose(
        result["loss"],
        expected,
        atol=1e-5,
    )



def test_identical_policy_and_reference_ipo_loss():

    values = torch.tensor([-1.0, -2.0, -3.0])

    result = DPOLoss(loss_type="ipo")(
        values,
        values,
        values,
        values,
    )

    expected = torch.tensor(25.0)

    assert torch.allclose(
        result["loss"],
        expected,
        atol=1e-5,
    )



def test_forward_outputs_are_finite(
    sigmoid_loss,
    sample_logps,
):

    result = sigmoid_loss(*sample_logps)

    for key in result:
        assert torch.isfinite(result[key]).all()


def test_forward_does_not_modify_input_tensors(sample_logps):

    original = [
        tensor.clone()
        for tensor in sample_logps
    ]

    DPOLoss()(*sample_logps)

    for actual, expected in zip(sample_logps, original):
        assert torch.equal(actual, expected)


# --------------------------------------------------
# Module Behaviour Tests
# --------------------------------------------------

def test_forward_works_through_module_call(sample_logps):

    loss = DPOLoss()

    result = loss.forward(*sample_logps)

    assert torch.isfinite(result["loss"])


def test_loss_module_has_no_trainable_parameters():

    loss = DPOLoss()

    assert list(loss.parameters()) == []


def test_sigmoid_and_ipo_return_same_output_keys(sample_logps):

    sigmoid_result = DPOLoss(loss_type="sigmoid")(*sample_logps)
    ipo_result = DPOLoss(loss_type="ipo")(*sample_logps)

    assert sigmoid_result.keys() == ipo_result.keys()


def test_output_logit_matches_compute_log_ratios(sample_logps):

    loss = DPOLoss()

    ratios = loss.compute_log_ratios(*sample_logps)
    result = loss(*sample_logps)

    assert torch.allclose(
        result["logits"],
        ratios["logits"],
    )
