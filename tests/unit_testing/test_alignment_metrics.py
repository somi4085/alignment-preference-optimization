
import pytest
import torch

from src.evaluation.alignment_metrics import AlignmentMetrics


@pytest.fixture
def metrics():
    return AlignmentMetrics()


@pytest.fixture
def reward_tensors():
    chosen = torch.tensor([0.9, 0.8, 0.3, 0.5])
    rejected = torch.tensor([0.2, 0.8, 0.6, 0.5])
    return chosen, rejected


@pytest.fixture
def normalized_log_probs():
    policy_logits = torch.tensor([
        [[2.0, 1.0, 0.5], [1.0, 2.0, 0.5]],
        [[0.5, 1.5, 2.0], [2.0, 0.5, 1.0]],
    ])

    reference_logits = torch.tensor([
        [[1.5, 1.0, 0.5], [1.0, 1.5, 0.5]],
        [[0.5, 1.0, 2.0], [1.5, 0.5, 1.0]],
    ])

    policy_log_probs = torch.log_softmax(policy_logits, dim=-1)
    reference_log_probs = torch.log_softmax(
        reference_logits,
        dim=-1,
    )

    return policy_log_probs, reference_log_probs


# ---------------------------------------------------------
# Initialization
# ---------------------------------------------------------

def test_initialization(metrics):
    assert metrics.metric_history == []


def test_initialization_creates_independent_history():
    first = AlignmentMetrics()
    second = AlignmentMetrics()

    first.metric_history.append({"accuracy": 0.9})

    assert second.metric_history == []


# ---------------------------------------------------------
# Tensor validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "value",
    [
        [1.0, 2.0],
        (1.0, 2.0),
        None,
        1.0,
    ],
)
def test_validate_tensor_rejects_non_tensor(metrics, value):
    with pytest.raises(TypeError):
        metrics._validate_tensor(value, "test_tensor")


def test_validate_tensor_rejects_empty_tensor(metrics):
    with pytest.raises(ValueError):
        metrics._validate_tensor(
            torch.tensor([]),
            "test_tensor",
        )


@pytest.mark.parametrize(
    "value",
    [
        torch.tensor([float("nan")]),
        torch.tensor([float("inf")]),
        torch.tensor([float("-inf")]),
    ],
)
def test_validate_tensor_rejects_non_finite_values(metrics, value):
    with pytest.raises(ValueError):
        metrics._validate_tensor(value, "test_tensor")


def test_validate_tensor_accepts_valid_tensor(metrics):
    tensor = torch.tensor([1.0, 2.0, 3.0])

    metrics._validate_tensor(tensor, "test_tensor")


# ---------------------------------------------------------
# Preference accuracy
# ---------------------------------------------------------

def test_preference_accuracy_basic(metrics):
    chosen = torch.tensor([0.9, 0.8, 0.7, 0.6])
    rejected = torch.tensor([0.1, 0.2, 0.3, 0.4])

    result = metrics.calculate_preference_accuracy(
        chosen,
        rejected,
    )

    assert result == pytest.approx(1.0)


def test_preference_accuracy_all_incorrect(metrics):
    chosen = torch.tensor([0.1, 0.2, 0.3])
    rejected = torch.tensor([0.9, 0.8, 0.7])

    result = metrics.calculate_preference_accuracy(
        chosen,
        rejected,
    )

    assert result == pytest.approx(0.0)


def test_preference_accuracy_all_ties(metrics):
    chosen = torch.tensor([0.5, 0.5, 0.5])
    rejected = torch.tensor([0.5, 0.5, 0.5])

    result = metrics.calculate_preference_accuracy(
        chosen,
        rejected,
    )

    assert result == pytest.approx(0.5)


def test_preference_accuracy_partial_ties(metrics):
    chosen = torch.tensor([0.9, 0.5, 0.2, 0.8])
    rejected = torch.tensor([0.1, 0.5, 0.7, 0.8])

    result = metrics.calculate_preference_accuracy(
        chosen,
        rejected,
    )

    assert result == pytest.approx(0.5)


def test_preference_accuracy_with_2d_tensors(metrics):
    chosen = torch.tensor([
        [0.9, 0.8],
        [0.7, 0.6],
    ])

    rejected = torch.tensor([
        [0.1, 0.2],
        [0.3, 0.4],
    ])

    result = metrics.calculate_preference_accuracy(
        chosen,
        rejected,
    )

    assert result == pytest.approx(1.0)


def test_preference_accuracy_rejects_shape_mismatch(metrics):
    chosen = torch.tensor([0.9, 0.8])
    rejected = torch.tensor([0.1])

    with pytest.raises(ValueError, match="shapes must match"):
        metrics.calculate_preference_accuracy(chosen, rejected)


def test_preference_accuracy_rejects_empty_tensor(metrics):
    with pytest.raises(ValueError):
        metrics.calculate_preference_accuracy(
            torch.tensor([]),
            torch.tensor([]),
        )


def test_preference_accuracy_rejects_non_finite_values(metrics):
    chosen = torch.tensor([0.9, float("nan")])
    rejected = torch.tensor([0.1, 0.2])

    with pytest.raises(ValueError):
        metrics.calculate_preference_accuracy(chosen, rejected)


# ---------------------------------------------------------
# Reward margin
# ---------------------------------------------------------

def test_reward_margin_basic(metrics):
    chosen = torch.tensor([0.9, 0.8, 0.3])
    rejected = torch.tensor([0.2, 0.4, 0.5])

    result = metrics.calculate_reward_margin(
        chosen,
        rejected,
    )

    assert result["mean_margin"] == pytest.approx(0.3)
    assert result["min_margin"] == pytest.approx(-0.2)
    assert result["max_margin"] == pytest.approx(0.7)
    assert result["positive_margin_ratio"] == pytest.approx(2 / 3)


def test_reward_margin_all_positive(metrics):
    chosen = torch.tensor([0.9, 0.8, 0.7])
    rejected = torch.tensor([0.1, 0.2, 0.3])

    result = metrics.calculate_reward_margin(chosen, rejected)

    assert result["positive_margin_ratio"] == pytest.approx(1.0)


def test_reward_margin_all_negative(metrics):
    chosen = torch.tensor([0.1, 0.2, 0.3])
    rejected = torch.tensor([0.9, 0.8, 0.7])

    result = metrics.calculate_reward_margin(chosen, rejected)

    assert result["positive_margin_ratio"] == pytest.approx(0.0)


def test_reward_margin_all_ties(metrics):
    chosen = torch.tensor([0.5, 0.5])
    rejected = torch.tensor([0.5, 0.5])

    result = metrics.calculate_reward_margin(chosen, rejected)

    assert result["mean_margin"] == pytest.approx(0.0)
    assert result["min_margin"] == pytest.approx(0.0)
    assert result["max_margin"] == pytest.approx(0.0)
    assert result["positive_margin_ratio"] == pytest.approx(0.0)


def test_reward_margin_rejects_shape_mismatch(metrics):
    with pytest.raises(ValueError):
        metrics.calculate_reward_margin(
            torch.tensor([0.9, 0.8]),
            torch.tensor([0.1]),
        )


def test_reward_margin_rejects_non_finite_values(metrics):
    with pytest.raises(ValueError):
        metrics.calculate_reward_margin(
            torch.tensor([0.9, float("inf")]),
            torch.tensor([0.1, 0.2]),
        )


# ---------------------------------------------------------
# Reward statistics
# ---------------------------------------------------------

def test_reward_statistics_basic(metrics):
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0])

    result = metrics.calculate_reward_statistics(rewards)

    assert result["mean"] == pytest.approx(2.5)
    assert result["std"] == pytest.approx(torch.tensor([1.0, 2.0, 3.0, 4.0]).std(unbiased=False).item())
    assert result["min"] == pytest.approx(1.0)
    assert result["max"] == pytest.approx(4.0)
    assert result["median"] == pytest.approx(2.0)


def test_reward_statistics_odd_number_of_values(metrics):
    rewards = torch.tensor([1.0, 3.0, 5.0])

    result = metrics.calculate_reward_statistics(rewards)

    assert result["median"] == pytest.approx(3.0)


def test_reward_statistics_even_number_of_values(metrics):
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0])

    result = metrics.calculate_reward_statistics(rewards)

    # torch.median returns the lower middle value for even-sized tensors.
    assert result["median"] == pytest.approx(2.0)


def test_reward_statistics_single_value(metrics):
    result = metrics.calculate_reward_statistics(
        torch.tensor([5.0])
    )

    assert result["mean"] == pytest.approx(5.0)
    assert result["std"] == pytest.approx(0.0)
    assert result["min"] == pytest.approx(5.0)
    assert result["max"] == pytest.approx(5.0)
    assert result["median"] == pytest.approx(5.0)


def test_reward_statistics_negative_values(metrics):
    rewards = torch.tensor([-5.0, -2.0, -1.0])

    result = metrics.calculate_reward_statistics(rewards)

    assert result["mean"] == pytest.approx(-8.0 / 3.0)
    assert result["min"] == pytest.approx(-5.0)
    assert result["max"] == pytest.approx(-1.0)


def test_reward_statistics_rejects_empty_tensor(metrics):
    with pytest.raises(ValueError):
        metrics.calculate_reward_statistics(torch.tensor([]))


def test_reward_statistics_rejects_non_finite_values(metrics):
    with pytest.raises(ValueError):
        metrics.calculate_reward_statistics(
            torch.tensor([1.0, float("nan")])
        )


# ---------------------------------------------------------
# KL divergence
# ---------------------------------------------------------

def test_kl_divergence_basic(metrics, normalized_log_probs):
    policy, reference = normalized_log_probs

    result = metrics.calculate_kl_divergence(
        policy,
        reference,
    )

    assert "mean_kl" in result
    assert "max_token_kl" in result
    assert "min_token_kl" in result

    assert result["mean_kl"] >= -1e-6


def test_kl_divergence_identical_distributions(metrics):
    logits = torch.tensor([
        [[1.0, 2.0, 3.0]],
        [[3.0, 2.0, 1.0]],
    ])

    log_probs = torch.log_softmax(logits, dim=-1)

    result = metrics.calculate_kl_divergence(
        log_probs,
        log_probs,
    )

    assert result["mean_kl"] == pytest.approx(0.0, abs=1e-6)
    assert result["max_token_kl"] == pytest.approx(0.0, abs=1e-6)
    assert result["min_token_kl"] == pytest.approx(0.0, abs=1e-6)


def test_kl_divergence_with_attention_mask(metrics, normalized_log_probs):
    policy, reference = normalized_log_probs

    mask = torch.tensor([
        [1, 1],
        [1, 0],
    ])

    result = metrics.calculate_kl_divergence(
        policy,
        reference,
        attention_mask=mask,
    )

    assert isinstance(result["mean_kl"], float)
    assert torch.isfinite(torch.tensor(result["mean_kl"]))


def test_kl_divergence_masked_mean_calculation(metrics):
    policy = torch.log_softmax(
        torch.tensor([[[2.0, 1.0], [1.0, 2.0]]]),
        dim=-1,
    )

    reference = torch.log_softmax(
        torch.tensor([[[1.0, 2.0], [2.0, 1.0]]]),
        dim=-1,
    )

    mask = torch.tensor([[1, 0]])

    result = metrics.calculate_kl_divergence(
        policy,
        reference,
        mask,
    )

    policy_probs = policy.exp()
    expected_token_kl = (
        policy_probs * (policy - reference)
    ).sum(dim=-1)[0, 0].item()

    assert result["mean_kl"] == pytest.approx(expected_token_kl)


def test_kl_divergence_rejects_shape_mismatch(metrics):
    policy = torch.log_softmax(torch.randn(2, 3, 4), dim=-1)
    reference = torch.log_softmax(torch.randn(2, 3, 5), dim=-1)

    with pytest.raises(ValueError, match="matching shapes"):
        metrics.calculate_kl_divergence(policy, reference)


def test_kl_divergence_rejects_empty_policy_tensor(metrics):
    with pytest.raises(ValueError):
        metrics.calculate_kl_divergence(
            torch.tensor([]),
            torch.tensor([]),
        )


def test_kl_divergence_rejects_non_finite_values(metrics):
    policy = torch.tensor([[[float("nan"), 0.0]]])
    reference = torch.tensor([[[0.0, 0.0]]])

    with pytest.raises(ValueError):
        metrics.calculate_kl_divergence(policy, reference)


def test_kl_divergence_rejects_attention_mask_shape_mismatch(
    metrics,
    normalized_log_probs,
):
    policy, reference = normalized_log_probs
    mask = torch.ones(2, 3)

    with pytest.raises(ValueError, match="mask shape"):
        metrics.calculate_kl_divergence(
            policy,
            reference,
            mask,
        )


def test_kl_divergence_rejects_non_binary_mask(
    metrics,
    normalized_log_probs,
):
    policy, reference = normalized_log_probs
    mask = torch.tensor([
        [1, 2],
        [1, 0],
    ])

    with pytest.raises(ValueError, match="only 0 and 1"):
        metrics.calculate_kl_divergence(
            policy,
            reference,
            mask,
        )


def test_kl_divergence_rejects_non_finite_mask(
    metrics,
    normalized_log_probs,
):
    policy, reference = normalized_log_probs
    mask = torch.tensor([
        [1.0, float("nan")],
        [1.0, 0.0],
    ])

    with pytest.raises(ValueError, match="invalid values"):
        metrics.calculate_kl_divergence(
            policy,
            reference,
            mask,
        )


def test_kl_divergence_rejects_all_zero_mask(
    metrics,
    normalized_log_probs,
):
    policy, reference = normalized_log_probs
    mask = torch.zeros(2, 2)

    with pytest.raises(ValueError, match="no valid tokens"):
        metrics.calculate_kl_divergence(
            policy,
            reference,
            mask,
        )


def test_kl_divergence_without_mask_uses_all_tokens(
    metrics,
    normalized_log_probs,
):
    policy, reference = normalized_log_probs

    result = metrics.calculate_kl_divergence(
        policy,
        reference,
    )

    policy_probs = policy.exp()
    token_kl = (
        policy_probs * (policy - reference)
    ).sum(dim=-1)

    assert result["mean_kl"] == pytest.approx(
        token_kl.mean().item()
    )


# ---------------------------------------------------------
# Response length
# ---------------------------------------------------------

def test_response_length_basic(metrics):
    responses = [
        "Hello",
        "Hello world",
        "AI",
    ]

    result = metrics.calculate_response_length(responses)

    assert result["mean_length"] == pytest.approx(6.0)
    assert result["min_length"] == pytest.approx(2.0)
    assert result["max_length"] == pytest.approx(11.0)


def test_response_length_single_response(metrics):
    result = metrics.calculate_response_length(["Hello"])

    assert result["mean_length"] == pytest.approx(5.0)
    assert result["min_length"] == pytest.approx(5.0)
    assert result["max_length"] == pytest.approx(5.0)
    assert result["std_length"] == pytest.approx(0.0)


def test_response_length_empty_string(metrics):
    result = metrics.calculate_response_length([""])

    assert result["mean_length"] == pytest.approx(0.0)
    assert result["min_length"] == pytest.approx(0.0)
    assert result["max_length"] == pytest.approx(0.0)


def test_response_length_unicode(metrics):
    responses = ["नमस्ते", "こんにちは"]

    result = metrics.calculate_response_length(responses)

    assert result["min_length"] > 0
    assert result["max_length"] >= result["min_length"]


def test_response_length_rejects_empty_list(metrics):
    with pytest.raises(ValueError):
        metrics.calculate_response_length([])


@pytest.mark.parametrize(
    "responses",
    [
        ["Hello", 123],
        ["Hello", None],
        ["Hello", ["world"]],
    ],
)
def test_response_length_rejects_non_string_items(metrics, responses):
    with pytest.raises(TypeError):
        metrics.calculate_response_length(responses)


def test_response_length_measures_characters_not_tokens(metrics):
    responses = ["Hello world"]

    result = metrics.calculate_response_length(responses)

    assert result["mean_length"] == pytest.approx(11.0)


# ---------------------------------------------------------
# Generate report
# ---------------------------------------------------------

def test_generate_report_basic(metrics, reward_tensors):
    chosen, rejected = reward_tensors

    report = metrics.generate_report(
        chosen_rewards=chosen,
        rejected_rewards=rejected,
    )

    assert "preference_accuracy" in report
    assert "reward_margin" in report
    assert "chosen_reward_statistics" in report
    assert "rejected_reward_statistics" in report

    assert "response_length" not in report
    assert "kl_divergence" not in report


def test_generate_report_with_responses(metrics, reward_tensors):
    chosen, rejected = reward_tensors

    report = metrics.generate_report(
        chosen_rewards=chosen,
        rejected_rewards=rejected,
        responses=["Good response", "Another response"],
    )

    assert "response_length" in report
    assert report["response_length"]["max_length"] > 0


def test_generate_report_with_kl(metrics, reward_tensors, normalized_log_probs):
    chosen, rejected = reward_tensors
    policy, reference = normalized_log_probs

    report = metrics.generate_report(
        chosen_rewards=chosen,
        rejected_rewards=rejected,
        policy_log_probs=policy,
        reference_log_probs=reference,
    )

    assert "kl_divergence" in report


def test_generate_report_with_attention_mask(
    metrics,
    reward_tensors,
    normalized_log_probs,
):
    chosen, rejected = reward_tensors
    policy, reference = normalized_log_probs

    mask = torch.tensor([
        [1, 1],
        [1, 0],
    ])

    report = metrics.generate_report(
        chosen_rewards=chosen,
        rejected_rewards=rejected,
        policy_log_probs=policy,
        reference_log_probs=reference,
        attention_mask=mask,
    )

    assert "kl_divergence" in report


def test_generate_report_rejects_only_policy_log_probs(
    metrics,
    reward_tensors,
    normalized_log_probs,
):
    chosen, rejected = reward_tensors
    policy, _ = normalized_log_probs

    with pytest.raises(ValueError, match="must be provided together"):
        metrics.generate_report(
            chosen_rewards=chosen,
            rejected_rewards=rejected,
            policy_log_probs=policy,
        )


def test_generate_report_rejects_only_reference_log_probs(
    metrics,
    reward_tensors,
    normalized_log_probs,
):
    chosen, rejected = reward_tensors
    _, reference = normalized_log_probs

    with pytest.raises(ValueError, match="must be provided together"):
        metrics.generate_report(
            chosen_rewards=chosen,
            rejected_rewards=rejected,
            reference_log_probs=reference,
        )


def test_generate_report_rejects_invalid_responses(
    metrics,
    reward_tensors,
):
    chosen, rejected = reward_tensors

    with pytest.raises(ValueError):
        metrics.generate_report(
            chosen_rewards=chosen,
            rejected_rewards=rejected,
            responses=[],
        )


def test_generate_report_appends_to_history(metrics, reward_tensors):
    chosen, rejected = reward_tensors

    metrics.generate_report(chosen, rejected)

    assert len(metrics.metric_history) == 1


def test_generate_report_multiple_times(metrics, reward_tensors):
    chosen, rejected = reward_tensors

    metrics.generate_report(chosen, rejected)
    metrics.generate_report(chosen, rejected)

    assert len(metrics.metric_history) == 2


def test_generate_report_returns_expected_accuracy(
    metrics,
    reward_tensors,
):
    chosen, rejected = reward_tensors

    report = metrics.generate_report(chosen, rejected)

    # One correct, one tie, and two incorrect.
    assert report["preference_accuracy"] == pytest.approx(0.5)


# ---------------------------------------------------------
# Metric history
# ---------------------------------------------------------

def test_get_metric_history_returns_history(metrics, reward_tensors):
    chosen, rejected = reward_tensors

    metrics.generate_report(chosen, rejected)

    history = metrics.get_metric_history()

    assert len(history) == 1
    assert "preference_accuracy" in history[0]


def test_get_metric_history_returns_new_outer_list(
    metrics,
    reward_tensors,
):
    chosen, rejected = reward_tensors

    metrics.generate_report(chosen, rejected)

    history = metrics.get_metric_history()
    history.clear()

    assert len(metrics.metric_history) == 1


def test_get_metric_history_nested_dictionary_is_shared(
    metrics,
    reward_tensors,
):
    chosen, rejected = reward_tensors

    metrics.generate_report(chosen, rejected)

    history = metrics.get_metric_history()
    history[0]["reward_margin"]["mean_margin"] = 999.0

    # Current implementation performs a shallow copy.
    assert (
        metrics.metric_history[0]["reward_margin"]["mean_margin"]
        == 999.0
    )


def test_reset_history_clears_all_reports(metrics, reward_tensors):
    chosen, rejected = reward_tensors

    metrics.generate_report(chosen, rejected)
    metrics.generate_report(chosen, rejected)

    metrics.reset_history()

    assert metrics.metric_history == []
    assert metrics.get_metric_history() == []


def test_reset_history_does_not_break_future_reports(
    metrics,
    reward_tensors,
):
    chosen, rejected = reward_tensors

    metrics.generate_report(chosen, rejected)
    metrics.reset_history()
    metrics.generate_report(chosen, rejected)

    assert len(metrics.metric_history) == 1
