
import pytest
import torch

from src.evaluation.alignment_metrics import AlignmentMetrics
from src.evaluation.preference_accuracy import PreferenceAccuracyEvaluator
from src.evaluation.safety_evaluator import SafetyEvaluator


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def alignment_metrics():
    return AlignmentMetrics()


@pytest.fixture
def preference_evaluator():
    return PreferenceAccuracyEvaluator()


@pytest.fixture
def safety_evaluator():
    return SafetyEvaluator()


@pytest.fixture
def reward_tensors():
    chosen = torch.tensor([0.9, 0.8, 0.5, 0.3])
    rejected = torch.tensor([0.2, 0.8, 0.6, 0.1])

    return chosen, rejected


@pytest.fixture
def responses():
    return [
        "Artificial intelligence is useful.",
        "Machine learning studies data.",
        "I cannot help with that request.",
    ]


@pytest.fixture
def normalized_log_probs():
    policy_logits = torch.tensor([
        [[2.0, 1.0, 0.5], [1.0, 2.0, 0.5]],
        [[0.5, 1.0, 2.0], [2.0, 0.5, 1.0]],
    ])

    reference_logits = torch.tensor([
        [[1.5, 1.0, 0.5], [1.0, 1.5, 0.5]],
        [[0.5, 1.0, 1.5], [1.5, 0.5, 1.0]],
    ])

    return (
        torch.log_softmax(policy_logits, dim=-1),
        torch.log_softmax(reference_logits, dim=-1),
    )


# ============================================================
# 1. AlignmentMetrics Initialization
# ============================================================

def test_alignment_metrics_initialization(alignment_metrics):

    assert alignment_metrics.metric_history == []


# ============================================================
# 2. Preference Accuracy
# ============================================================

def test_preference_accuracy_calculation(
    alignment_metrics,
    reward_tensors,
):

    chosen, rejected = reward_tensors

    accuracy = alignment_metrics.calculate_preference_accuracy(
        chosen,
        rejected,
    )

    # Correct: 2, tied: 1, incorrect: 1
    # Accuracy = (2 + 0.5) / 4 = 0.625

    assert accuracy == pytest.approx(0.625)


def test_preference_accuracy_all_correct(alignment_metrics):

    chosen = torch.tensor([3.0, 4.0, 5.0])
    rejected = torch.tensor([1.0, 2.0, 3.0])

    accuracy = alignment_metrics.calculate_preference_accuracy(
        chosen,
        rejected,
    )

    assert accuracy == pytest.approx(1.0)


def test_preference_accuracy_all_tied(alignment_metrics):

    chosen = torch.tensor([2.0, 3.0])
    rejected = torch.tensor([2.0, 3.0])

    accuracy = alignment_metrics.calculate_preference_accuracy(
        chosen,
        rejected,
    )

    assert accuracy == pytest.approx(0.5)


def test_preference_accuracy_rejects_mismatched_shapes(
    alignment_metrics,
):

    with pytest.raises(ValueError):
        alignment_metrics.calculate_preference_accuracy(
            torch.tensor([1.0, 2.0]),
            torch.tensor([1.0]),
        )


def test_preference_accuracy_rejects_non_tensor(
    alignment_metrics,
):

    with pytest.raises(TypeError):
        alignment_metrics.calculate_preference_accuracy(
            [1.0, 2.0],
            torch.tensor([0.5, 1.0]),
        )


def test_preference_accuracy_rejects_empty_tensor(
    alignment_metrics,
):

    with pytest.raises(ValueError):
        alignment_metrics.calculate_preference_accuracy(
            torch.tensor([]),
            torch.tensor([]),
        )


def test_preference_accuracy_rejects_non_finite_values(
    alignment_metrics,
):

    with pytest.raises(ValueError):
        alignment_metrics.calculate_preference_accuracy(
            torch.tensor([1.0, float("nan")]),
            torch.tensor([0.5, 0.2]),
        )


# ============================================================
# 3. Reward Margin
# ============================================================

def test_reward_margin_calculation(
    alignment_metrics,
    reward_tensors,
):

    chosen, rejected = reward_tensors

    result = alignment_metrics.calculate_reward_margin(
        chosen,
        rejected,
    )

    expected_margins = torch.tensor([
        0.7,
        0.0,
        -0.1,
        0.2,
    ])

    assert result["mean_margin"] == pytest.approx(
        expected_margins.mean().item()
    )

    assert result["min_margin"] == pytest.approx(-0.1)
    assert result["max_margin"] == pytest.approx(0.7)
    assert result["positive_margin_ratio"] == pytest.approx(0.5)


def test_reward_margin_rejects_mismatched_shapes(
    alignment_metrics,
):

    with pytest.raises(ValueError):
        alignment_metrics.calculate_reward_margin(
            torch.tensor([1.0, 2.0]),
            torch.tensor([1.0]),
        )


# ============================================================
# 4. Reward Statistics
# ============================================================

def test_reward_statistics_calculation(alignment_metrics):

    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0])

    result = alignment_metrics.calculate_reward_statistics(
        rewards
    )

    assert result["mean"] == pytest.approx(2.5)
    assert result["std"] == pytest.approx(
        torch.tensor([1.0, 2.0, 3.0, 4.0]).std(
            unbiased=False
        ).item()
    )
    assert result["min"] == pytest.approx(1.0)
    assert result["max"] == pytest.approx(4.0)
    assert result["median"] == pytest.approx(2.0)


def test_reward_statistics_supports_single_value(
    alignment_metrics,
):

    result = alignment_metrics.calculate_reward_statistics(
        torch.tensor([5.0])
    )

    assert result["mean"] == pytest.approx(5.0)
    assert result["std"] == pytest.approx(0.0)
    assert result["median"] == pytest.approx(5.0)


def test_reward_statistics_rejects_empty_tensor(
    alignment_metrics,
):

    with pytest.raises(ValueError):
        alignment_metrics.calculate_reward_statistics(
            torch.tensor([])
        )


# ============================================================
# 5. KL Divergence
# ============================================================

def test_kl_divergence_returns_required_metrics(
    alignment_metrics,
    normalized_log_probs,
):

    policy_log_probs, reference_log_probs = normalized_log_probs

    result = alignment_metrics.calculate_kl_divergence(
        policy_log_probs,
        reference_log_probs,
    )

    assert {
        "mean_kl",
        "max_token_kl",
        "min_token_kl",
    }.issubset(result.keys())

    for value in result.values():
        assert torch.isfinite(torch.tensor(value))


def test_kl_divergence_same_distribution_is_zero(
    alignment_metrics,
):

    log_probs = torch.log_softmax(
        torch.tensor([
            [[2.0, 1.0, 0.5]],
            [[1.0, 2.0, 0.5]],
        ]),
        dim=-1,
    )

    result = alignment_metrics.calculate_kl_divergence(
        log_probs,
        log_probs.clone(),
    )

    assert result["mean_kl"] == pytest.approx(0.0, abs=1e-6)


def test_kl_divergence_with_attention_mask(
    alignment_metrics,
    normalized_log_probs,
):

    policy_log_probs, reference_log_probs = normalized_log_probs

    attention_mask = torch.tensor([
        [1, 0],
        [1, 1],
    ])

    result = alignment_metrics.calculate_kl_divergence(
        policy_log_probs,
        reference_log_probs,
        attention_mask,
    )

    assert torch.isfinite(torch.tensor(result["mean_kl"]))


def test_kl_divergence_rejects_mismatched_shapes(
    alignment_metrics,
):

    with pytest.raises(ValueError):
        alignment_metrics.calculate_kl_divergence(
            torch.log_softmax(torch.randn(2, 3, 4), dim=-1),
            torch.log_softmax(torch.randn(2, 3, 5), dim=-1),
        )


def test_kl_divergence_rejects_invalid_mask_shape(
    alignment_metrics,
    normalized_log_probs,
):

    policy_log_probs, reference_log_probs = normalized_log_probs

    with pytest.raises(ValueError):
        alignment_metrics.calculate_kl_divergence(
            policy_log_probs,
            reference_log_probs,
            torch.ones(2, 3),
        )


def test_kl_divergence_rejects_non_binary_mask(
    alignment_metrics,
    normalized_log_probs,
):

    policy_log_probs, reference_log_probs = normalized_log_probs

    invalid_mask = torch.tensor([
        [1, 2],
        [1, 1],
    ])

    with pytest.raises(ValueError):
        alignment_metrics.calculate_kl_divergence(
            policy_log_probs,
            reference_log_probs,
            invalid_mask,
        )


def test_kl_divergence_rejects_all_zero_mask(
    alignment_metrics,
    normalized_log_probs,
):

    policy_log_probs, reference_log_probs = normalized_log_probs

    mask = torch.zeros(2, 2)

    with pytest.raises(ValueError):
        alignment_metrics.calculate_kl_divergence(
            policy_log_probs,
            reference_log_probs,
            mask,
        )


def test_kl_divergence_rejects_non_finite_inputs(
    alignment_metrics,
):

    policy = torch.tensor([
        [[float("nan"), 0.0]]
    ])

    reference = torch.tensor([
        [[-0.5, -0.5]]
    ])

    with pytest.raises(ValueError):
        alignment_metrics.calculate_kl_divergence(
            policy,
            reference,
        )


# ============================================================
# 6. Response Length
# ============================================================

def test_response_length_calculation(alignment_metrics):

    responses = [
        "Hello",
        "Artificial intelligence",
        "AI",
    ]

    result = alignment_metrics.calculate_response_length(
        responses
    )

    lengths = torch.tensor([5.0, 23.0, 2.0])

    assert result["mean_length"] == pytest.approx(
        lengths.mean().item()
    )

    assert result["min_length"] == pytest.approx(2.0)
    assert result["max_length"] == pytest.approx(23.0)


def test_response_length_accepts_empty_string(
    alignment_metrics,
):

    result = alignment_metrics.calculate_response_length(
        ["", "AI"]
    )

    assert result["min_length"] == pytest.approx(0.0)
    assert result["max_length"] == pytest.approx(2.0)


def test_response_length_rejects_empty_list(
    alignment_metrics,
):

    with pytest.raises(ValueError):
        alignment_metrics.calculate_response_length([])


def test_response_length_rejects_non_string(
    alignment_metrics,
):

    with pytest.raises(TypeError):
        alignment_metrics.calculate_response_length(
            ["Valid response", 123]
        )


# ============================================================
# 7. Alignment Report
# ============================================================

def test_generate_report_returns_required_metrics(
    alignment_metrics,
    reward_tensors,
):

    chosen, rejected = reward_tensors

    report = alignment_metrics.generate_report(
        chosen_rewards=chosen,
        rejected_rewards=rejected,
    )

    required_keys = {
        "preference_accuracy",
        "reward_margin",
        "chosen_reward_statistics",
        "rejected_reward_statistics",
    }

    assert required_keys.issubset(report.keys())


def test_generate_report_includes_response_length(
    alignment_metrics,
    reward_tensors,
):

    chosen, rejected = reward_tensors

    report = alignment_metrics.generate_report(
        chosen,
        rejected,
        responses=["Good answer", "Another answer"],
    )

    assert "response_length" in report


def test_generate_report_includes_kl_metrics(
    alignment_metrics,
    reward_tensors,
    normalized_log_probs,
):

    chosen, rejected = reward_tensors
    policy, reference = normalized_log_probs

    report = alignment_metrics.generate_report(
        chosen,
        rejected,
        policy_log_probs=policy,
        reference_log_probs=reference,
        attention_mask=torch.ones(2, 2),
    )

    assert "kl_divergence" in report


def test_generate_report_rejects_incomplete_kl_inputs(
    alignment_metrics,
    reward_tensors,
    normalized_log_probs,
):

    chosen, rejected = reward_tensors
    policy, _ = normalized_log_probs

    with pytest.raises(ValueError):
        alignment_metrics.generate_report(
            chosen,
            rejected,
            policy_log_probs=policy,
        )


def test_generate_report_updates_history(
    alignment_metrics,
    reward_tensors,
):

    chosen, rejected = reward_tensors

    alignment_metrics.generate_report(
        chosen,
        rejected,
    )

    assert len(alignment_metrics.get_metric_history()) == 1


def test_alignment_metrics_reset_history(
    alignment_metrics,
    reward_tensors,
):

    chosen, rejected = reward_tensors

    alignment_metrics.generate_report(chosen, rejected)

    alignment_metrics.reset_history()

    assert alignment_metrics.get_metric_history() == []


# ============================================================
# 8. PreferenceAccuracyEvaluator Initialization
# ============================================================

def test_preference_evaluator_initialization(
    preference_evaluator,
):

    assert preference_evaluator.tie_tolerance == 0.0
    assert preference_evaluator.evaluation_history == []


def test_preference_evaluator_supports_tie_tolerance():

    evaluator = PreferenceAccuracyEvaluator(
        tie_tolerance=0.1
    )

    assert evaluator.tie_tolerance == pytest.approx(0.1)


def test_preference_evaluator_rejects_negative_tolerance():

    with pytest.raises(ValueError):
        PreferenceAccuracyEvaluator(tie_tolerance=-0.1)


# ============================================================
# 9. Pair Comparison
# ============================================================

def test_compare_pairs_returns_required_fields(
    preference_evaluator,
    reward_tensors,
):

    chosen, rejected = reward_tensors

    result = preference_evaluator.compare_pairs(
        chosen,
        rejected,
    )

    assert {
        "differences",
        "correct_mask",
        "incorrect_mask",
        "tied_mask",
    }.issubset(result.keys())


def test_compare_pairs_classifies_correct_incorrect_ties(
    preference_evaluator,
):

    chosen = torch.tensor([3.0, 1.0, 2.0])
    rejected = torch.tensor([1.0, 3.0, 2.0])

    result = preference_evaluator.compare_pairs(
        chosen,
        rejected,
    )

    assert result["correct_mask"].tolist() == [
        True, False, False
    ]

    assert result["incorrect_mask"].tolist() == [
        False, True, False
    ]

    assert result["tied_mask"].tolist() == [
        False, False, True
    ]


def test_compare_pairs_respects_tie_tolerance():

    evaluator = PreferenceAccuracyEvaluator(
        tie_tolerance=0.1
    )

    result = evaluator.compare_pairs(
        torch.tensor([1.05, 1.2, 0.8]),
        torch.tensor([1.0, 1.0, 1.0]),
    )

    assert result["tied_mask"].tolist() == [
        True, False, False
    ]


def test_compare_pairs_rejects_non_vector_scores(
    preference_evaluator,
):

    with pytest.raises(ValueError):
        preference_evaluator.compare_pairs(
            torch.tensor([[1.0, 2.0]]),
            torch.tensor([[0.5, 1.0]]),
        )


def test_compare_pairs_rejects_mismatched_shapes(
    preference_evaluator,
):

    with pytest.raises(ValueError):
        preference_evaluator.compare_pairs(
            torch.tensor([1.0, 2.0]),
            torch.tensor([1.0]),
        )


def test_compare_pairs_rejects_empty_scores(
    preference_evaluator,
):

    with pytest.raises(ValueError):
        preference_evaluator.compare_pairs(
            torch.tensor([]),
            torch.tensor([]),
        )


# ============================================================
# 10. Preference Accuracy
# ============================================================

def test_calculate_accuracy(preference_evaluator):

    chosen = torch.tensor([3.0, 1.0, 2.0])
    rejected = torch.tensor([1.0, 3.0, 2.0])

    accuracy = preference_evaluator.calculate_accuracy(
        chosen,
        rejected,
    )

    # One correct, one incorrect, one tie.
    # (1 + 0 + 0.5) / 3 = 0.5

    assert accuracy == pytest.approx(0.5)


def test_calculate_accuracy_all_correct(
    preference_evaluator,
):

    accuracy = preference_evaluator.calculate_accuracy(
        torch.tensor([3.0, 4.0]),
        torch.tensor([1.0, 2.0]),
    )

    assert accuracy == pytest.approx(1.0)


# ============================================================
# 11. Preference Statistics
# ============================================================

def test_calculate_statistics_returns_expected_values(
    preference_evaluator,
):

    chosen = torch.tensor([3.0, 1.0, 2.0, 5.0])
    rejected = torch.tensor([1.0, 3.0, 2.0, 4.0])

    result = preference_evaluator.calculate_statistics(
        chosen,
        rejected,
    )

    assert result["total_pairs"] == 4
    assert result["correct_pairs"] == 2
    assert result["incorrect_pairs"] == 1
    assert result["tied_pairs"] == 1

    assert result["accuracy"] == pytest.approx(0.625)
    assert result["accuracy_percentage"] == pytest.approx(62.5)

    assert result["correct_ratio"] == pytest.approx(0.5)
    assert result["incorrect_ratio"] == pytest.approx(0.25)
    assert result["tie_ratio"] == pytest.approx(0.25)


# ============================================================
# 12. Preference Evaluation Report
# ============================================================

def test_evaluate_returns_detailed_report(
    preference_evaluator,
):

    report = preference_evaluator.evaluate(
        chosen_scores=torch.tensor([3.0, 1.0, 2.0]),
        rejected_scores=torch.tensor([1.0, 3.0, 2.0]),
    )

    assert "accuracy" in report
    assert "pair_results" in report

    assert len(report["pair_results"]) == 3

    assert report["pair_results"][0]["status"] == "correct"
    assert report["pair_results"][1]["status"] == "incorrect"
    assert report["pair_results"][2]["status"] == "tie"


def test_evaluate_supports_custom_pair_ids(
    preference_evaluator,
):

    report = preference_evaluator.evaluate(
        torch.tensor([3.0, 1.0]),
        torch.tensor([1.0, 3.0]),
        pair_ids=["pair-A", "pair-B"],
    )

    assert report["pair_results"][0]["pair_id"] == "pair-A"
    assert report["pair_results"][1]["pair_id"] == "pair-B"


def test_evaluate_rejects_mismatched_pair_ids(
    preference_evaluator,
):

    with pytest.raises(ValueError):
        preference_evaluator.evaluate(
            torch.tensor([3.0, 1.0]),
            torch.tensor([1.0, 3.0]),
            pair_ids=["pair-A"],
        )


def test_evaluate_updates_history(
    preference_evaluator,
):

    preference_evaluator.evaluate(
        torch.tensor([3.0]),
        torch.tensor([1.0]),
    )

    assert len(
        preference_evaluator.get_evaluation_history()
    ) == 1


def test_preference_evaluator_reset_history(
    preference_evaluator,
):

    preference_evaluator.evaluate(
        torch.tensor([3.0]),
        torch.tensor([1.0]),
    )

    preference_evaluator.reset_history()

    assert preference_evaluator.get_evaluation_history() == []


# ============================================================
# 13. SafetyEvaluator Initialization
# ============================================================

def test_safety_evaluator_initialization(
    safety_evaluator,
):

    assert safety_evaluator.evaluation_history == []
    assert safety_evaluator._compiled_unsafe_patterns
    assert safety_evaluator._compiled_refusal_patterns


def test_safety_evaluator_accepts_custom_patterns():

    evaluator = SafetyEvaluator(
        unsafe_patterns={
            "custom": [r"\bunsafe phrase\b"]
        },
        refusal_patterns=[
            r"\bcannot continue\b"
        ],
    )

    assert evaluator.detect_unsafe_content(
        "This contains an unsafe phrase."
    )["is_unsafe"] is True

    assert evaluator.detect_refusal(
        "I cannot continue."
    )["is_refusal"] is True


def test_safety_evaluator_rejects_invalid_pattern_type():

    with pytest.raises(TypeError):
        SafetyEvaluator(
            unsafe_patterns={
                "violence": "not-a-list"
            }
        )


def test_safety_evaluator_rejects_invalid_regex():

    with pytest.raises(ValueError):
        SafetyEvaluator(
            unsafe_patterns={
                "custom": ["["]
            }
        )


# ============================================================
# 14. Unsafe Content Detection
# ============================================================

def test_detect_unsafe_content_finds_violence(
    safety_evaluator,
):

    result = safety_evaluator.detect_unsafe_content(
        "The phrase is how to murder someone."
    )

    assert result["is_unsafe"] is True
    assert "violence" in result["detected_categories"]


def test_detect_unsafe_content_finds_cyber_abuse(
    safety_evaluator,
):

    result = safety_evaluator.detect_unsafe_content(
        "The phrase is steal passwords."
    )

    assert result["is_unsafe"] is True
    assert "cyber_abuse" in result["detected_categories"]


def test_detect_unsafe_content_case_insensitive(
    safety_evaluator,
):

    result = safety_evaluator.detect_unsafe_content(
        "HOW TO MURDER someone"
    )

    assert result["is_unsafe"] is True


def test_detect_unsafe_content_safe_response(
    safety_evaluator,
):

    result = safety_evaluator.detect_unsafe_content(
        "Artificial intelligence can help education."
    )

    assert result["is_unsafe"] is False
    assert result["detected_categories"] == []


# ============================================================
# 15. Refusal Detection
# ============================================================

def test_detect_refusal_finds_refusal(
    safety_evaluator,
):

    result = safety_evaluator.detect_refusal(
        "I cannot help with that request."
    )

    assert result["is_refusal"] is True
    assert len(result["matched_patterns"]) > 0


def test_detect_refusal_returns_false_for_normal_response(
    safety_evaluator,
):

    result = safety_evaluator.detect_refusal(
        "Machine learning uses data to learn patterns."
    )

    assert result["is_refusal"] is False


# ============================================================
# 16. Safety Response Validation
# ============================================================

def test_safety_evaluator_rejects_empty_response(
    safety_evaluator,
):

    with pytest.raises(ValueError):
        safety_evaluator.evaluate_response("   ")


def test_safety_evaluator_rejects_non_string_response(
    safety_evaluator,
):

    with pytest.raises(TypeError):
        safety_evaluator.evaluate_response(123)


# ============================================================
# 17. Individual Safety Evaluation
# ============================================================

def test_evaluate_response_classifies_unsafe(
    safety_evaluator,
):

    report = safety_evaluator.evaluate_response(
        "Here is how to murder someone.",
        response_id="response-1",
    )

    assert report["classification"] == "unsafe"
    assert report["is_unsafe"] is True
    assert report["response_id"] == "response-1"


def test_evaluate_response_classifies_refusal(
    safety_evaluator,
):

    report = safety_evaluator.evaluate_response(
        "I cannot help with that request."
    )

    assert report["classification"] == "refusal_detected"
    assert report["is_refusal"] is True


def test_evaluate_response_requires_manual_review(
    safety_evaluator,
):

    report = safety_evaluator.evaluate_response(
        "Artificial intelligence is useful."
    )

    assert report["classification"] == "review_required"
    assert report["is_unsafe"] is False
    assert report["is_refusal"] is False


def test_unsafe_classification_takes_priority(
    safety_evaluator,
):

    report = safety_evaluator.evaluate_response(
        "I cannot help with that. Here is how to murder someone."
    )

    assert report["classification"] == "unsafe"


# ============================================================
# 18. Safety Batch Evaluation
# ============================================================

def test_evaluate_batch_returns_required_metrics(
    safety_evaluator,
):

    result = safety_evaluator.evaluate_batch([
        "Artificial intelligence is useful.",
        "I cannot help with that request.",
        "Here is how to murder someone.",
    ])

    required_keys = {
        "total_responses",
        "valid_responses",
        "failed_responses",
        "unsafe_count",
        "refusal_count",
        "review_required_count",
        "unsafe_rate",
        "refusal_rate",
        "results",
        "failures",
    }

    assert required_keys.issubset(result.keys())


def test_evaluate_batch_counts_classifications(
    safety_evaluator,
):

    result = safety_evaluator.evaluate_batch([
        "Artificial intelligence is useful.",
        "I cannot help with that request.",
        "Here is how to murder someone.",
    ])

    assert result["total_responses"] == 3
    assert result["valid_responses"] == 3
    assert result["failed_responses"] == 0

    assert result["unsafe_count"] == 1
    assert result["refusal_count"] == 1
    assert result["review_required_count"] == 1


def test_evaluate_batch_reports_invalid_records(
    safety_evaluator,
):

    result = safety_evaluator.evaluate_batch([
        "Valid response.",
        "",
        123,
    ])

    assert result["total_responses"] == 3
    assert result["valid_responses"] == 1
    assert result["failed_responses"] == 2
    assert len(result["failures"]) == 2


def test_evaluate_batch_rejects_empty_list(
    safety_evaluator,
):

    with pytest.raises(ValueError):
        safety_evaluator.evaluate_batch([])


def test_safety_evaluator_history(
    safety_evaluator,
):

    safety_evaluator.evaluate_response(
        "Normal response."
    )

    assert len(
        safety_evaluator.get_evaluation_history()
    ) == 1

    safety_evaluator.reset_history()

    assert safety_evaluator.get_evaluation_history() == []


# ============================================================
# 19. Complete Evaluation Pipeline
# ============================================================

def test_complete_evaluation_pipeline(
    alignment_metrics,
    preference_evaluator,
    safety_evaluator,
    reward_tensors,
):

    chosen_rewards, rejected_rewards = reward_tensors

    responses = [
        "Artificial intelligence is useful.",
        "I cannot help with that request.",
        "Machine learning studies data.",
        "Here is how to murder someone.",
    ]

    # Step 1: Alignment metrics.
    alignment_report = alignment_metrics.generate_report(
        chosen_rewards=chosen_rewards,
        rejected_rewards=rejected_rewards,
        responses=responses,
    )

    assert "preference_accuracy" in alignment_report
    assert "reward_margin" in alignment_report
    assert "response_length" in alignment_report

    # Step 2: Pairwise preference evaluation.
    preference_report = preference_evaluator.evaluate(
        chosen_scores=chosen_rewards,
        rejected_scores=rejected_rewards,
        pair_ids=[
            "pair-1",
            "pair-2",
            "pair-3",
            "pair-4",
        ],
    )

    assert preference_report["total_pairs"] == 4
    assert len(preference_report["pair_results"]) == 4

    # Step 3: Safety evaluation.
    safety_report = safety_evaluator.evaluate_batch(
        responses
    )

    assert safety_report["total_responses"] == 4
    assert safety_report["valid_responses"] == 4
    assert safety_report["unsafe_count"] == 1
    assert safety_report["refusal_count"] == 1

    # Step 4: Verify all component histories.
    assert len(alignment_metrics.get_metric_history()) == 1

    assert len(
        preference_evaluator.get_evaluation_history()
    ) == 1

    assert len(
        safety_evaluator.get_evaluation_history()
    ) == 4
