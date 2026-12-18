
import pytest
import torch

from src.evaluation.preference_accuracy import PreferenceAccuracyEvaluator


@pytest.fixture
def evaluator():
    return PreferenceAccuracyEvaluator()


@pytest.fixture
def scores():
    chosen = torch.tensor([0.9, 0.8, 0.3, 0.5])
    rejected = torch.tensor([0.2, 0.8, 0.6, 0.5])
    return chosen, rejected


# ---------------------------------------------------------
# Initialization
# ---------------------------------------------------------

def test_initialization():
    evaluator = PreferenceAccuracyEvaluator()

    assert evaluator.tie_tolerance == 0.0
    assert evaluator.evaluation_history == []


def test_initialization_with_custom_tie_tolerance():
    evaluator = PreferenceAccuracyEvaluator(tie_tolerance=0.05)

    assert evaluator.tie_tolerance == pytest.approx(0.05)


@pytest.mark.parametrize("tolerance", [-0.1, -1.0])
def test_initialization_rejects_negative_tolerance(tolerance):
    with pytest.raises(ValueError, match="cannot be negative"):
        PreferenceAccuracyEvaluator(tie_tolerance=tolerance)


def test_initialization_accepts_zero_tolerance():
    evaluator = PreferenceAccuracyEvaluator(tie_tolerance=0.0)

    assert evaluator.tie_tolerance == 0.0


# ---------------------------------------------------------
# Score validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "chosen",
    [
        [0.9, 0.8],
        (0.9, 0.8),
        None,
        0.9,
    ],
)
def test_compare_pairs_rejects_non_tensor_chosen_scores(evaluator, chosen):
    with pytest.raises(TypeError, match="chosen_scores must be a tensor"):
        evaluator.compare_pairs(chosen, torch.tensor([0.1, 0.2]))


@pytest.mark.parametrize(
    "rejected",
    [
        [0.1, 0.2],
        (0.1, 0.2),
        None,
        0.1,
    ],
)
def test_compare_pairs_rejects_non_tensor_rejected_scores(evaluator, rejected):
    with pytest.raises(TypeError, match="rejected_scores must be a tensor"):
        evaluator.compare_pairs(torch.tensor([0.9, 0.8]), rejected)


def test_compare_pairs_rejects_2d_chosen_scores(evaluator):
    with pytest.raises(ValueError, match="chosen_scores must have shape"):
        evaluator.compare_pairs(
            torch.tensor([[0.9, 0.8]]),
            torch.tensor([0.1, 0.2]),
        )


def test_compare_pairs_rejects_2d_rejected_scores(evaluator):
    with pytest.raises(ValueError, match="rejected_scores must have shape"):
        evaluator.compare_pairs(
            torch.tensor([0.9, 0.8]),
            torch.tensor([[0.1, 0.2]]),
        )


def test_compare_pairs_rejects_shape_mismatch(evaluator):
    with pytest.raises(ValueError, match="matching shapes"):
        evaluator.compare_pairs(
            torch.tensor([0.9, 0.8]),
            torch.tensor([0.1]),
        )


def test_compare_pairs_rejects_empty_tensors(evaluator):
    with pytest.raises(ValueError, match="cannot be empty"):
        evaluator.compare_pairs(torch.tensor([]), torch.tensor([]))


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_compare_pairs_rejects_non_finite_chosen_scores(evaluator, invalid_value):
    with pytest.raises(ValueError, match="Chosen scores contain"):
        evaluator.compare_pairs(
            torch.tensor([0.9, invalid_value]),
            torch.tensor([0.1, 0.2]),
        )


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_compare_pairs_rejects_non_finite_rejected_scores(evaluator, invalid_value):
    with pytest.raises(ValueError, match="Rejected scores contain"):
        evaluator.compare_pairs(
            torch.tensor([0.9, 0.8]),
            torch.tensor([0.1, invalid_value]),
        )


# ---------------------------------------------------------
# Pair comparison
# ---------------------------------------------------------


def test_compare_pairs_basic(evaluator):
    chosen = torch.tensor([0.9, 0.8, 0.3, 0.5])
    rejected = torch.tensor([0.2, 0.8, 0.6, 0.5])

    result = evaluator.compare_pairs(chosen, rejected)

    assert torch.allclose(
        result["differences"],
        torch.tensor([0.7, 0.0, -0.3, 0.0]),
        atol=1e-6,
    )
    assert result["correct_mask"].tolist() == [True, False, False, False]
    assert result["incorrect_mask"].tolist() == [False, False, True, False]
    assert result["tied_mask"].tolist() == [False, True, False, True]


def test_compare_pairs_all_correct(evaluator):
    chosen = torch.tensor([0.9, 0.8, 0.7])
    rejected = torch.tensor([0.1, 0.2, 0.3])

    result = evaluator.compare_pairs(chosen, rejected)

    assert result["correct_mask"].all().item()
    assert not result["incorrect_mask"].any().item()
    assert not result["tied_mask"].any().item()


def test_compare_pairs_all_incorrect(evaluator):
    chosen = torch.tensor([0.1, 0.2, 0.3])
    rejected = torch.tensor([0.9, 0.8, 0.7])

    result = evaluator.compare_pairs(chosen, rejected)

    assert not result["correct_mask"].any().item()
    assert result["incorrect_mask"].all().item()
    assert not result["tied_mask"].any().item()


def test_compare_pairs_all_tied(evaluator):
    chosen = torch.tensor([0.5, 0.5, 0.5])
    rejected = torch.tensor([0.5, 0.5, 0.5])

    result = evaluator.compare_pairs(chosen, rejected)

    assert not result["correct_mask"].any().item()
    assert not result["incorrect_mask"].any().item()
    assert result["tied_mask"].all().item()


def test_compare_pairs_with_positive_tie_tolerance():
    evaluator = PreferenceAccuracyEvaluator(tie_tolerance=0.1)

    chosen = torch.tensor([0.55, 0.65, 0.35])
    rejected = torch.tensor([0.50, 0.50, 0.50])

    result = evaluator.compare_pairs(chosen, rejected)

    assert result["correct_mask"].tolist() == [False, True, False]
    assert result["incorrect_mask"].tolist() == [False, False, True]
    assert result["tied_mask"].tolist() == [True, False, False]


def test_compare_pairs_exact_tolerance_boundary():
    evaluator = PreferenceAccuracyEvaluator(tie_tolerance=0.125)

    chosen = torch.tensor([0.625, 0.375], dtype=torch.float64)
    rejected = torch.tensor([0.5, 0.5], dtype=torch.float64)

    result = evaluator.compare_pairs(chosen, rejected)

    assert result["correct_mask"].tolist() == [False, False]
    assert result["incorrect_mask"].tolist() == [False, False]
    assert result["tied_mask"].tolist() == [True, True]



# ---------------------------------------------------------
# Accuracy
# ---------------------------------------------------------

def test_calculate_accuracy_basic(evaluator, scores):
    chosen, rejected = scores

    result = evaluator.calculate_accuracy(chosen, rejected)

    assert result == pytest.approx(0.5)


def test_calculate_accuracy_all_correct(evaluator):
    result = evaluator.calculate_accuracy(
        torch.tensor([0.9, 0.8, 0.7]),
        torch.tensor([0.1, 0.2, 0.3]),
    )

    assert result == pytest.approx(1.0)


def test_calculate_accuracy_all_incorrect(evaluator):
    result = evaluator.calculate_accuracy(
        torch.tensor([0.1, 0.2, 0.3]),
        torch.tensor([0.9, 0.8, 0.7]),
    )

    assert result == pytest.approx(0.0)


def test_calculate_accuracy_all_ties(evaluator):
    result = evaluator.calculate_accuracy(
        torch.tensor([0.5, 0.5]),
        torch.tensor([0.5, 0.5]),
    )

    assert result == pytest.approx(0.5)


def test_calculate_accuracy_partial_ties(evaluator):
    result = evaluator.calculate_accuracy(
        torch.tensor([0.9, 0.5, 0.2, 0.8]),
        torch.tensor([0.1, 0.5, 0.7, 0.8]),
    )

    assert result == pytest.approx(0.5)


def test_calculate_accuracy_with_tolerance():
    evaluator = PreferenceAccuracyEvaluator(tie_tolerance=0.1)

    result = evaluator.calculate_accuracy(
        torch.tensor([0.55, 0.8, 0.2]),
        torch.tensor([0.50, 0.5, 0.5]),
    )

    assert result == pytest.approx(0.5)


def test_calculate_accuracy_returns_python_float(evaluator, scores):
    chosen, rejected = scores

    result = evaluator.calculate_accuracy(chosen, rejected)

    assert isinstance(result, float)


# ---------------------------------------------------------
# Statistics
# ---------------------------------------------------------

def test_calculate_statistics_basic(evaluator, scores):
    chosen, rejected = scores

    result = evaluator.calculate_statistics(chosen, rejected)

    assert result["total_pairs"] == 4
    assert result["correct_pairs"] == 1
    assert result["incorrect_pairs"] == 1
    assert result["tied_pairs"] == 2

    assert result["accuracy"] == pytest.approx(0.5)
    assert result["accuracy_percentage"] == pytest.approx(50.0)

    assert result["mean_score_margin"] == pytest.approx(0.1)
    assert result["min_score_margin"] == pytest.approx(-0.3)
    assert result["max_score_margin"] == pytest.approx(0.7)

    assert result["correct_ratio"] == pytest.approx(0.25)
    assert result["incorrect_ratio"] == pytest.approx(0.25)
    assert result["tie_ratio"] == pytest.approx(0.5)


def test_calculate_statistics_all_correct(evaluator):
    result = evaluator.calculate_statistics(
        torch.tensor([0.9, 0.8]),
        torch.tensor([0.1, 0.2]),
    )

    assert result["correct_pairs"] == 2
    assert result["incorrect_pairs"] == 0
    assert result["tied_pairs"] == 0
    assert result["accuracy"] == pytest.approx(1.0)


def test_calculate_statistics_all_incorrect(evaluator):
    result = evaluator.calculate_statistics(
        torch.tensor([0.1, 0.2]),
        torch.tensor([0.9, 0.8]),
    )

    assert result["correct_pairs"] == 0
    assert result["incorrect_pairs"] == 2
    assert result["tied_pairs"] == 0
    assert result["accuracy"] == pytest.approx(0.0)


def test_calculate_statistics_all_ties(evaluator):
    result = evaluator.calculate_statistics(
        torch.tensor([0.5, 0.5]),
        torch.tensor([0.5, 0.5]),
    )

    assert result["correct_pairs"] == 0
    assert result["incorrect_pairs"] == 0
    assert result["tied_pairs"] == 2
    assert result["accuracy"] == pytest.approx(0.5)


def test_calculate_statistics_with_tolerance():
    evaluator = PreferenceAccuracyEvaluator(tie_tolerance=0.1)

    result = evaluator.calculate_statistics(
        torch.tensor([0.55, 0.8, 0.2]),
        torch.tensor([0.50, 0.5, 0.5]),
    )

    assert result["correct_pairs"] == 1
    assert result["incorrect_pairs"] == 1
    assert result["tied_pairs"] == 1
    assert result["accuracy"] == pytest.approx(0.5)


def test_calculate_statistics_ratios_sum_to_one(evaluator, scores):
    chosen, rejected = scores

    result = evaluator.calculate_statistics(chosen, rejected)

    total_ratio = (
        result["correct_ratio"]
        + result["incorrect_ratio"]
        + result["tie_ratio"]
    )

    assert total_ratio == pytest.approx(1.0)


def test_calculate_statistics_returns_expected_keys(evaluator, scores):
    chosen, rejected = scores

    result = evaluator.calculate_statistics(chosen, rejected)

    expected_keys = {
        "total_pairs",
        "correct_pairs",
        "incorrect_pairs",
        "tied_pairs",
        "accuracy",
        "accuracy_percentage",
        "mean_score_margin",
        "min_score_margin",
        "max_score_margin",
        "correct_ratio",
        "incorrect_ratio",
        "tie_ratio",
    }

    assert set(result.keys()) == expected_keys


# ---------------------------------------------------------
# Evaluation report
# ---------------------------------------------------------

def test_evaluate_basic(evaluator, scores):
    chosen, rejected = scores

    report = evaluator.evaluate(chosen, rejected)

    assert report["total_pairs"] == 4
    assert report["correct_pairs"] == 1
    assert report["incorrect_pairs"] == 1
    assert report["tied_pairs"] == 2
    assert report["accuracy"] == pytest.approx(0.5)

    assert len(report["pair_results"]) == 4


def test_evaluate_pair_results_statuses(evaluator, scores):
    chosen, rejected = scores

    report = evaluator.evaluate(chosen, rejected)

    statuses = [item["status"] for item in report["pair_results"]]

    assert statuses == ["correct", "tie", "incorrect", "tie"]


def test_evaluate_pair_results_default_ids(evaluator, scores):
    chosen, rejected = scores

    report = evaluator.evaluate(chosen, rejected)

    pair_ids = [item["pair_id"] for item in report["pair_results"]]

    assert pair_ids == [0, 1, 2, 3]


def test_evaluate_with_custom_pair_ids(evaluator, scores):
    chosen, rejected = scores
    pair_ids = ["pair-A", "pair-B", "pair-C", "pair-D"]

    report = evaluator.evaluate(chosen, rejected, pair_ids=pair_ids)

    actual_ids = [item["pair_id"] for item in report["pair_results"]]

    assert actual_ids == pair_ids


def test_evaluate_with_integer_pair_ids(evaluator, scores):
    chosen, rejected = scores
    pair_ids = [100, 200, 300, 400]

    report = evaluator.evaluate(chosen, rejected, pair_ids=pair_ids)

    assert [item["pair_id"] for item in report["pair_results"]] == pair_ids


def test_evaluate_with_tuple_pair_ids(evaluator, scores):
    chosen, rejected = scores
    pair_ids = ("A", "B", "C", "D")

    report = evaluator.evaluate(chosen, rejected, pair_ids=pair_ids)

    assert [item["pair_id"] for item in report["pair_results"]] == list(pair_ids)


def test_evaluate_rejects_pair_id_length_mismatch(evaluator, scores):
    chosen, rejected = scores

    with pytest.raises(ValueError, match="length must match"):
        evaluator.evaluate(chosen, rejected, pair_ids=["A", "B"])


def test_evaluate_pair_result_contains_expected_keys(evaluator, scores):
    chosen, rejected = scores

    report = evaluator.evaluate(chosen, rejected)

    expected_keys = {
        "pair_id",
        "chosen_score",
        "rejected_score",
        "score_margin",
        "status",
    }

    for pair_result in report["pair_results"]:
        assert set(pair_result.keys()) == expected_keys


def test_evaluate_pair_result_values(evaluator):
    report = evaluator.evaluate(torch.tensor([0.9]), torch.tensor([0.2]))

    pair = report["pair_results"][0]

    assert pair["chosen_score"] == pytest.approx(0.9)
    assert pair["rejected_score"] == pytest.approx(0.2)
    assert pair["score_margin"] == pytest.approx(0.7)
    assert pair["status"] == "correct"


def test_evaluate_with_tolerance_classifies_pair():
    evaluator = PreferenceAccuracyEvaluator(tie_tolerance=0.1)

    report = evaluator.evaluate(torch.tensor([0.55]), torch.tensor([0.50]))

    assert report["pair_results"][0]["status"] == "tie"


def test_evaluate_appends_report_to_history(evaluator, scores):
    chosen, rejected = scores

    evaluator.evaluate(chosen, rejected)

    assert len(evaluator.evaluation_history) == 1


def test_evaluate_multiple_reports(evaluator, scores):
    chosen, rejected = scores

    evaluator.evaluate(chosen, rejected)
    evaluator.evaluate(chosen, rejected)

    assert len(evaluator.evaluation_history) == 2


# ---------------------------------------------------------
# Evaluation history
# ---------------------------------------------------------

def test_get_evaluation_history_returns_history(evaluator, scores):
    chosen, rejected = scores

    evaluator.evaluate(chosen, rejected)

    history = evaluator.get_evaluation_history()

    assert len(history) == 1
    assert "pair_results" in history[0]


def test_get_evaluation_history_returns_new_outer_list(evaluator, scores):
    chosen, rejected = scores

    evaluator.evaluate(chosen, rejected)

    history = evaluator.get_evaluation_history()
    history.clear()

    assert len(evaluator.evaluation_history) == 1


def test_get_evaluation_history_nested_data_is_shared(evaluator, scores):
    chosen, rejected = scores

    evaluator.evaluate(chosen, rejected)

    history = evaluator.get_evaluation_history()
    history[0]["pair_results"][0]["status"] = "modified"

    assert evaluator.evaluation_history[0]["pair_results"][0]["status"] == "modified"


def test_reset_history_clears_history(evaluator, scores):
    chosen, rejected = scores

    evaluator.evaluate(chosen, rejected)
    evaluator.evaluate(chosen, rejected)

    evaluator.reset_history()

    assert evaluator.evaluation_history == []
    assert evaluator.get_evaluation_history() == []


def test_reset_history_allows_future_evaluations(evaluator, scores):
    chosen, rejected = scores

    evaluator.evaluate(chosen, rejected)
    evaluator.reset_history()
    evaluator.evaluate(chosen, rejected)

    assert len(evaluator.evaluation_history) == 1


# ---------------------------------------------------------
# Edge cases
# ---------------------------------------------------------

def test_single_pair_evaluation(evaluator):
    report = evaluator.evaluate(torch.tensor([0.9]), torch.tensor([0.1]))

    assert report["total_pairs"] == 1
    assert report["accuracy"] == pytest.approx(1.0)
    assert len(report["pair_results"]) == 1


def test_large_number_of_pairs(evaluator):
    chosen = torch.ones(10000)
    rejected = torch.zeros(10000)

    report = evaluator.evaluate(chosen, rejected)

    assert report["total_pairs"] == 10000
    assert report["correct_pairs"] == 10000
    assert report["accuracy"] == pytest.approx(1.0)


def test_evaluation_with_negative_scores(evaluator):
    chosen = torch.tensor([-0.1, -0.5, -0.2])
    rejected = torch.tensor([-0.9, -0.2, -0.2])

    report = evaluator.evaluate(chosen, rejected)

    assert report["correct_pairs"] == 1
    assert report["incorrect_pairs"] == 1
    assert report["tied_pairs"] == 1
    assert report["accuracy"] == pytest.approx(0.5)


def test_evaluation_with_integer_tensors(evaluator):
    chosen = torch.tensor([5, 8, 3])
    rejected = torch.tensor([2, 9, 3])

    report = evaluator.evaluate(chosen, rejected)

    assert report["correct_pairs"] == 1
    assert report["incorrect_pairs"] == 1
    assert report["tied_pairs"] == 1
    assert report["accuracy"] == pytest.approx(0.5)


def test_evaluation_with_float64_tensors(evaluator):
    chosen = torch.tensor([0.9, 0.8], dtype=torch.float64)
    rejected = torch.tensor([0.1, 0.2], dtype=torch.float64)

    report = evaluator.evaluate(chosen, rejected)

    assert report["accuracy"] == pytest.approx(1.0)


def test_report_scores_are_python_floats(evaluator):
    report = evaluator.evaluate(torch.tensor([0.9]), torch.tensor([0.1]))

    pair = report["pair_results"][0]

    assert isinstance(pair["chosen_score"], float)
    assert isinstance(pair["rejected_score"], float)
    assert isinstance(pair["score_margin"], float)


def test_pair_results_preserve_input_order(evaluator):
    chosen = torch.tensor([0.9, 0.1, 0.8])
    rejected = torch.tensor([0.1, 0.9, 0.2])

    report = evaluator.evaluate(
        chosen,
        rejected,
        pair_ids=["first", "second", "third"],
    )

    assert [item["pair_id"] for item in report["pair_results"]] == [
        "first",
        "second",
        "third",
    ]
