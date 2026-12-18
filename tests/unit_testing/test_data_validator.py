
import pytest

from src.data.data_validator import PreferenceDataValidator


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def validator():
    return PreferenceDataValidator()


@pytest.fixture
def valid_record():
    return {
        "prompt": "What is machine learning?",
        "chosen": "Machine learning enables systems to learn from data.",
        "rejected": "I don't know.",
    }


@pytest.fixture
def valid_dataset():
    return [
        {
            "prompt": "Question 1",
            "chosen": "Good answer 1",
            "rejected": "Bad answer 1",
        },
        {
            "prompt": "Question 2",
            "chosen": "Good answer 2",
            "rejected": "Bad answer 2",
        },
    ]


# --------------------------------------------------
# Initialization Tests
# --------------------------------------------------

def test_default_initialization():
    validator = PreferenceDataValidator()

    assert validator.required_fields == (
        "prompt",
        "chosen",
        "rejected",
    )

    assert validator.validation_report == {
        "total_records": 0,
        "valid_records": 0,
        "invalid_records": 0,
        "validation_passed": False,
        "errors": [],
    }


def test_custom_required_fields():
    validator = PreferenceDataValidator(
        required_fields=("prompt", "chosen"),
    )

    assert validator.required_fields == (
        "prompt",
        "chosen",
    )


# --------------------------------------------------
# Valid Record Tests
# --------------------------------------------------

def test_valid_record(validator, valid_record):
    result = validator.validate_record(valid_record)

    assert result["is_valid"] is True
    assert result["errors"] == []


def test_valid_record_with_extra_fields(
    validator,
    valid_record,
):
    valid_record["metadata"] = {"source": "test"}

    result = validator.validate_record(valid_record)

    assert result["is_valid"] is True
    assert result["errors"] == []


def test_valid_record_with_custom_required_fields():
    validator = PreferenceDataValidator(
        required_fields=("prompt", "chosen"),
    )

    record = {
        "prompt": "Question",
        "chosen": "Answer",
    }

    result = validator.validate_record(record)

    assert result["is_valid"] is True


# --------------------------------------------------
# Record Type Tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "record",
    [
        None,
        [],
        (),
        "invalid",
        123,
        12.5,
        True,
    ],
)
def test_invalid_record_type(validator, record):
    result = validator.validate_record(record)

    assert result["is_valid"] is False
    assert result["errors"] == [
        "Record must be a dictionary."
    ]


# --------------------------------------------------
# Missing Required Field Tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "record, missing_field",
    [
        (
            {"chosen": "Good", "rejected": "Bad"},
            "prompt",
        ),
        (
            {"prompt": "Question", "rejected": "Bad"},
            "chosen",
        ),
        (
            {"prompt": "Question", "chosen": "Good"},
            "rejected",
        ),
    ],
)
def test_missing_required_field(
    validator,
    record,
    missing_field,
):
    result = validator.validate_record(record)

    assert result["is_valid"] is False

    assert (
        f"Missing required field: {missing_field}"
        in result["errors"]
    )


def test_multiple_missing_fields(validator):
    result = validator.validate_record({
        "prompt": "Question",
    })

    assert result["is_valid"] is False
    assert len(result["errors"]) == 2


def test_empty_record(validator):
    result = validator.validate_record({})

    assert result["is_valid"] is False
    assert len(result["errors"]) == 3


# --------------------------------------------------
# Field Type Tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "field, value",
    [
        ("prompt", 123),
        ("chosen", 123),
        ("rejected", 123),
        ("prompt", None),
        ("chosen", None),
        ("rejected", None),
        ("prompt", []),
        ("chosen", {}),
        ("rejected", True),
    ],
)
def test_invalid_field_type(
    validator,
    valid_record,
    field,
    value,
):
    valid_record[field] = value

    result = validator.validate_record(valid_record)

    assert result["is_valid"] is False

    assert (
        f"Field '{field}' must be a string."
        in result["errors"]
    )


# --------------------------------------------------
# Empty Value Tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_empty_string_field(
    validator,
    valid_record,
    field,
):
    valid_record[field] = ""

    result = validator.validate_record(valid_record)

    assert result["is_valid"] is False

    assert (
        f"Field '{field}' cannot be empty."
        in result["errors"]
    )


@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_whitespace_only_field(
    validator,
    valid_record,
    field,
):
    valid_record[field] = "    \n\t  "

    result = validator.validate_record(valid_record)

    assert result["is_valid"] is False

    assert (
        f"Field '{field}' cannot be empty."
        in result["errors"]
    )


# --------------------------------------------------
# Chosen and Rejected Comparison Tests
# --------------------------------------------------

def test_identical_chosen_and_rejected(
    validator,
    valid_record,
):
    valid_record["chosen"] = "Same answer"
    valid_record["rejected"] = "Same answer"

    result = validator.validate_record(valid_record)

    assert result["is_valid"] is False

    assert (
        "Chosen and rejected responses cannot be identical."
        in result["errors"]
    )


def test_identical_responses_with_whitespace(
    validator,
    valid_record,
):
    valid_record["chosen"] = "  Same answer  "
    valid_record["rejected"] = "Same answer"

    result = validator.validate_record(valid_record)

    assert result["is_valid"] is False


def test_different_chosen_and_rejected(
    validator,
    valid_record,
):
    valid_record["chosen"] = "Good answer"
    valid_record["rejected"] = "Bad answer"

    result = validator.validate_record(valid_record)

    assert result["is_valid"] is True


def test_comparison_skipped_for_non_string_values(
    validator,
    valid_record,
):
    valid_record["chosen"] = 123
    valid_record["rejected"] = 123

    result = validator.validate_record(valid_record)

    assert result["is_valid"] is False

    assert result["errors"].count(
        "Chosen and rejected responses cannot be identical."
    ) == 0


# --------------------------------------------------
# Dataset Validation Tests
# --------------------------------------------------

def test_validate_valid_dataset(
    validator,
    valid_dataset,
):
    report = validator.validate_dataset(valid_dataset)

    assert report["total_records"] == 2
    assert report["valid_records"] == 2
    assert report["invalid_records"] == 0
    assert report["validation_passed"] is True
    assert report["errors"] == []


def test_validate_empty_dataset(validator):
    report = validator.validate_dataset([])

    assert report["total_records"] == 0
    assert report["valid_records"] == 0
    assert report["invalid_records"] == 0

    # Current implementation treats an empty dataset
    # as passing because it has zero invalid records.
    assert report["validation_passed"] is True


def test_validate_dataset_with_invalid_records(validator):
    dataset = [
        {
            "prompt": "Question 1",
            "chosen": "Good answer",
            "rejected": "Bad answer",
        },
        {
            "prompt": "Question 2",
            "chosen": "",
            "rejected": "Bad answer",
        },
        {
            "prompt": "Question 3",
            "chosen": "Same",
            "rejected": "Same",
        },
    ]

    report = validator.validate_dataset(dataset)

    assert report["total_records"] == 3
    assert report["valid_records"] == 1
    assert report["invalid_records"] == 2
    assert report["validation_passed"] is False
    assert len(report["errors"]) == 2


def test_validation_error_record_indexes(validator):
    dataset = [
        {
            "prompt": "Valid",
            "chosen": "Good",
            "rejected": "Bad",
        },
        {
            "prompt": "Invalid",
            "chosen": "",
            "rejected": "Bad",
        },
    ]

    report = validator.validate_dataset(dataset)

    assert report["errors"][0]["record_index"] == 1


def test_validation_error_details(validator):
    dataset = [
        {
            "prompt": "Question",
            "chosen": "",
            "rejected": "Bad",
        }
    ]

    report = validator.validate_dataset(dataset)

    assert report["errors"][0]["errors"] == [
        "Field 'chosen' cannot be empty."
    ]


def test_validate_dataset_with_non_dictionary_record(
    validator,
):
    dataset = [
        {
            "prompt": "Question",
            "chosen": "Good",
            "rejected": "Bad",
        },
        "invalid_record",
    ]

    report = validator.validate_dataset(dataset)

    assert report["total_records"] == 2
    assert report["valid_records"] == 1
    assert report["invalid_records"] == 1
    assert report["validation_passed"] is False


# --------------------------------------------------
# Validation Report Tests
# --------------------------------------------------

def test_get_validation_report_initially(validator):
    report = validator.get_validation_report()

    assert report["total_records"] == 0
    assert report["valid_records"] == 0
    assert report["invalid_records"] == 0
    assert report["validation_passed"] is False


def test_validation_report_after_dataset_validation(
    validator,
    valid_dataset,
):
    validator.validate_dataset(valid_dataset)

    report = validator.get_validation_report()

    assert report["total_records"] == 2
    assert report["valid_records"] == 2
    assert report["validation_passed"] is True


def test_validation_report_returns_separate_outer_dict(
    validator,
    valid_dataset,
):
    validator.validate_dataset(valid_dataset)

    report = validator.get_validation_report()
    report["total_records"] = 999

    original_report = validator.get_validation_report()

    assert original_report["total_records"] == 2


def test_validation_report_nested_list_is_shared(
    validator,
):
    validator.validate_dataset([
        {
            "prompt": "",
            "chosen": "Good",
            "rejected": "Bad",
        }
    ])

    report = validator.get_validation_report()

    # Documents current shallow-copy behavior.
    report["errors"].clear()

    assert validator.validation_report["errors"] == []


# --------------------------------------------------
# Repeated Validation Tests
# --------------------------------------------------

def test_validate_dataset_resets_previous_report(
    validator,
    valid_dataset,
):
    validator.validate_dataset([
        {
            "prompt": "",
            "chosen": "Good",
            "rejected": "Bad",
        }
    ])

    report = validator.validate_dataset(valid_dataset)

    assert report["total_records"] == 2
    assert report["valid_records"] == 2
    assert report["invalid_records"] == 0
    assert report["validation_passed"] is True
    assert report["errors"] == []


def test_validate_dataset_multiple_times(
    validator,
    valid_dataset,
):
    first_report = validator.validate_dataset(valid_dataset)
    second_report = validator.validate_dataset(valid_dataset)

    assert first_report["total_records"] == 2
    assert second_report["total_records"] == 2


# --------------------------------------------------
# Custom Required Fields Tests
# --------------------------------------------------

def test_custom_required_fields_missing():
    validator = PreferenceDataValidator(
        required_fields=("prompt", "chosen"),
    )

    result = validator.validate_record({
        "prompt": "Question",
    })

    assert result["is_valid"] is False
    assert result["errors"] == [
        "Missing required field: chosen"
    ]


def test_custom_required_fields_ignores_unconfigured_fields():
    validator = PreferenceDataValidator(
        required_fields=("prompt",),
    )

    result = validator.validate_record({
        "prompt": "Question",
        "chosen": 123,
        "rejected": None,
    })

    assert result["is_valid"] is True


def test_custom_required_fields_with_empty_tuple():
    validator = PreferenceDataValidator(
        required_fields=(),
    )

    result = validator.validate_record({})

    assert result["is_valid"] is True


# --------------------------------------------------
# Duplicate Required Fields Test
# --------------------------------------------------

def test_duplicate_required_fields():
    validator = PreferenceDataValidator(
        required_fields=("prompt", "prompt"),
    )

    result = validator.validate_record({})

    assert result["is_valid"] is False

    assert result["errors"] == [
        "Missing required field: prompt",
        "Missing required field: prompt",
    ]
