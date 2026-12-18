
import pytest

from src.data.preference_processor import PreferenceProcessor


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def processor():
    return PreferenceProcessor()


@pytest.fixture
def valid_record():
    return {
        "prompt": "What is artificial intelligence?",
        "chosen": "AI enables machines to perform intelligent tasks.",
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

def test_initialization(processor):
    assert processor.processed_records == []
    assert processor.failed_records == []


def test_required_fields():
    assert PreferenceProcessor.REQUIRED_FIELDS == (
        "prompt",
        "chosen",
        "rejected",
    )


# --------------------------------------------------
# String Extraction Tests
# --------------------------------------------------

def test_extract_text_from_string():
    result = PreferenceProcessor._extract_text(
        "  Hello World  "
    )

    assert result == "Hello World"


def test_extract_text_from_empty_string():
    result = PreferenceProcessor._extract_text("   ")

    assert result == ""


def test_extract_text_from_string_with_newlines():
    result = PreferenceProcessor._extract_text(
        "  Hello\nWorld  "
    )

    assert result == "Hello\nWorld"


# --------------------------------------------------
# Conversation Extraction Tests
# --------------------------------------------------

def test_extract_text_from_conversation():
    conversation = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]

    result = PreferenceProcessor._extract_text(conversation)

    assert result == (
        "user: Hello\n"
        "assistant: Hi there"
    )


def test_extract_text_from_conversation_with_missing_role():
    conversation = [
        {"content": "Hello"},
    ]

    result = PreferenceProcessor._extract_text(conversation)

    assert result == "unknown: Hello"


def test_extract_text_from_empty_conversation():
    result = PreferenceProcessor._extract_text([])

    assert result == ""


def test_extract_text_from_conversation_with_whitespace():
    conversation = [
        {"role": "user", "content": "  Hello  "},
        {"role": "assistant", "content": "  Hi  "},
    ]

    result = PreferenceProcessor._extract_text(conversation)

    assert result == (
        "user:   Hello  \n"
        "assistant:   Hi"
    )


# --------------------------------------------------
# Invalid Conversation Tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "conversation",
    [
        ["invalid"],
        [123],
        [None],
        [True],
    ],
)
def test_invalid_conversation_message(
    conversation,
):
    with pytest.raises(
        ValueError,
        match="Invalid conversation message",
    ):
        PreferenceProcessor._extract_text(conversation)


@pytest.mark.parametrize(
    "content",
    [
        None,
        123,
        [],
        {},
        True,
    ],
)
def test_invalid_conversation_content(content):
    conversation = [
        {"role": "user", "content": content}
    ]

    with pytest.raises(
        ValueError,
        match="Message content must be a string",
    ):
        PreferenceProcessor._extract_text(conversation)


def test_extract_text_unsupported_type():
    with pytest.raises(
        ValueError,
        match="Expected a string or conversation list",
    ):
        PreferenceProcessor._extract_text(123)


def test_extract_text_from_dictionary():
    with pytest.raises(ValueError):
        PreferenceProcessor._extract_text({
            "role": "user",
            "content": "Hello",
        })


# --------------------------------------------------
# Record Processing Tests
# --------------------------------------------------

def test_process_valid_record(processor, valid_record):
    result = processor.process_record(valid_record)

    assert result == valid_record


def test_process_record_trims_whitespace(processor):
    record = {
        "prompt": "  Question  ",
        "chosen": "  Good answer  ",
        "rejected": "  Bad answer  ",
    }

    result = processor.process_record(record)

    assert result == {
        "prompt": "Question",
        "chosen": "Good answer",
        "rejected": "Bad answer",
    }


def test_process_record_with_conversation_format(processor):
    record = {
        "prompt": [
            {"role": "user", "content": "What is AI?"}
        ],
        "chosen": [
            {"role": "assistant", "content": "AI is a field."}
        ],
        "rejected": [
            {"role": "assistant", "content": "Unknown."}
        ],
    }

    result = processor.process_record(record)

    assert result["prompt"] == "user: What is AI?"
    assert result["chosen"] == "assistant: AI is a field."
    assert result["rejected"] == "assistant: Unknown."


def test_process_record_with_mixed_formats(processor):
    record = {
        "prompt": "Question",
        "chosen": [
            {"role": "assistant", "content": "Good answer"}
        ],
        "rejected": "Bad answer",
    }

    result = processor.process_record(record)

    assert result["prompt"] == "Question"
    assert result["chosen"] == "assistant: Good answer"
    assert result["rejected"] == "Bad answer"


# --------------------------------------------------
# Invalid Record Tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "record",
    [
        None,
        [],
        (),
        "invalid",
        123,
        True,
    ],
)
def test_invalid_record_type(processor, record):
    with pytest.raises(
        ValueError,
        match="Record must be a dictionary",
    ):
        processor.process_record(record)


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
    processor,
    record,
    missing_field,
):
    with pytest.raises(
        ValueError,
        match=f"Missing required field: {missing_field}",
    ):
        processor.process_record(record)


def test_multiple_missing_fields(processor):
    with pytest.raises(ValueError, match="Missing required field"):
        processor.process_record({"prompt": "Question"})


# --------------------------------------------------
# Empty Field Tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_empty_string_field(processor, valid_record, field):
    valid_record[field] = ""

    with pytest.raises(
        ValueError,
        match="Preference fields cannot be empty",
    ):
        processor.process_record(valid_record)


@pytest.mark.parametrize(
    "field",
    ["prompt", "chosen", "rejected"],
)
def test_whitespace_only_field(
    processor,
    valid_record,
    field,
):
    valid_record[field] = "   \n\t "

    with pytest.raises(
        ValueError,
        match="Preference fields cannot be empty",
    ):
        processor.process_record(valid_record)


# --------------------------------------------------
# Chosen and Rejected Comparison Tests
# --------------------------------------------------

def test_identical_chosen_rejected(processor, valid_record):
    valid_record["chosen"] = "Same answer"
    valid_record["rejected"] = "Same answer"

    with pytest.raises(
        ValueError,
        match="Chosen and rejected responses cannot be identical",
    ):
        processor.process_record(valid_record)


def test_identical_responses_after_trimming(
    processor,
    valid_record,
):
    valid_record["chosen"] = "  Same answer "
    valid_record["rejected"] = "Same answer"

    with pytest.raises(
        ValueError,
        match="Chosen and rejected responses cannot be identical",
    ):
        processor.process_record(valid_record)


def test_different_responses(processor, valid_record):
    result = processor.process_record(valid_record)

    assert result["chosen"] != result["rejected"]


# --------------------------------------------------
# Dataset Processing Tests
# --------------------------------------------------

def test_process_valid_dataset(
    processor,
    valid_dataset,
):
    result = processor.process_dataset(valid_dataset)

    assert len(result) == 2
    assert len(processor.processed_records) == 2
    assert len(processor.failed_records) == 0


def test_process_empty_dataset(processor):
    result = processor.process_dataset([])

    assert result == []
    assert processor.processed_records == []
    assert processor.failed_records == []


def test_process_dataset_with_invalid_records(processor):
    dataset = [
        {
            "prompt": "Question 1",
            "chosen": "Good",
            "rejected": "Bad",
        },
        {
            "prompt": "Question 2",
            "chosen": "",
            "rejected": "Bad",
        },
        {
            "prompt": "Question 3",
            "chosen": "Same",
            "rejected": "Same",
        },
    ]

    result = processor.process_dataset(dataset)

    assert len(result) == 1
    assert len(processor.failed_records) == 2


def test_skip_invalid_false(processor):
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
        {
            "prompt": "Never processed",
            "chosen": "Good",
            "rejected": "Bad",
        },
    ]

    with pytest.raises(
        ValueError,
        match="Preference fields cannot be empty",
    ):
        processor.process_dataset(
            dataset,
            skip_invalid=False,
        )

    assert len(processor.processed_records) == 1
    assert len(processor.failed_records) == 1


def test_invalid_record_indexes(processor):
    dataset = [
        {
            "prompt": "Valid",
            "chosen": "Good",
            "rejected": "Bad",
        },
        None,
        {
            "prompt": "Valid",
            "chosen": "Good",
            "rejected": "Bad",
        },
    ]

    processor.process_dataset(dataset)

    assert processor.failed_records[0]["record_index"] == 1


def test_failed_record_error_details(processor):
    dataset = [
        {
            "prompt": "Question",
            "chosen": "",
            "rejected": "Bad",
        }
    ]

    processor.process_dataset(dataset)

    assert processor.failed_records[0]["error"] == (
        "Preference fields cannot be empty."
    )


def test_process_dataset_with_mixed_record_types(processor):
    dataset = [
        {
            "prompt": "Question",
            "chosen": "Good",
            "rejected": "Bad",
        },
        "invalid",
        123,
        None,
    ]

    result = processor.process_dataset(dataset)

    assert len(result) == 1
    assert len(processor.failed_records) == 3


# --------------------------------------------------
# Dataset State Reset Tests
# --------------------------------------------------

def test_process_dataset_resets_previous_state(processor):
    processor.process_dataset([
        {
            "prompt": "",
            "chosen": "Good",
            "rejected": "Bad",
        }
    ])

    assert len(processor.failed_records) == 1

    processor.process_dataset([
        {
            "prompt": "Valid",
            "chosen": "Good",
            "rejected": "Bad",
        }
    ])

    assert len(processor.processed_records) == 1
    assert len(processor.failed_records) == 0


# --------------------------------------------------
# Processed Records Tests
# --------------------------------------------------

def test_get_processed_records(processor, valid_dataset):
    processor.process_dataset(valid_dataset)

    result = processor.get_processed_records()

    assert len(result) == 2
    assert result == processor.processed_records


def test_get_processed_records_returns_separate_list(
    processor,
    valid_dataset,
):
    processor.process_dataset(valid_dataset)

    result = processor.get_processed_records()
    result.clear()

    assert len(processor.processed_records) == 2


# --------------------------------------------------
# Processing Report Tests
# --------------------------------------------------

def test_processing_report_initially(processor):
    report = processor.get_processing_report()

    assert report["total_records"] == 0
    assert report["processed_records"] == 0
    assert report["failed_records"] == 0
    assert report["success_rate"] == 0.0
    assert report["failures"] == []


def test_processing_report_all_success(
    processor,
    valid_dataset,
):
    processor.process_dataset(valid_dataset)

    report = processor.get_processing_report()

    assert report["total_records"] == 2
    assert report["processed_records"] == 2
    assert report["failed_records"] == 0
    assert report["success_rate"] == 100.0


def test_processing_report_partial_success(processor):
    dataset = [
        {
            "prompt": "Valid",
            "chosen": "Good",
            "rejected": "Bad",
        },
        {
            "prompt": "",
            "chosen": "Good",
            "rejected": "Bad",
        },
    ]

    processor.process_dataset(dataset)

    report = processor.get_processing_report()

    assert report["total_records"] == 2
    assert report["processed_records"] == 1
    assert report["failed_records"] == 1
    assert report["success_rate"] == 50.0


def test_processing_report_all_failed(processor):
    dataset = [
        {"prompt": ""},
        None,
    ]

    processor.process_dataset(dataset)

    report = processor.get_processing_report()

    assert report["total_records"] == 2
    assert report["processed_records"] == 0
    assert report["failed_records"] == 2
    assert report["success_rate"] == 0.0


def test_processing_report_failure_details(processor):
    processor.process_dataset([
        {
            "prompt": "",
            "chosen": "Good",
            "rejected": "Bad",
        }
    ])

    report = processor.get_processing_report()

    assert len(report["failures"]) == 1
    assert report["failures"][0]["record_index"] == 0


def test_processing_report_returns_separate_failure_list(
    processor,
):
    processor.process_dataset([
        {
            "prompt": "",
            "chosen": "Good",
            "rejected": "Bad",
        }
    ])

    report = processor.get_processing_report()
    report["failures"].clear()

    assert len(processor.failed_records) == 1


# --------------------------------------------------
# Edge Cases
# --------------------------------------------------

def test_extra_record_fields_are_ignored(processor):
    record = {
        "prompt": "Question",
        "chosen": "Good",
        "rejected": "Bad",
        "metadata": {"source": "test"},
    }

    result = processor.process_record(record)

    assert set(result.keys()) == {
        "prompt",
        "chosen",
        "rejected",
    }


def test_large_text_processing(processor):
    large_text = "A" * 100000

    record = {
        "prompt": large_text,
        "chosen": "Good answer",
        "rejected": "Bad answer",
    }

    result = processor.process_record(record)

    assert len(result["prompt"]) == 100000


def test_unicode_text_processing(processor):
    record = {
        "prompt": "भारत में AI का उपयोग",
        "chosen": "AI कई क्षेत्रों में उपयोगी है।",
        "rejected": "मुझे नहीं पता।",
    }

    result = processor.process_record(record)

    assert result["prompt"] == record["prompt"]
    assert result["chosen"] == record["chosen"]
