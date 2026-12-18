
import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasets import Dataset, load_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATASET = "HuggingFaceH4/ultrafeedback_binarized"

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def convert_conversation(value: Any) -> str:
    """
    Convert either a string or chat-message list into text.

    Supported:
        "Some text"
        [{"role": "user", "content": "Hello"}]
    """

    if isinstance(value, str):
        return value.strip()

    if not isinstance(value, list):
        raise TypeError(
            "Conversation must be a string or a list of messages."
        )

    formatted_messages = []

    for message in value:

        if not isinstance(message, dict):
            raise TypeError(
                "Every conversation message must be a dictionary."
            )

        role = message.get("role")
        content = message.get("content")

        if not isinstance(role, str) or not role.strip():
            raise ValueError("Message role is missing or invalid.")

        if not isinstance(content, str):
            raise TypeError(
                "Message content must be a string."
            )

        if not content.strip():
            raise ValueError("Message content cannot be empty.")

        formatted_messages.append(
            f"{role.strip()}: {content.strip()}"
        )

    return "\n".join(formatted_messages).strip()


def extract_record(
    record: Dict[str, Any],
) -> Dict[str, str]:
    """
    Extract and normalize prompt, chosen and rejected fields.
    """

    required_fields = {"prompt", "chosen", "rejected"}

    missing_fields = required_fields - record.keys()

    if missing_fields:
        raise ValueError(
            f"Missing fields: {sorted(missing_fields)}"
        )

    prompt = convert_conversation(record["prompt"])
    chosen = convert_conversation(record["chosen"])
    rejected = convert_conversation(record["rejected"])

    normalized_record = {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
    }

    validate_record(normalized_record)

    return normalized_record


def validate_record(record: Dict[str, str]) -> None:
    """
    Validate a normalized preference record.
    """

    for field in ("prompt", "chosen", "rejected"):

        value = record.get(field)

        if not isinstance(value, str):
            raise TypeError(
                f"'{field}' must be a string."
            )

        if not value.strip():
            raise ValueError(
                f"'{field}' cannot be empty."
            )

    if record["chosen"] == record["rejected"]:
        raise ValueError(
            "Chosen and rejected responses cannot be identical."
        )


def process_dataset(
    raw_dataset: Dataset,
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    """
    Normalize and validate all dataset records.

    Returns:
        valid_records
        failed_records
    """

    valid_records = []
    failed_records = []

    for index, record in enumerate(raw_dataset):

        try:
            normalized_record = extract_record(record)

            valid_records.append(normalized_record)

        except (TypeError, ValueError, KeyError) as exc:

            failed_records.append({
                "record_index": index,
                "error": str(exc),
            })

    return valid_records, failed_records


def split_dataset(
    records: List[Dict[str, str]],
    validation_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[Dataset, Dataset]:

    if not 0.0 < validation_ratio < 1.0:
        raise ValueError(
            "Validation ratio must be between 0 and 1."
        )

    if len(records) < 2:
        raise ValueError(
            "At least two valid records are required for splitting."
        )

    random_generator = random.Random(seed)

    shuffled_records = records.copy()
    random_generator.shuffle(shuffled_records)

    validation_count = max(
        1,
        int(len(shuffled_records) * validation_ratio),
    )

    if validation_count >= len(shuffled_records):
        raise ValueError(
            "Validation split leaves no training records."
        )

    validation_records = shuffled_records[:validation_count]
    train_records = shuffled_records[validation_count:]

    train_dataset = Dataset.from_list(train_records)
    validation_dataset = Dataset.from_list(validation_records)

    return train_dataset, validation_dataset


def save_dataset(
    dataset: Dataset,
    output_path: Path,
) -> None:
    """Save dataset in JSON Lines format."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset.to_json(
        str(output_path),
        orient="records",
        lines=True,
        force_ascii=False,
    )


def save_json(
    data: Dict[str, Any],
    output_path: Path,
) -> None:
    """Save metadata or processing reports."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


def prepare_dataset(
    dataset_name: str = DEFAULT_DATASET,
    split: str = "train",
    output_dir: Optional[str] = None,
    validation_ratio: float = 0.1,
    seed: int = 42,
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Download, process, validate, split and save preference data.
    """

    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("Dataset name cannot be empty.")

    if not isinstance(split, str) or not split.strip():
        raise ValueError("Dataset split cannot be empty.")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a non-negative integer.")

    output_path = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_OUTPUT_DIR
    )

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    logging.info("Loading dataset: %s", dataset_name)
    logging.info("Requested split: %s", split)

    raw_dataset = load_dataset(
        dataset_name,
        split=split,
        cache_dir=cache_dir,
    )

    total_records = len(raw_dataset)

    logging.info(
        "Raw dataset loaded. Total records: %d",
        total_records,
    )

    valid_records, failed_records = process_dataset(
        raw_dataset
    )

    logging.info(
        "Valid records: %d",
        len(valid_records),
    )

    logging.info(
        "Failed records: %d",
        len(failed_records),
    )

    if len(valid_records) < 2:
        raise RuntimeError(
            "Not enough valid records to create train/validation splits."
        )

    train_dataset, validation_dataset = split_dataset(
        records=valid_records,
        validation_ratio=validation_ratio,
        seed=seed,
    )

    # Save processed datasets.
    train_path = output_path / "train.jsonl"
    validation_path = output_path / "validation.jsonl"
    failures_path = output_path / "failed_records.json"
    report_path = output_path / "dataset_report.json"

    save_dataset(
        train_dataset,
        train_path,
    )

    save_dataset(
        validation_dataset,
        validation_path,
    )

    save_json(
        {
            "total_failures": len(failed_records),
            "failures": failed_records,
        },
        failures_path,
    )

    report = {
        "dataset_name": dataset_name,
        "source_split": split,
        "total_records": total_records,
        "valid_records": len(valid_records),
        "invalid_records": len(failed_records),
        "train_records": len(train_dataset),
        "validation_records": len(validation_dataset),
        "validation_ratio": validation_ratio,
        "seed": seed,
        "train_file": str(train_path),
        "validation_file": str(validation_path),
        "failure_file": str(failures_path),
    }

    save_json(report, report_path)

    logging.info("Dataset preparation completed.")
    logging.info("Training records: %d", len(train_dataset))
    logging.info("Validation records: %d", len(validation_dataset))
    logging.info("Output directory: %s", output_path)

    return report


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Prepare a preference optimization dataset."
    )

    parser.add_argument(
        "--dataset-name",
        type=str,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--split",
        type=str,
        default="train",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
    )

    return parser.parse_args()


def main() -> int:
    configure_logging()

    args = parse_arguments()

    try:
        report = prepare_dataset(
            dataset_name=args.dataset_name,
            split=args.split,
            output_dir=args.output_dir,
            validation_ratio=args.validation_ratio,
            seed=args.seed,
            cache_dir=args.cache_dir,
        )

        logging.info(
            "Final report: %s",
            report,
        )

        return 0

    except Exception:
        logging.exception(
            "Dataset preparation failed."
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
