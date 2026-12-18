
import argparse
import json
from pathlib import Path

from datasets import load_dataset


DATASET_NAME = "Anthropic/hh-rlhf"
OUTPUT_PATH = Path("data/preference/preferences.jsonl")


def find_common_prefix(text_a: str, text_b: str) -> str:
    """Find the longest common character prefix."""
    limit = min(len(text_a), len(text_b))
    index = 0

    while index < limit and text_a[index] == text_b[index]:
        index += 1

    return text_a[:index]


def convert_record(record: dict) -> dict | None:
    """Convert one HH-RLHF record into prompt/chosen/rejected format."""

    chosen = record.get("chosen")
    rejected = record.get("rejected")

    if not isinstance(chosen, str) or not isinstance(rejected, str):
        return None

    if not chosen.strip() or not rejected.strip():
        return None

    if chosen == rejected:
        return None

    prompt = find_common_prefix(chosen, rejected)

    # Ensure the common prefix contains an assistant response boundary.
    if "\n\nAssistant:" not in prompt:
        return None

    chosen_response = chosen[len(prompt):]
    rejected_response = rejected[len(prompt):]

    if not chosen_response.strip() or not rejected_response.strip():
        return None

    return {
        "prompt": prompt,
        "chosen": chosen_response,
        "rejected": rejected_response,
    }


def convert_dataset(
    max_records: int | None = 10000,
    output_path: Path = OUTPUT_PATH,
) -> None:

    print(f"Loading dataset: {DATASET_NAME}")

    dataset = load_dataset(
        DATASET_NAME,
        split="train",
    )

    print(f"Total available records: {len(dataset)}")

    if max_records is not None:
        dataset = dataset.select(
            range(min(max_records, len(dataset)))
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    total = 0
    successful = 0
    skipped = 0

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for record in dataset:
            total += 1

            converted = convert_record(record)

            if converted is None:
                skipped += 1
                continue

            file.write(
                json.dumps(
                    converted,
                    ensure_ascii=False,
                ) + "\n"
            )

            successful += 1

            if total % 1000 == 0:
                print(
                    f"Processed: {total} | "
                    f"Successful: {successful} | "
                    f"Skipped: {skipped}"
                )

    print("\nConversion completed!")
    print(f"Total processed: {total}")
    print(f"Successfully converted: {successful}")
    print(f"Skipped: {skipped}")
    print(f"Output file: {output_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert HH-RLHF into preference JSONL format."
    )

    parser.add_argument(
        "--max-records",
        type=int,
        default=10000,
        help="Maximum records to convert. Use 0 for all records.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="Output JSONL file path.",
    )

    args = parser.parse_args()

    max_records = (
        None if args.max_records == 0 else args.max_records
    )

    convert_dataset(
        max_records=max_records,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
