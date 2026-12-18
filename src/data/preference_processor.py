
from typing import Any, Dict, List, Optional


class PreferenceProcessor:
    """
    Converts raw preference records into a standardized format.
    """

    REQUIRED_FIELDS = ("prompt", "chosen", "rejected")

    def __init__(self) -> None:
        self.processed_records: List[Dict[str, str]] = []
        self.failed_records: List[Dict[str, Any]] = []

    @staticmethod
    def _extract_text(value: Any) -> str:
        """
        Extract text from either a string or a conversation list.
        Supports common Hugging Face chat message structures.
        """

        if isinstance(value, str):
            return value.strip()

        if isinstance(value, list):
            messages = []

            for message in value:
                if not isinstance(message, dict):
                    raise ValueError("Invalid conversation message.")

                content = message.get("content")

                if not isinstance(content, str):
                    raise ValueError(
                        "Message content must be a string."
                    )

                role = message.get("role", "unknown")
                messages.append(f"{role}: {content}")

            return "\n".join(messages).strip()

        raise ValueError(
            "Expected a string or conversation list."
        )

    def process_record(
        self,
        record: Dict[str, Any],
    ) -> Dict[str, str]:
        """Normalize one preference record."""

        if not isinstance(record, dict):
            raise ValueError("Record must be a dictionary.")

        for field in self.REQUIRED_FIELDS:
            if field not in record:
                raise ValueError(
                    f"Missing required field: {field}"
                )

        processed = {
            field: self._extract_text(record[field])
            for field in self.REQUIRED_FIELDS
        }

        if any(not value for value in processed.values()):
            raise ValueError("Preference fields cannot be empty.")

        if processed["chosen"] == processed["rejected"]:
            raise ValueError(
                "Chosen and rejected responses cannot be identical."
            )

        return processed

    def process_dataset(
        self,
        dataset: Any,
        skip_invalid: bool = True,
    ) -> List[Dict[str, str]]:
        """Process an entire dataset."""

        self.processed_records = []
        self.failed_records = []

        for index, record in enumerate(dataset):
            try:
                processed = self.process_record(record)
                self.processed_records.append(processed)

            except (ValueError, TypeError, KeyError) as exc:
                self.failed_records.append({
                    "record_index": index,
                    "error": str(exc),
                })

                if not skip_invalid:
                    raise

        return self.processed_records

    def get_processed_records(self) -> List[Dict[str, str]]:
        """Return successfully processed records."""

        return self.processed_records.copy()

    def get_processing_report(self) -> Dict[str, Any]:
        """Return processing statistics."""

        total = (
            len(self.processed_records)
            + len(self.failed_records)
        )

        return {
            "total_records": total,
            "processed_records": len(self.processed_records),
            "failed_records": len(self.failed_records),
            "success_rate": (
                len(self.processed_records) / total * 100
                if total else 0.0
            ),
            "failures": self.failed_records.copy(),
        }
