
from typing import Any, Dict, List


class PreferenceDataValidator:
    """
    Validates preference dataset records.

    Expected record format:
    {
        "prompt": "...",
        "chosen": "...",
        "rejected": "..."
    }
    """

    def __init__(
        self,
        required_fields: tuple = ("prompt", "chosen", "rejected"),
    ) -> None:

        self.required_fields = required_fields

        self.validation_report = {
            "total_records": 0,
            "valid_records": 0,
            "invalid_records": 0,
            "validation_passed": False,
            "errors": [],
        }

    def validate_record(
        self,
        record: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Validate a single preference record."""

        errors = []

        if not isinstance(record, dict):
            return {
                "is_valid": False,
                "errors": ["Record must be a dictionary."],
            }

        # Check required fields
        for field in self.required_fields:
            if field not in record:
                errors.append(f"Missing required field: {field}")

        # Validate field types and values
        for field in self.required_fields:

            if field not in record:
                continue

            value = record[field]

            if not isinstance(value, str):
                errors.append(
                    f"Field '{field}' must be a string."
                )
                continue

            if not value.strip():
                errors.append(
                    f"Field '{field}' cannot be empty."
                )

        # Compare chosen and rejected responses
        if (
            "chosen" in record
            and "rejected" in record
            and isinstance(record["chosen"], str)
            and isinstance(record["rejected"], str)
        ):
            if record["chosen"].strip() == record["rejected"].strip():
                errors.append(
                    "Chosen and rejected responses cannot be identical."
                )

        return {
            "is_valid": len(errors) == 0,
            "errors": errors,
        }

    def validate_dataset(self, dataset: Any) -> Dict[str, Any]:
        """Validate all records in a dataset."""

        self.validation_report = {
            "total_records": 0,
            "valid_records": 0,
            "invalid_records": 0,
            "validation_passed": False,
            "errors": [],
        }

        for index, record in enumerate(dataset):

            result = self.validate_record(record)

            self.validation_report["total_records"] += 1

            if result["is_valid"]:
                self.validation_report["valid_records"] += 1

            else:
                self.validation_report["invalid_records"] += 1

                self.validation_report["errors"].append({
                    "record_index": index,
                    "errors": result["errors"],
                })

        self.validation_report["validation_passed"] = (
            self.validation_report["invalid_records"] == 0
        )

        return self.get_validation_report()

    def get_validation_report(self) -> Dict[str, Any]:
        """Return validation summary."""

        return self.validation_report.copy()
