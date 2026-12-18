
from typing import Any, Optional

from datasets import DatasetDict, load_dataset


class PreferenceDatasetLoader:
    """
    Loads preference datasets from Hugging Face.
    """

    def __init__(
        self,
        dataset_name: str = "HuggingFaceH4/ultrafeedback_binarized",
        split: str = "train",
        cache_dir: Optional[str] = None,
    ) -> None:

        self.dataset_name = dataset_name
        self.split = split
        self.cache_dir = cache_dir

        self.dataset: Optional[Any] = None

    def load_dataset(self) -> Any:
        """
        Load the configured dataset from Hugging Face.
        Returns a Dataset or DatasetDict.
        """

        if self.dataset is not None:
            return self.dataset

        try:
            self.dataset = load_dataset(
                self.dataset_name,
                split=self.split,
                cache_dir=self.cache_dir,
            )

            return self.dataset

        except Exception as exc:
            raise RuntimeError(
                f"Failed to load dataset: {self.dataset_name}, "
                f"split: {self.split}"
            ) from exc

    def get_split(self, split: Optional[str] = None) -> Any:
        """
        Retrieve a specific dataset split.
        """

        selected_split = split or self.split

        if self.dataset is None:
            self.load_dataset()

        if isinstance(self.dataset, DatasetDict):
            if selected_split not in self.dataset:
                raise ValueError(
                    f"Split '{selected_split}' not found. "
                    f"Available splits: {list(self.dataset.keys())}"
                )

            return self.dataset[selected_split]

        if selected_split != self.split:
            raise ValueError(
                f"Only split '{self.split}' is loaded. "
                "Initialize a separate loader for another split."
            )

        return self.dataset

    def get_dataset_info(self) -> dict:
        """
        Return basic dataset information.
        """

        if self.dataset is None:
            self.load_dataset()

        dataset = self.dataset

        if isinstance(dataset, DatasetDict):
            return {
                "dataset_name": self.dataset_name,
                "splits": {
                    split_name: {
                        "num_rows": len(split_data),
                        "columns": split_data.column_names,
                    }
                    for split_name, split_data in dataset.items()
                },
            }

        return {
            "dataset_name": self.dataset_name,
            "split": self.split,
            "num_rows": len(dataset),
            "columns": dataset.column_names,
        }
