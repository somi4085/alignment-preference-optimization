
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml
from transformers import AutoTokenizer

from src.models.reward_model import RewardModel
from src.reward.reward_trainer import RewardModelTrainer
from src.reward.reward_evaluator import RewardModelEvaluator
from src.utils.checkpoint import CheckpointManager
from src.utils.logging import get_project_logger
from src.utils.reproducibility import seed_everything


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL_NAME = "openai-community/gpt2"

DEFAULT_TRAIN_FILE = (
    PROJECT_ROOT / "data" / "processed" / "train.jsonl"
)

DEFAULT_VALIDATION_FILE = (
    PROJECT_ROOT / "data" / "processed" / "validation.jsonl"
)

DEFAULT_CHECKPOINT_DIR = (
    PROJECT_ROOT / "checkpoints" / "reward_model"
)

DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"


def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load optional YAML training configuration."""

    if config_path is None:
        return {}

    path = Path(config_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if not isinstance(config, dict):
        raise ValueError(
            "Training configuration must be a YAML dictionary."
        )

    return config


def load_preference_data(
    file_path: Path,
) -> List[Dict[str, str]]:
    """Load processed preference records from JSONL."""

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    records = []

    with file_path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number} "
                    f"in {file_path}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Record at line {line_number} must be a dictionary."
                )

            for field in ("prompt", "chosen", "rejected"):

                if (
                    field not in record
                    or not isinstance(record[field], str)
                    or not record[field].strip()
                ):
                    raise ValueError(
                        f"Invalid '{field}' at line {line_number}."
                    )

            if record["chosen"] == record["rejected"]:
                raise ValueError(
                    f"Chosen and rejected are identical "
                    f"at line {line_number}."
                )

            records.append({
                "prompt": record["prompt"],
                "chosen": record["chosen"],
                "rejected": record["rejected"],
            })

    if not records:
        raise ValueError(
            f"No valid records found in {file_path}."
        )

    return records


def resolve_device(device: str) -> torch.device:
    """Resolve CPU or CUDA device."""

    if device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    resolved = torch.device(device)

    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but unavailable."
        )

    return resolved


def validate_training_config(config: Dict[str, Any]) -> None:
    """Validate basic training configuration."""

    epochs = config["epochs"]
    learning_rate = config["learning_rate"]
    seed = config["seed"]

    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs must be a positive integer.")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")


def train_reward_model(
    model_name: str = DEFAULT_MODEL_NAME,
    train_file: Path = DEFAULT_TRAIN_FILE,
    validation_file: Path = DEFAULT_VALIDATION_FILE,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    log_dir: Path = DEFAULT_LOG_DIR,
    epochs: int = 3,
    learning_rate: float = 1e-5,
    seed: int = 42,
    device: str = "auto",
    freeze_backbone: bool = False,
) -> Dict[str, Any]:

    config = {
        "epochs": epochs,
        "learning_rate": learning_rate,
        "seed": seed,
    }

    validate_training_config(config)

    selected_device = resolve_device(device)

    logger = get_project_logger(
        name="reward_model_training",
        log_dir=str(log_dir),
        log_file="reward_model_training.log",
        level="INFO",
    )

    try:
        logger.info("Starting Reward Model training.")
        logger.info("Model: %s", model_name)
        logger.info("Device: %s", selected_device)

        # Step 1: Set random seeds.
        reproducibility = seed_everything(
            seed=seed,
            deterministic=True,
        )

        logger.info(
            "Reproducibility configuration: %s",
            reproducibility.get_reproducibility_report(),
        )

        # Step 2: Load datasets.
        logger.info("Loading training dataset.")

        train_records = load_preference_data(train_file)

        logger.info(
            "Training records: %d",
            len(train_records),
        )

        logger.info("Loading validation dataset.")

        validation_records = load_preference_data(
            validation_file
        )

        logger.info(
            "Validation records: %d",
            len(validation_records),
        )

        # Step 3: Load tokenizer.
        logger.info("Loading tokenizer.")

        tokenizer = AutoTokenizer.from_pretrained(model_name)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Step 4: Initialize reward model.
        logger.info("Initializing Reward Model.")

        reward_model = RewardModel(
            model_name=model_name,
            freeze_backbone=freeze_backbone,
        )

        reward_model.to(selected_device)

        # Step 5: Initialize trainer.
        logger.info("Initializing Reward Model Trainer.")

        trainer = RewardModelTrainer(
            reward_model,
            tokenizer,
            learning_rate=learning_rate,
        )

        # Step 6: Initialize evaluator.
        evaluator = RewardModelEvaluator(
            reward_model,
            tokenizer,
        )

        # Step 7: Initialize checkpoint manager.
        checkpoint_manager = CheckpointManager(
            checkpoint_dir=str(checkpoint_dir)
        )

        best_accuracy = float("-inf")
        history = []

        # Step 8: Training loop.
        for epoch in range(epochs):

            logger.info(
                "Starting epoch %d/%d",
                epoch + 1,
                epochs,
            )

            reward_model.train()

            train_metrics = trainer.train_epoch(
                train_records
            )

            logger.info(
                "Training metrics: %s",
                train_metrics,
            )

            # Step 9: Validation.
            reward_model.eval()

            with torch.no_grad():
                validation_metrics = evaluator.evaluate(
                    validation_records
                )

            logger.info(
                "Validation metrics: %s",
                validation_metrics,
            )

            # Step 10: Extract validation accuracy.
            accuracy = validation_metrics.get(
                "preference_accuracy",
                validation_metrics.get("accuracy"),
            )

            if accuracy is None:
                raise KeyError(
                    "Evaluator report does not contain "
                    "'preference_accuracy' or 'accuracy'."
                )

            if not isinstance(accuracy, (int, float)):
                raise TypeError(
                    "Validation accuracy must be numeric."
                )

            if not torch.isfinite(
                torch.tensor(float(accuracy))
            ).item():
                raise ValueError(
                    "Validation accuracy must be finite."
                )

            epoch_report = {
                "epoch": epoch + 1,
                "train_metrics": train_metrics,
                "validation_metrics": validation_metrics,
            }

            history.append(epoch_report)

            # Step 11: Save best checkpoint.
            is_best = checkpoint_manager.save_best_checkpoint(
                model=reward_model,
                metric_value=float(accuracy),
                filename="best_reward_model.pt",
                mode="max",
                epoch=epoch + 1,
                global_step=(epoch + 1),
                metrics={
                    "validation_accuracy": float(accuracy),
                },
            )

            if is_best:
                best_accuracy = float(accuracy)

                logger.info(
                    "New best checkpoint saved. Accuracy: %.4f",
                    best_accuracy,
                )

            # Step 12: Save latest checkpoint.
            checkpoint_manager.save_checkpoint(
                model=reward_model,
                filename="latest_reward_model.pt",
                epoch=epoch + 1,
                global_step=(epoch + 1),
                metrics={
                    "validation_accuracy": float(accuracy),
                },
            )

        # Step 13: Generate final report.
        final_report = {
            "model_name": model_name,
            "device": str(selected_device),
            "epochs_completed": epochs,
            "training_records": len(train_records),
            "validation_records": len(validation_records),
            "best_validation_accuracy": best_accuracy,
            "history": history,
            "best_checkpoint": str(
                checkpoint_dir / "best_reward_model.pt"
            ),
        }

        report_path = (
            PROJECT_ROOT
            / "experiments"
            / "reward_model"
            / "training_report.json"
        )

        report_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with report_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                final_report,
                file,
                indent=4,
                ensure_ascii=False,
            )

        logger.info(
            "Reward Model training completed successfully."
        )

        logger.info(
            "Final report saved: %s",
            report_path,
        )

        return final_report

    finally:
        logger.close()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train a preference Reward Model."
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
    )

    parser.add_argument(
        "--train-file",
        type=str,
        default=str(DEFAULT_TRAIN_FILE),
    )

    parser.add_argument(
        "--validation-file",
        type=str,
        default=str(DEFAULT_VALIDATION_FILE),
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(DEFAULT_CHECKPOINT_DIR),
    )

    parser.add_argument(
        "--log-dir",
        type=str,
        default=str(DEFAULT_LOG_DIR),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
    )

    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
    )

    return parser.parse_args()


def main() -> int:

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    args = parse_arguments()

    try:
        config = load_config(args.config)

        report = train_reward_model(
            model_name=config.get("model_name", args.model_name),
            train_file=Path(
                config.get("train_file", args.train_file)
            ),
            validation_file=Path(
                config.get("validation_file", args.validation_file)
            ),
            checkpoint_dir=Path(
                config.get("checkpoint_dir", args.checkpoint_dir)
            ),
            log_dir=Path(
                config.get("log_dir", args.log_dir)
            ),
            epochs=config.get("epochs", args.epochs),
            learning_rate=config.get(
                "learning_rate",
                args.learning_rate,
            ),
            seed=config.get("seed", args.seed),
            device=config.get("device", args.device),
            freeze_backbone=config.get(
                "freeze_backbone",
                args.freeze_backbone,
            ),
        )

        print(json.dumps(report, indent=4))

        return 0

    except Exception:
        logging.exception(
            "Reward Model training failed."
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
