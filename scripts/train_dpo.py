
import argparse
import json
import logging
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models.reference_model import ReferenceModel
from src.dpo.dpo_trainer import DPOTrainer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "base_model"

DEFAULT_DATASET = (
    PROJECT_ROOT / "data" / "processed" / "train.jsonl"
)

DEFAULT_CHECKPOINT_DIR = (
    PROJECT_ROOT / "checkpoints" / "dpo"
)

DEFAULT_ALIGNED_MODEL_DIR = (
    PROJECT_ROOT / "models" / "aligned_model" / "dpo"
)

DEFAULT_EXPERIMENT_DIR = (
    PROJECT_ROOT / "experiments" / "dpo"
)

DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"


def resolve_path(path: str) -> Path:
    """Resolve relative paths from the project root."""

    result = Path(path)

    if not result.is_absolute():
        result = PROJECT_ROOT / result

    return result.resolve()


def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load optional YAML configuration."""

    if config_path is None:
        return {}

    path = resolve_path(config_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if not isinstance(config, dict):
        raise ValueError(
            "DPO configuration must be a YAML dictionary."
        )

    return config


def resolve_device(device: str) -> torch.device:
    """Resolve CPU or CUDA device."""

    if device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    try:
        resolved = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(
            f"Invalid device: {device}"
        ) from exc

    if resolved.type == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable."
            )

        if (
            resolved.index is not None
            and resolved.index >= torch.cuda.device_count()
        ):
            raise ValueError(
                f"CUDA device {resolved.index} does not exist."
            )

    elif resolved.type != "cpu":
        raise ValueError(
            "Only CPU and CUDA devices are supported."
        )

    return resolved


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(
        True,
        warn_only=True,
    )

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def validate_config(config: Dict[str, Any]) -> None:
    """Validate DPO training configuration."""

    integer_fields = [
        "epochs",
        "batch_size",
        "max_length",
        "gradient_accumulation_steps",
    ]

    for field in integer_fields:
        value = config[field]

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise ValueError(
                f"{field} must be a positive integer."
            )

    non_negative_fields = [
        "seed",
        "label_smoothing",
    ]

    for field in non_negative_fields:
        value = config[field]

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                f"{field} must be finite and non-negative."
            )

    positive_fields = [
        "beta",
        "learning_rate",
        "max_grad_norm",
    ]

    for field in positive_fields:
        value = config[field]

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                f"{field} must be finite and positive."
            )

    if not 0 <= config["label_smoothing"] < 0.5:
        raise ValueError(
            "label_smoothing must be in the range [0, 0.5)."
        )

    if config["loss_type"] not in {"sigmoid", "ipo"}:
        raise ValueError(
            "loss_type must be 'sigmoid' or 'ipo'."
        )


def load_preference_dataset(
    dataset_path: Path,
) -> List[Dict[str, str]]:
    """Load and validate preference records from JSONL."""

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    records = []
    invalid_records = 0

    with dataset_path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}."
                ) from exc

            if not isinstance(record, dict):
                invalid_records += 1
                continue

            prompt = record.get("prompt")
            chosen = record.get("chosen")
            rejected = record.get("rejected")

            if not all(
                isinstance(value, str) and value.strip()
                for value in (prompt, chosen, rejected)
            ):
                invalid_records += 1
                continue

            if chosen.strip() == rejected.strip():
                invalid_records += 1
                continue

            records.append({
                "prompt": prompt.strip(),
                "chosen": chosen.strip(),
                "rejected": rejected.strip(),
            })

    if not records:
        raise ValueError(
            "Dataset contains no valid preference records."
        )

    logging.info(
        "Loaded %d valid records; skipped %d invalid records.",
        len(records),
        invalid_records,
    )

    return records


def save_training_report(
    report: Dict[str, Any],
    report_path: Path,
) -> None:
    """Save DPO experiment report."""

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )


def train_dpo(
    model_dir: Path = DEFAULT_MODEL_DIR,
    dataset_path: Path = DEFAULT_DATASET,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    aligned_model_dir: Path = DEFAULT_ALIGNED_MODEL_DIR,
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    config: Dict[str, Any] = None,
) -> Dict[str, Any]:

    training_config = {
        "epochs": 3,
        "batch_size": 4,
        "learning_rate": 1e-5,
        "beta": 0.1,
        "max_length": 512,
        "label_smoothing": 0.0,
        "loss_type": "sigmoid",
        "max_grad_norm": 1.0,
        "gradient_accumulation_steps": 1,
        "seed": 42,
        "device": "auto",
        "shuffle": True,
    }

    if config:
        training_config.update(config)

    validate_config(training_config)

    device = resolve_device(
        training_config["device"]
    )

    logger = logging.getLogger("dpo_training")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        logger.addHandler(console_handler)

        log_dir = DEFAULT_LOG_DIR
        log_dir.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(
            log_dir / "dpo_training.log",
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)

        logger.addHandler(file_handler)

    try:
        logger.info("Starting DPO training.")
        logger.info("Selected device: %s", device)

        # Step 1: Reproducibility.
        set_seed(training_config["seed"])

        # Step 2: Validate model directory.
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"Base model directory not found: {model_dir}"
            )

        # Step 3: Load preference dataset.
        logger.info("Loading preference dataset.")

        dataset = load_preference_dataset(
            dataset_path
        )

        logger.info(
            "Total training records: %d",
            len(dataset),
        )

        # Step 4: Load tokenizer.
        logger.info("Loading tokenizer.")

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True,
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Step 5: Load policy model.
        logger.info("Loading policy model.")

        policy_model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=True,
        )

        policy_model.to(device)
        policy_model.train()

        # Step 6: Load frozen reference model.
        logger.info("Loading reference model.")

        reference_wrapper = ReferenceModel(
            model_name=str(model_dir),
            device=str(device),
        )

        reference_wrapper.load_model()

        reference_model = reference_wrapper.get_model()

        if not reference_wrapper.is_frozen():
            raise RuntimeError(
                "Reference model parameters are not frozen."
            )

        # Step 7: Initialize DPO trainer.
        logger.info("Initializing DPOTrainer.")

        trainer = DPOTrainer(
            policy_model=policy_model,
            reference_model=reference_model,
            tokenizer=tokenizer,
            beta=training_config["beta"],
            learning_rate=training_config["learning_rate"],
            max_length=training_config["max_length"],
            label_smoothing=training_config["label_smoothing"],
            loss_type=training_config["loss_type"],
            max_grad_norm=training_config["max_grad_norm"],
            gradient_accumulation_steps=(
                training_config["gradient_accumulation_steps"]
            ),
        )

        # Step 8: DPO training loop.
        training_history = []

        for epoch in range(
            1,
            training_config["epochs"] + 1,
        ):
            logger.info(
                "Starting DPO epoch %d/%d.",
                epoch,
                training_config["epochs"],
            )

            epoch_metrics = trainer.train_epoch(
                dataset=dataset,
                batch_size=training_config["batch_size"],
                shuffle=training_config["shuffle"],
            )

            epoch_record = {
                "epoch": epoch,
                "metrics": epoch_metrics,
            }

            training_history.append(epoch_record)

            logger.info(
                "Epoch %d metrics: %s",
                epoch,
                epoch_metrics,
            )

            # Save a checkpoint after every epoch.
            checkpoint_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            checkpoint_path = (
                checkpoint_dir
                / f"dpo_epoch_{epoch}.pt"
            )

            trainer.save_checkpoint(
                checkpoint_path=str(checkpoint_path),
                epoch=epoch,
            )

            logger.info(
                "Checkpoint saved: %s",
                checkpoint_path,
            )

        # Step 9: Save aligned policy model.
        aligned_model_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        policy_model.save_pretrained(
            aligned_model_dir,
            safe_serialization=True,
        )

        tokenizer.save_pretrained(
            aligned_model_dir
        )

        logger.info(
            "Aligned model saved: %s",
            aligned_model_dir,
        )

        # Step 10: Save experiment report.
        report = {
            "algorithm": "DPO",
            "base_model": str(model_dir),
            "dataset": str(dataset_path),
            "device": str(device),
            "total_records": len(dataset),
            "epochs_completed": len(training_history),
            "training_config": training_config,
            "training_history": training_history,
            "aligned_model_dir": str(aligned_model_dir),
        }

        report_path = (
            experiment_dir / "training_report.json"
        )

        save_training_report(
            report,
            report_path,
        )

        logger.info(
            "Training report saved: %s",
            report_path,
        )

        logger.info("DPO training completed.")

        return report

    finally:
        for handler in logger.handlers[:]:
            handler.flush()
            handler.close()
            logger.removeHandler(handler)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train a language model using Direct Preference Optimization."
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--model-dir",
        type=str,
        default=str(DEFAULT_MODEL_DIR),
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DEFAULT_DATASET),
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(DEFAULT_CHECKPOINT_DIR),
    )

    parser.add_argument(
        "--aligned-model-dir",
        type=str,
        default=str(DEFAULT_ALIGNED_MODEL_DIR),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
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
        "--loss-type",
        choices=["sigmoid", "ipo"],
        default="sigmoid",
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

        # CLI arguments override YAML settings.
        config.update({
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "beta": args.beta,
            "seed": args.seed,
            "device": args.device,
            "loss_type": args.loss_type,
        })

        report = train_dpo(
            model_dir=resolve_path(args.model_dir),
            dataset_path=resolve_path(args.dataset),
            checkpoint_dir=resolve_path(
                args.checkpoint_dir
            ),
            aligned_model_dir=resolve_path(
                args.aligned_model_dir
            ),
            experiment_dir=DEFAULT_EXPERIMENT_DIR,
            config=config,
        )

        print(
            json.dumps(
                report,
                indent=4,
                ensure_ascii=False,
            )
        )

        return 0

    except Exception:
        logging.exception("DPO training failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
