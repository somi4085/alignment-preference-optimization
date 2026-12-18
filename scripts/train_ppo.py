
import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models.reference_model import ReferenceModel
from src.models.reward_model import RewardModel
from src.rlhf.kl_controller import (
    AdaptiveKLConfig,
    AdaptiveKLController,
    FixedKLController,
)
from src.rlhf.ppo_trainer import PPOTrainer
from src.utils.checkpoint import CheckpointManager
from src.utils.logging import get_project_logger
from src.utils.reproducibility import seed_everything


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "base_model"

DEFAULT_REWARD_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "reward_model"
    / "best_reward_model.pt"
)

DEFAULT_PROMPT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "train.jsonl"
)

DEFAULT_CHECKPOINT_DIR = (
    PROJECT_ROOT / "checkpoints" / "ppo"
)

DEFAULT_ALIGNED_MODEL_DIR = (
    PROJECT_ROOT / "models" / "aligned_model" / "ppo"
)

DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"


def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load optional PPO YAML configuration."""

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
            "PPO configuration must be a YAML dictionary."
        )

    return config


def resolve_path(path: str) -> Path:
    """Resolve a path relative to the project root."""

    result = Path(path)

    if not result.is_absolute():
        result = PROJECT_ROOT / result

    return result.resolve()


def resolve_device(device: str) -> torch.device:
    """Resolve and validate CPU or CUDA device."""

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

        if resolved.index is not None:
            if resolved.index >= torch.cuda.device_count():
                raise ValueError(
                    f"CUDA device {resolved.index} does not exist."
                )

    elif resolved.type != "cpu":
        raise ValueError(
            "Only CPU and CUDA devices are supported."
        )

    return resolved


def validate_config(config: Dict[str, Any]) -> None:
    """Validate PPO training configuration."""

    positive_integer_fields = [
        "batch_size",
        "ppo_epochs",
        "mini_batch_size",
        "max_new_tokens",
    ]

    for field in positive_integer_fields:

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
        "entropy_coefficient",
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
                f"{field} must be a finite non-negative number."
            )

    positive_fields = [
        "learning_rate",
        "clip_range",
        "value_clip_range",
        "gamma",
        "gae_lambda",
        "max_grad_norm",
        "initial_kl_coefficient",
        "target_kl",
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
                f"{field} must be a finite positive number."
            )

    if config["gamma"] > 1:
        raise ValueError("gamma must not exceed 1.")

    if config["gae_lambda"] > 1:
        raise ValueError("gae_lambda must not exceed 1.")

    if not 0 < config["clip_range"] < 1:
        raise ValueError("clip_range must be between 0 and 1.")

    if not 0 < config["value_clip_range"] < 1:
        raise ValueError(
            "value_clip_range must be between 0 and 1."
        )

    if config["kl_controller"] not in {"fixed", "adaptive"}:
        raise ValueError(
            "kl_controller must be 'fixed' or 'adaptive'."
        )

    if (
        config["kl_controller"] == "adaptive"
        and config["target_kl"] <= 0
    ):
        raise ValueError(
            "Adaptive KL target must be positive."
        )


def load_prompts(prompt_file: Path) -> List[str]:
    """Load prompt strings from processed JSONL data."""

    if not prompt_file.is_file():
        raise FileNotFoundError(
            f"Prompt dataset not found: {prompt_file}"
        )

    prompts = []

    with prompt_file.open("r", encoding="utf-8") as file:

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
                raise ValueError(
                    f"Record at line {line_number} must be a dictionary."
                )

            prompt = record.get("prompt")

            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(
                    f"Invalid prompt at line {line_number}."
                )

            prompts.append(prompt.strip())

    if not prompts:
        raise ValueError("No valid prompts found.")

    return prompts


def load_reward_model(
    model_name: str,
    checkpoint_path: Path,
    device: torch.device,
) -> RewardModel:
    """Load the trained Reward Model checkpoint."""

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Reward checkpoint not found: {checkpoint_path}"
        )

    reward_model = RewardModel(
        model_name=model_name,
    )

    reward_model.to(device)

    checkpoint_manager = CheckpointManager(
        checkpoint_dir=str(checkpoint_path.parent)
    )

    checkpoint_manager.load_checkpoint(
        model=reward_model,
        filename=checkpoint_path.name,
        map_location=device,
    )

    reward_model.eval()

    for parameter in reward_model.parameters():
        parameter.requires_grad = False

    return reward_model


def create_kl_controller(
    config: Dict[str, Any],
):
    """Create fixed or adaptive KL controller."""

    if config["kl_controller"] == "fixed":

        return FixedKLController(
            coefficient=config["initial_kl_coefficient"]
        )

    adaptive_config = AdaptiveKLConfig(
        initial_kl_coefficient=config["initial_kl_coefficient"],
        target_kl=config["target_kl"],
        adaptation_horizon=config["adaptation_horizon"],
    )

    return AdaptiveKLController(
        config=adaptive_config
    )


def save_training_report(
    report: Dict[str, Any],
    output_path: Path,
) -> None:
    """Save PPO experiment report."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )


def train_ppo(
    model_dir: Path = DEFAULT_MODEL_DIR,
    reward_checkpoint: Path = DEFAULT_REWARD_CHECKPOINT,
    prompt_file: Path = DEFAULT_PROMPT_FILE,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    aligned_model_dir: Path = DEFAULT_ALIGNED_MODEL_DIR,
    log_dir: Path = DEFAULT_LOG_DIR,
    config: Dict[str, Any] = None,
) -> Dict[str, Any]:

    config = config or {}

    training_config = {
        "batch_size": 2,
        "learning_rate": 1e-5,
        "ppo_epochs": 4,
        "mini_batch_size": 2,
        "max_new_tokens": 32,
        "clip_range": 0.2,
        "value_clip_range": 0.2,
        "value_loss_coefficient": 0.5,
        "entropy_coefficient": 0.0,
        "gamma": 1.0,
        "gae_lambda": 0.95,
        "max_grad_norm": 1.0,
        "seed": 42,
        "device": "auto",
        "kl_controller": "fixed",
        "initial_kl_coefficient": 0.2,
        "target_kl": 6.0,
        "adaptation_horizon": 10000,
        "shuffle": True,
    }

    training_config.update(config)

    validate_config(training_config)

    selected_device = resolve_device(
        training_config["device"]
    )

    logger = get_project_logger(
        name="ppo_training",
        log_dir=str(log_dir),
        log_file="ppo_training.log",
        level="INFO",
    )

    try:
        logger.info("Starting PPO training.")
        logger.info("Device: %s", selected_device)

        # Step 1: Reproducibility.
        reproducibility = seed_everything(
            seed=training_config["seed"],
            deterministic=True,
        )

        logger.info(
            "Reproducibility: %s",
            reproducibility.get_reproducibility_report(),
        )

        # Step 2: Validate model directory.
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"Base model directory not found: {model_dir}"
            )

        # Step 3: Load tokenizer.
        logger.info("Loading tokenizer.")

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True,
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        tokenizer.padding_side = "left"

        # Step 4: Load policy model.
        logger.info("Loading policy model.")

        policy_model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=True,
        )

        policy_model.to(selected_device)
        policy_model.train()

        # Step 5: Load frozen reference model.
        logger.info("Loading reference model.")

        reference_wrapper = ReferenceModel(
            model_name=str(model_dir),
            device=str(selected_device),
        )

        reference_model = reference_wrapper.load_model()

        # Step 6: Load trained Reward Model.
        logger.info("Loading Reward Model.")

        reward_model = load_reward_model(
            model_name=str(model_dir),
            checkpoint_path=reward_checkpoint,
            device=selected_device,
        )

        # Step 7: Load prompts.
        logger.info("Loading PPO prompts.")

        prompts = load_prompts(prompt_file)

        logger.info(
            "Total prompts: %d",
            len(prompts),
        )

        # Step 8: Initialize KL controller.
        kl_controller = create_kl_controller(
            training_config
        )

        logger.info(
            "Initial KL coefficient: %s",
            kl_controller.value(),
        )

        # Step 9: Initialize PPO trainer.
        logger.info("Initializing PPOTrainer.")

        trainer = PPOTrainer(
            policy_model=policy_model,
            reference_model=reference_model,
            reward_model=reward_model,
            tokenizer=tokenizer,
            kl_controller=kl_controller,
            learning_rate=training_config["learning_rate"],
            clip_range=training_config["clip_range"],
            value_clip_range=training_config["value_clip_range"],
            value_loss_coefficient=(
                training_config["value_loss_coefficient"]
            ),
            entropy_coefficient=(
                training_config["entropy_coefficient"]
            ),
            gamma=training_config["gamma"],
            gae_lambda=training_config["gae_lambda"],
            max_grad_norm=training_config["max_grad_norm"],
            max_new_tokens=training_config["max_new_tokens"],
            ppo_epochs=training_config["ppo_epochs"],
            mini_batch_size=training_config["mini_batch_size"],
        )

        # Step 10: Run PPO training.
        logger.info("Starting PPO optimization.")

        training_history = trainer.train(
            prompts=prompts,
            batch_size=training_config["batch_size"],
            shuffle=training_config["shuffle"],
        )

        logger.info(
            "PPO training completed. Metric records: %d",
            len(training_history),
        )

        # Step 11: Save trainer checkpoint.
        checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        trainer_checkpoint = checkpoint_dir / "ppo_trainer.pt"

        trainer.save_checkpoint(
            str(trainer_checkpoint),
            step=len(training_history),
        )

        logger.info(
            "PPO trainer checkpoint saved: %s",
            trainer_checkpoint,
        )

        # Step 12: Save final policy model and tokenizer.
        aligned_model_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        policy_model.save_pretrained(
            aligned_model_dir,
            safe_serialization=True,
        )

        tokenizer.save_pretrained(aligned_model_dir)

        logger.info(
            "Aligned policy saved: %s",
            aligned_model_dir,
        )

        # Step 13: Build experiment report.
        final_report = {
            "algorithm": "PPO",
            "base_model": str(model_dir),
            "reward_checkpoint": str(reward_checkpoint),
            "device": str(selected_device),
            "total_prompts": len(prompts),
            "metric_records": len(training_history),
            "kl_controller": training_config["kl_controller"],
            "final_kl_coefficient": kl_controller.value(),
            "training_config": training_config,
            "training_history": training_history,
            "trainer_checkpoint": str(trainer_checkpoint),
            "aligned_model_dir": str(aligned_model_dir),
        }

        report_path = (
            PROJECT_ROOT
            / "experiments"
            / "ppo"
            / "training_report.json"
        )

        save_training_report(
            final_report,
            report_path,
        )

        logger.info(
            "PPO report saved: %s",
            report_path,
        )

        logger.info("PPO training pipeline completed.")

        return final_report

    finally:
        logger.close()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train a GPT-2 policy using PPO."
    )

    parser.add_argument("--config", type=str, default=None)

    parser.add_argument(
        "--model-dir",
        type=str,
        default=str(DEFAULT_MODEL_DIR),
    )

    parser.add_argument(
        "--reward-checkpoint",
        type=str,
        default=str(DEFAULT_REWARD_CHECKPOINT),
    )

    parser.add_argument(
        "--prompt-file",
        type=str,
        default=str(DEFAULT_PROMPT_FILE),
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
        default=4,
        help="Reserved for future multi-epoch PPO orchestration.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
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
        "--kl-controller",
        choices=["fixed", "adaptive"],
        default="fixed",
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

        # CLI values override YAML values.
        config.update({
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "device": args.device,
            "kl_controller": args.kl_controller,
        })

        report = train_ppo(
            model_dir=resolve_path(args.model_dir),
            reward_checkpoint=resolve_path(
                args.reward_checkpoint
            ),
            prompt_file=resolve_path(args.prompt_file),
            checkpoint_dir=resolve_path(args.checkpoint_dir),
            aligned_model_dir=resolve_path(
                args.aligned_model_dir
            ),
            config=config,
        )

        print(json.dumps(report, indent=4))

        return 0

    except Exception:
        logging.exception("PPO training failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
