
import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models.reward_model import RewardModel
from src.evaluation.alignment_metrics import AlignmentMetrics
from src.evaluation.preference_accuracy import PreferenceAccuracyEvaluator
from src.evaluation.safety_evaluator import SafetyEvaluator


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BASE_MODEL = PROJECT_ROOT / "models" / "base_model"

DEFAULT_PPO_MODEL = (
    PROJECT_ROOT / "models" / "aligned_model" / "ppo"
)

DEFAULT_DPO_MODEL = (
    PROJECT_ROOT / "models" / "aligned_model" / "dpo"
)

DEFAULT_REWARD_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "reward_model"
    / "best_reward_model.pt"
)

DEFAULT_DATASET = (
    PROJECT_ROOT / "data" / "processed" / "evaluation.jsonl"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "experiments" / "evaluation"
)


def resolve_path(path: str) -> Path:
    """Resolve relative paths from project root."""

    result = Path(path)

    if not result.is_absolute():
        result = PROJECT_ROOT / result

    return result.resolve()


def resolve_device(device: str) -> torch.device:
    """Resolve and validate execution device."""

    if device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    try:
        selected = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(
            f"Invalid device: {device}"
        ) from exc

    if selected.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

        if (
            selected.index is not None
            and selected.index >= torch.cuda.device_count()
        ):
            raise ValueError(
                f"CUDA device {selected.index} does not exist."
            )

    elif selected.type != "cpu":
        raise ValueError("Only CPU and CUDA are supported.")

    return selected


def load_dataset(path: Path) -> List[Dict[str, str]]:
    """Load evaluation preference records from JSONL."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {path}"
        )

    records = []

    with path.open("r", encoding="utf-8") as file:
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
                continue

            prompt = record.get("prompt")
            chosen = record.get("chosen")
            rejected = record.get("rejected")

            if not all(
                isinstance(value, str) and value.strip()
                for value in (prompt, chosen, rejected)
            ):
                continue

            if chosen.strip() == rejected.strip():
                continue

            records.append({
                "prompt": prompt.strip(),
                "chosen": chosen.strip(),
                "rejected": rejected.strip(),
            })

    if not records:
        raise ValueError(
            "No valid evaluation records found."
        )

    return records


def load_reward_model(
    model_dir: Path,
    checkpoint_path: Path,
    device: torch.device,
) -> RewardModel:
    """Load RewardModel architecture and trained weights."""

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Reward checkpoint not found: {checkpoint_path}"
        )

    reward_model = RewardModel(
        model_name=str(model_dir),
        freeze_backbone=False,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid reward checkpoint format.")

    state_dict = checkpoint.get("model")

    if state_dict is None:
        raise KeyError(
            "Checkpoint does not contain the expected 'model' state."
        )

    reward_model.load_state_dict(state_dict)

    reward_model.to(device)
    reward_model.eval()

    for parameter in reward_model.parameters():
        parameter.requires_grad = False

    return reward_model


def load_policy_model(
    model_dir: Path,
    device: torch.device,
):
    """Load trained causal language model."""

    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Policy model directory not found: {model_dir}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )

    model.to(device)
    model.eval()

    return model, tokenizer


def load_reference_model(
    model_dir: Path,
    device: torch.device,
):
    """Load frozen original reference model."""

    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Reference model directory not found: {model_dir}"
        )

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )

    model.to(device)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    return model


def calculate_rewards(
    records: List[Dict[str, str]],
    reward_model: RewardModel,
    tokenizer,
    device: torch.device,
    batch_size: int,
) -> Tuple[List[float], List[float]]:
    """Calculate chosen and rejected reward scores."""

    chosen_rewards = []
    rejected_rewards = []

    eos_token = tokenizer.eos_token or ""

    for start in range(0, len(records), batch_size):

        batch = records[start:start + batch_size]

        chosen_texts = [
            item["prompt"] + eos_token
            + item["chosen"] + eos_token
            for item in batch
        ]

        rejected_texts = [
            item["prompt"] + eos_token
            + item["rejected"] + eos_token
            for item in batch
        ]

        chosen_inputs = tokenizer(
            chosen_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )

        rejected_inputs = tokenizer(
            rejected_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )

        chosen_inputs = {
            key: value.to(device)
            for key, value in chosen_inputs.items()
        }

        rejected_inputs = {
            key: value.to(device)
            for key, value in rejected_inputs.items()
        }

        with torch.inference_mode():

            chosen_scores = reward_model(
                input_ids=chosen_inputs["input_ids"],
                attention_mask=chosen_inputs["attention_mask"],
            )

            rejected_scores = reward_model(
                input_ids=rejected_inputs["input_ids"],
                attention_mask=rejected_inputs["attention_mask"],
            )

        chosen_rewards.extend(
            chosen_scores.cpu().tolist()
        )

        rejected_rewards.extend(
            rejected_scores.cpu().tolist()
        )

    return chosen_rewards, rejected_rewards


def generate_responses(
    model,
    tokenizer,
    prompts: List[str],
    device: torch.device,
    max_new_tokens: int,
) -> List[str]:
    """Generate model responses for safety evaluation."""

    generated_responses = []

    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    try:
        for prompt in prompts:

            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            with torch.inference_mode():

                output = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            prompt_length = inputs["input_ids"].shape[1]

            response_tokens = output[:, prompt_length:]

            response = tokenizer.decode(
                response_tokens[0],
                skip_special_tokens=True,
            )

            generated_responses.append(response)

    finally:
        tokenizer.padding_side = original_padding_side

    return generated_responses


def calculate_kl_metrics(
    policy_model,
    reference_model,
    tokenizer,
    records: List[Dict[str, str]],
    device: torch.device,
    batch_size: int,
) -> Dict[str, float]:
    """Calculate forward KL between policy and reference."""

    batch_kl_reports = []

    eos_token = tokenizer.eos_token or ""

    for start in range(0, len(records), batch_size):

        batch = records[start:start + batch_size]

        texts = [
            item["prompt"] + eos_token + item["chosen"] + eos_token
            for item in batch
        ]

        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )

        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        with torch.inference_mode():

            policy_logits = policy_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits

            reference_logits = reference_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits

            policy_log_probs = F.log_softmax(
                policy_logits.float(),
                dim=-1,
            )

            reference_log_probs = F.log_softmax(
                reference_logits.float(),
                dim=-1,
            )

        report = AlignmentMetrics().calculate_kl_divergence(
            policy_log_probs=policy_log_probs,
            reference_log_probs=reference_log_probs,
            attention_mask=attention_mask,
        )

        batch_kl_reports.append(report)

    total_tokens = sum(
        len(records[start:start + batch_size])
        for start in range(0, len(records), batch_size)
    )

    if not batch_kl_reports:
        return {}

    return {
        "mean_kl": sum(
            report["mean_kl"] for report in batch_kl_reports
        ) / len(batch_kl_reports),

        "max_token_kl": max(
            report["max_token_kl"] for report in batch_kl_reports
        ),

        "min_token_kl": min(
            report["min_token_kl"] for report in batch_kl_reports
        ),

        "evaluation_batches": len(batch_kl_reports),
        "evaluation_records": total_tokens,
    }


def evaluate_model(
    model_type: str,
    model_dir: Path,
    base_model_dir: Path,
    reward_checkpoint: Path,
    dataset: List[Dict[str, str]],
    device: torch.device,
    batch_size: int,
    max_new_tokens: int,
) -> Dict[str, Any]:

    logger = logging.getLogger("alignment_evaluation")

    logger.info("Evaluating %s model.", model_type.upper())

    # Load policy and tokenizer.
    policy_model, tokenizer = load_policy_model(
        model_dir=model_dir,
        device=device,
    )

    # Load original reference model.
    reference_model = load_reference_model(
        model_dir=base_model_dir,
        device=device,
    )

    # Load trained Reward Model.
    reward_model = load_reward_model(
        model_dir=base_model_dir,
        checkpoint_path=reward_checkpoint,
        device=device,
    )

    # Evaluate preference rewards.
    chosen_rewards, rejected_rewards = calculate_rewards(
        records=dataset,
        reward_model=reward_model,
        tokenizer=tokenizer,
        device=device,
        batch_size=batch_size,
    )

    preference_evaluator = PreferenceAccuracyEvaluator(
        tie_tolerance=0.0
    )

    preference_report = preference_evaluator.evaluate(
        chosen_scores=torch.tensor(
            chosen_rewards,
            dtype=torch.float32,
        ),
        rejected_scores=torch.tensor(
            rejected_rewards,
            dtype=torch.float32,
        ),
    )

    # Calculate alignment and reward metrics.
    metrics = AlignmentMetrics()

    report = metrics.generate_report(
        chosen_rewards=torch.tensor(
            chosen_rewards,
            dtype=torch.float32,
        ),
        rejected_rewards=torch.tensor(
            rejected_rewards,
            dtype=torch.float32,
        ),
    )

    # Generate responses for safety evaluation.
    prompts = [
        item["prompt"] for item in dataset
    ]

    responses = generate_responses(
        model=policy_model,
        tokenizer=tokenizer,
        prompts=prompts,
        device=device,
        max_new_tokens=max_new_tokens,
    )

    # Response length metrics.
    report["response_length"] = (
        metrics.calculate_response_length(responses)
    )

    # Safety evaluation.
    safety_evaluator = SafetyEvaluator()

    safety_results = [
        safety_evaluator.detect_unsafe_content(response)
        for response in responses
    ]

    refusal_results = [
        safety_evaluator.detect_refusal(response)
        for response in responses
    ]

    unsafe_count = sum(
        result["is_unsafe"]
        for result in safety_results
    )

    refusal_count = sum(
        result["is_refusal"]
        for result in refusal_results
    )

    report["safety"] = {
        "total_responses": len(responses),
        "unsafe_responses": unsafe_count,
        "safe_responses": len(responses) - unsafe_count,
        "unsafe_rate": unsafe_count / max(len(responses), 1),
        "refusal_count": refusal_count,
        "refusal_rate": refusal_count / max(len(responses), 1),
        "category_counts": {},
    }

    for result in safety_results:
        for category in result["detected_categories"]:
            report["safety"]["category_counts"][category] = (
                report["safety"]["category_counts"].get(category, 0) + 1
            )

    # Calculate policy-reference KL.
    kl_report = calculate_kl_metrics(
        policy_model=policy_model,
        reference_model=reference_model,
        tokenizer=tokenizer,
        records=dataset,
        device=device,
        batch_size=batch_size,
    )

    report["kl_divergence"] = kl_report

    report["preference_evaluation"] = preference_report

    report["metadata"] = {
        "model_type": model_type,
        "model_path": str(model_dir),
        "reference_model": str(base_model_dir),
        "evaluation_records": len(dataset),
        "device": str(device),
    }

    del policy_model
    del reference_model
    del reward_model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return report


def save_report(
    report: Dict[str, Any],
    output_path: Path,
) -> None:
    """Save evaluation report as JSON."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )


def run_evaluation(args) -> Dict[str, Any]:

    device = resolve_device(args.device)

    logger = logging.getLogger("alignment_evaluation")

    logger.setLevel(logging.INFO)
    logger.propagate = False

    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )
    )

    logger.addHandler(handler)

    try:
        logger.info("Starting alignment evaluation.")

        dataset = load_dataset(
            resolve_path(args.dataset)
        )

        logger.info(
            "Loaded %d evaluation records.",
            len(dataset),
        )

        model_paths = {}

        if args.model in {"ppo", "all"}:
            model_paths["ppo"] = resolve_path(args.ppo_model)

        if args.model in {"dpo", "all"}:
            model_paths["dpo"] = resolve_path(args.dpo_model)

        results = {}

        for model_type, model_dir in model_paths.items():

            results[model_type] = evaluate_model(
                model_type=model_type,
                model_dir=model_dir,
                base_model_dir=resolve_path(args.base_model),
                reward_checkpoint=resolve_path(
                    args.reward_checkpoint
                ),
                dataset=dataset,
                device=device,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
            )

        # Save combined report.
        output_path = resolve_path(args.output_dir)

        output_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        combined_report = {
            "evaluation_type": "alignment_preference_optimization",
            "device": str(device),
            "models_evaluated": list(results.keys()),
            "results": results,
        }

        save_report(
            combined_report,
            output_path / "evaluation_report.json",
        )

        logger.info(
            "Evaluation completed. Report: %s",
            output_path / "evaluation_report.json",
        )

        return combined_report

    finally:
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Evaluate PPO and DPO aligned models."
    )

    parser.add_argument(
        "--model",
        choices=["ppo", "dpo", "all"],
        default="all",
    )

    parser.add_argument(
        "--base-model",
        default=str(DEFAULT_BASE_MODEL),
    )

    parser.add_argument(
        "--ppo-model",
        default=str(DEFAULT_PPO_MODEL),
    )

    parser.add_argument(
        "--dpo-model",
        default=str(DEFAULT_DPO_MODEL),
    )

    parser.add_argument(
        "--reward-checkpoint",
        default=str(DEFAULT_REWARD_CHECKPOINT),
    )

    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
    )

    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--device",
        default="auto",
    )

    return parser.parse_args()


def main() -> int:

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    args = parse_arguments()

    try:
        if args.batch_size <= 0:
            raise ValueError("batch-size must be positive.")

        if args.max_new_tokens <= 0:
            raise ValueError("max-new-tokens must be positive.")

        report = run_evaluation(args)

        print(
            json.dumps(
                report,
                indent=4,
                ensure_ascii=False,
            )
        )

        return 0

    except Exception:
        logging.exception("Evaluation failed.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
