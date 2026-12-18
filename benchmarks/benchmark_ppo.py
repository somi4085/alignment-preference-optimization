
import argparse
import copy
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import psutil
import torch

from src.models.base_model import BaseModel
from src.models.reference_model import ReferenceModel
from src.models.reward_model import RewardModel
from src.rlhf.kl_controller import (
    AdaptiveKLConfig,
    AdaptiveKLController,
    FixedKLController,
)
from src.rlhf.ppo_trainer import PPOTrainer


def set_seed(seed: int) -> None:
    """Set random seeds for repeatable benchmark initialization."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_name: str) -> torch.device:
    """Resolve and validate the requested device."""

    if device_name == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    device = torch.device(device_name)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    return device


def synchronize(device: torch.device) -> None:
    """Synchronize CUDA before measuring execution time."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def get_gpu_memory(device: torch.device) -> Dict[str, Optional[float]]:
    """Return GPU memory measurements in MB."""

    if device.type != "cuda":
        return {
            "allocated_mb": None,
            "reserved_mb": None,
            "peak_allocated_mb": None,
            "peak_reserved_mb": None,
        }

    return {
        "allocated_mb": round(
            torch.cuda.memory_allocated(device) / (1024 ** 2), 2
        ),
        "reserved_mb": round(
            torch.cuda.memory_reserved(device) / (1024 ** 2), 2
        ),
        "peak_allocated_mb": round(
            torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2
        ),
        "peak_reserved_mb": round(
            torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2
        ),
    }


def clone_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Create an independent CPU copy of model weights."""

    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def load_reward_checkpoint(
    reward_model: RewardModel,
    checkpoint_path: Optional[str],
    device: torch.device,
) -> None:
    """Load reward model weights from a supported checkpoint format."""

    if checkpoint_path is None:
        print(
            "WARNING: No reward checkpoint supplied. "
            "The reward head is randomly initialized. "
            "Reward metrics will not represent a trained reward model."
        )
        return

    path = Path(checkpoint_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Reward checkpoint not found: {path}"
        )

    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        # Compatibility with PyTorch versions without weights_only.
        checkpoint = torch.load(
            path,
            map_location=device,
        )

    if not isinstance(checkpoint, dict):
        raise ValueError("Reward checkpoint must contain a dictionary.")

    possible_keys = (
        "reward_model_state_dict",
        "model_state_dict",
        "model",
        "state_dict",
    )

    state_dict = None

    for key in possible_keys:
        candidate = checkpoint.get(key)

        if isinstance(candidate, dict):
            state_dict = candidate
            break

    if state_dict is None:
        # Support a raw model state dictionary.
        if checkpoint and all(
            isinstance(value, torch.Tensor)
            for value in checkpoint.values()
        ):
            state_dict = checkpoint

    if state_dict is None:
        raise ValueError(
            "Could not find reward model weights in checkpoint. "
            "Expected reward_model_state_dict, model_state_dict, "
            "model, state_dict, or a raw state dictionary."
        )

    reward_model.load_state_dict(state_dict, strict=True)

    print(f"Loaded reward checkpoint: {path}")


def load_shared_models(
    model_name: str,
    reward_checkpoint: Optional[str],
    device: torch.device,
):
    """
    Load reference and reward models once.

    These models remain frozen during all PPO experiments.
    """

    reference_wrapper = ReferenceModel(
        model_name=model_name,
        device=str(device),
    )

    reference_model = reference_wrapper.load_model()

    reward_model = RewardModel(
        model_name=model_name,
        freeze_backbone=True,
    )

    reward_model.to(device)

    load_reward_checkpoint(
        reward_model=reward_model,
        checkpoint_path=reward_checkpoint,
        device=device,
    )

    reward_model.eval()

    for parameter in reward_model.parameters():
        parameter.requires_grad = False

    return reference_model, reward_model


def load_fresh_policy(
    model_name: str,
    initial_policy_state: Dict[str, torch.Tensor],
    device: torch.device,
):
    """Load a fresh policy initialized from identical model weights."""

    base_model = BaseModel(
        model_name=model_name,
        device=str(device),
    )

    base_model.load()

    policy_model = base_model.model
    tokenizer = base_model.tokenizer

    policy_model.load_state_dict(
        initial_policy_state,
        strict=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy_model.config.pad_token_id = tokenizer.pad_token_id

    return policy_model, tokenizer


def prepare_prompts(
    batch_size: int,
    prompt_length: int,
) -> List[str]:
    """Create deterministic synthetic prompts."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if prompt_length <= 0:
        raise ValueError("prompt_length must be positive.")

    base_text = (
        "Explain artificial intelligence, machine learning, "
        "neural networks, language models, model training, "
        "data processing, optimization, evaluation, and "
        "responsible AI engineering."
    )

    words = base_text.split()

    prompts = []

    for index in range(batch_size):
        repeated_words = [
            words[(position + index) % len(words)]
            for position in range(prompt_length)
        ]

        prompts.append(" ".join(repeated_words))

    return prompts


def create_kl_controller(args):
    """Create a fresh KL controller for an experiment."""

    if args.kl_controller == "fixed":
        return FixedKLController(
            coefficient=args.initial_kl_coefficient,
        )

    config = AdaptiveKLConfig(
        initial_kl_coefficient=args.initial_kl_coefficient,
        target_kl=args.target_kl,
        adaptation_horizon=args.adaptation_horizon,
    )

    return AdaptiveKLController(config=config)


def percentile_95(values: List[float]) -> float:
    """Calculate P95 using the nearest-rank method."""

    if not values:
        return 0.0

    sorted_values = sorted(values)

    index = max(
        0,
        math.ceil(0.95 * len(sorted_values)) - 1,
    )

    return sorted_values[index]


def create_trainer(
    args,
    device: torch.device,
    initial_policy_state: Dict[str, torch.Tensor],
    initial_value_head_state: Dict[str, torch.Tensor],
    reference_model: torch.nn.Module,
    reward_model: RewardModel,
):
    """Create an independent PPO trainer for one batch-size experiment."""

    set_seed(args.seed)

    policy_model, tokenizer = load_fresh_policy(
        model_name=args.model_name,
        initial_policy_state=initial_policy_state,
        device=device,
    )

    # PPOTrainer uses tokenizer.model_max_length when no explicit
    # max_length is passed to its internal tokenizer calls.
    tokenizer.model_max_length = args.max_length

    policy_model.train()

    kl_controller = create_kl_controller(args)

    trainer = PPOTrainer(
        policy_model=policy_model,
        reference_model=reference_model,
        reward_model=reward_model,
        tokenizer=tokenizer,
        kl_controller=kl_controller,
        learning_rate=args.learning_rate,
        clip_range=args.clip_range,
        value_clip_range=args.value_clip_range,
        value_loss_coefficient=args.value_loss_coefficient,
        entropy_coefficient=args.entropy_coefficient,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        max_grad_norm=args.max_grad_norm,
        max_new_tokens=args.max_new_tokens,
        ppo_epochs=args.ppo_epochs,
        mini_batch_size=args.mini_batch_size,
    )

    trainer.value_head.load_state_dict(
        initial_value_head_state,
        strict=True,
    )

    return trainer


def run_ppo_step(
    trainer: PPOTrainer,
    prompts: List[str],
) -> Dict[str, float]:
    """Run one complete PPO training step."""

    result = trainer.train_step(prompts)

    if not isinstance(result, dict):
        raise TypeError(
            "PPOTrainer.train_step() must return a dictionary."
        )

    return result


def benchmark_batch_size(
    args,
    batch_size: int,
    device: torch.device,
    initial_policy_state: Dict[str, torch.Tensor],
    initial_value_head_state: Dict[str, torch.Tensor],
    reference_model: torch.nn.Module,
    reward_model: RewardModel,
) -> Dict[str, Any]:

    print(f"\nBenchmarking batch size: {batch_size}")

    trainer = create_trainer(
        args=args,
        device=device,
        initial_policy_state=initial_policy_state,
        initial_value_head_state=initial_value_head_state,
        reference_model=reference_model,
        reward_model=reward_model,
    )

    prompts = prepare_prompts(
        batch_size=batch_size,
        prompt_length=args.prompt_length,
    )

    # Warm-up: these steps update model and optimizer state.
    print(f"Warm-up steps: {args.warmup}")

    for _ in range(args.warmup):
        run_ppo_step(trainer, prompts)

    synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    process = psutil.Process()

    # Prime CPU utilization measurement.
    process.cpu_percent(interval=None)

    ram_before = process.memory_info().rss / (1024 ** 2)

    latencies = []
    reward_values = []
    kl_values = []
    policy_losses = []
    value_losses = []
    total_losses = []
    response_lengths = []

    print(f"Measured PPO steps: {args.iterations}")

    for iteration in range(args.iterations):

        synchronize(device)

        start_time = time.perf_counter()

        metrics = run_ppo_step(
            trainer=trainer,
            prompts=prompts,
        )

        synchronize(device)

        elapsed = time.perf_counter() - start_time

        latencies.append(elapsed)

        # Collect metrics using the actual PPOTrainer return keys.
        reward_values.append(float(metrics["mean_reward"]))
        kl_values.append(float(metrics["measured_kl"]))
        policy_losses.append(float(metrics["policy_loss"]))
        value_losses.append(float(metrics["value_loss"]))
        total_losses.append(float(metrics["total_loss"]))
        response_lengths.append(
            float(metrics["mean_response_length"])
        )

        print(
            f"Step {iteration + 1}/{args.iterations} | "
            f"Latency: {elapsed * 1000:.2f} ms | "
            f"Reward: {metrics['mean_reward']:.4f} | "
            f"KL: {metrics['measured_kl']:.4f}"
        )

    ram_after = process.memory_info().rss / (1024 ** 2)
    cpu_percent = process.cpu_percent(interval=None)

    total_time = sum(latencies)
    total_samples = batch_size * args.iterations

    throughput = (
        total_samples / total_time
        if total_time > 0
        else 0.0
    )

    result = {
        "batch_size": batch_size,
        "warmup_steps": args.warmup,
        "measured_steps": args.iterations,
        "total_samples": total_samples,
        "mean_latency_ms": statistics.mean(latencies) * 1000,
        "median_latency_ms": statistics.median(latencies) * 1000,
        "p95_latency_ms": percentile_95(latencies) * 1000,
        "min_latency_ms": min(latencies) * 1000,
        "max_latency_ms": max(latencies) * 1000,
        "throughput_samples_per_second": throughput,
        "mean_reward": statistics.mean(reward_values),
        "mean_measured_kl": statistics.mean(kl_values),
        "mean_policy_loss": statistics.mean(policy_losses),
        "mean_value_loss": statistics.mean(value_losses),
        "mean_total_loss": statistics.mean(total_losses),
        "mean_response_length": statistics.mean(response_lengths),
        "cpu_utilization_percent": cpu_percent,
        "ram_before_mb": ram_before,
        "ram_after_mb": ram_after,
        "ram_delta_mb": ram_after - ram_before,
        "gpu_memory": get_gpu_memory(device),
    }

    # Release experiment-specific model and optimizer references.
    del trainer

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def run_benchmark(args) -> Dict[str, Any]:

    device = get_device(args.device)

    print("=" * 65)
    print("PPO BENCHMARK")
    print("=" * 65)
    print(f"Model: {args.model_name}")
    print(f"Device: {device}")
    print(f"Batch sizes: {args.batch_sizes}")
    print(f"Warm-up steps: {args.warmup}")
    print(f"Measured steps: {args.iterations}")
    print(f"PPO epochs: {args.ppo_epochs}")
    print(f"Mini batch size: {args.mini_batch_size}")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"Prompt length: {args.prompt_length}")
    print(f"Maximum tokenizer length: {args.max_length}")
    print(f"KL controller: {args.kl_controller}")

    set_seed(args.seed)

    # Load initial policy once to capture a common starting point.
    initial_base = BaseModel(
        model_name=args.model_name,
        device=str(device),
    )

    initial_base.load()

    initial_policy_state = clone_state_dict(
        initial_base.model
    )

    hidden_size = getattr(
        initial_base.model.config,
        "hidden_size",
        getattr(initial_base.model.config, "n_embd", None),
    )

    if hidden_size is None:
        raise ValueError("Could not determine policy hidden size.")

    # Create one common initial value-head state.
    from src.rlhf.ppo_trainer import ValueHead

    set_seed(args.seed)

    value_head_template = ValueHead(hidden_size)

    initial_value_head_state = clone_state_dict(
        value_head_template
    )

    del value_head_template
    del initial_base

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # These models are frozen and shared between experiments.
    reference_model, reward_model = load_shared_models(
        model_name=args.model_name,
        reward_checkpoint=args.reward_checkpoint,
        device=device,
    )

    results = []

    for batch_size in args.batch_sizes:

        result = benchmark_batch_size(
            args=args,
            batch_size=batch_size,
            device=device,
            initial_policy_state=initial_policy_state,
            initial_value_head_state=initial_value_head_state,
            reference_model=reference_model,
            reward_model=reward_model,
        )

        results.append(result)

    output = {
        "benchmark": "PPO",
        "model_name": args.model_name,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "reward_checkpoint": args.reward_checkpoint,
        "seed": args.seed,
        "configuration": {
            "warmup_steps": args.warmup,
            "measured_steps": args.iterations,
            "ppo_epochs": args.ppo_epochs,
            "mini_batch_size": args.mini_batch_size,
            "learning_rate": args.learning_rate,
            "max_new_tokens": args.max_new_tokens,
            "prompt_length": args.prompt_length,
            "max_length": args.max_length,
            "kl_controller": args.kl_controller,
            "initial_kl_coefficient": args.initial_kl_coefficient,
            "target_kl": args.target_kl,
        },
        "results": results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\n" + "=" * 65)
    print("PPO BENCHMARK SUMMARY")
    print("=" * 65)

    print(
        f"{'Batch':<10}"
        f"{'Latency(ms)':<16}"
        f"{'P95(ms)':<14}"
        f"{'Samples/sec':<16}"
        f"{'Reward':<12}"
        f"{'KL':<10}"
    )

    for result in results:
        print(
            f"{result['batch_size']:<10}"
            f"{result['mean_latency_ms']:<16.2f}"
            f"{result['p95_latency_ms']:<14.2f}"
            f"{result['throughput_samples_per_second']:<16.2f}"
            f"{result['mean_reward']:<12.4f}"
            f"{result['mean_measured_kl']:<10.4f}"
        )

    print(f"\nResults saved to: {output_path}")

    del reference_model
    del reward_model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return output


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Benchmark PPO training performance."
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="openai-community/gpt2",
    )

    parser.add_argument(
        "--reward-checkpoint",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
    )

    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4],
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--ppo-epochs",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--mini-batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--clip-range",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--value-clip-range",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--value-loss-coefficient",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--entropy-coefficient",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
    )

    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--prompt-length",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--kl-controller",
        choices=["fixed", "adaptive"],
        default="fixed",
    )

    parser.add_argument(
        "--initial-kl-coefficient",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--target-kl",
        type=float,
        default=6.0,
    )

    parser.add_argument(
        "--adaptation-horizon",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output",
        type=str,
        default="benchmarks/results/ppo_benchmark.json",
    )

    args = parser.parse_args()

    if not args.batch_sizes or any(
        size <= 0 for size in args.batch_sizes
    ):
        parser.error("All batch sizes must be positive.")

    if args.warmup < 0:
        parser.error("Warm-up steps cannot be negative.")

    if args.iterations <= 0:
        parser.error("Iterations must be positive.")

    if args.ppo_epochs <= 0 or args.mini_batch_size <= 0:
        parser.error("PPO epochs and mini batch size must be positive.")

    if args.max_new_tokens <= 0:
        parser.error("max-new-tokens must be positive.")

    if args.prompt_length <= 0 or args.max_length <= 0:
        parser.error("Prompt length and max length must be positive.")

    if args.learning_rate <= 0:
        parser.error("Learning rate must be positive.")

    if args.adaptation_horizon <= 0:
        parser.error("Adaptation horizon must be positive.")

    return args


if __name__ == "__main__":
    arguments = parse_arguments()
    run_benchmark(arguments)
