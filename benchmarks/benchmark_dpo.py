
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import statistics
import time

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import torch

from src.models.base_model import BaseModel
from src.models.reference_model import ReferenceModel
from src.dpo.dpo_trainer import DPOTrainer


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_device() -> torch.device:
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clone_state_dict(
    model: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def get_gpu_memory(
    device: torch.device,
) -> dict[str, float | None]:

    if device.type != "cuda":
        return {
            "allocated_mb": None,
            "reserved_mb": None,
            "peak_allocated_mb": None,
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
    }


def load_preference_data(
    dataset_path: str,
) -> list[dict[str, str]]:

    path = Path(dataset_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(
            f"Preference dataset not found: {path}"
        )

    samples = []

    with path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Record at line {line_number} must be a dictionary."
                )

            required_fields = (
                "prompt",
                "chosen",
                "rejected",
            )

            missing = [
                field
                for field in required_fields
                if field not in record
            ]

            if missing:
                raise ValueError(
                    f"Missing fields at line {line_number}: {missing}"
                )

            for field in required_fields:
                if not isinstance(record[field], str):
                    raise TypeError(
                        f"Field '{field}' must be a string "
                        f"at line {line_number}."
                    )

                if not record[field].strip():
                    raise ValueError(
                        f"Field '{field}' cannot be empty "
                        f"at line {line_number}."
                    )

            if (
                record["chosen"].strip()
                == record["rejected"].strip()
            ):
                raise ValueError(
                    f"Chosen and rejected are identical "
                    f"at line {line_number}."
                )

            samples.append({
                field: record[field]
                for field in required_fields
            })

    if not samples:
        raise ValueError("Preference dataset is empty.")

    return samples


def load_reference_model(
    model_name: str,
    device: torch.device,
) -> torch.nn.Module:

    wrapper = ReferenceModel(
        model_name=model_name,
        device=str(device),
    )

    return wrapper.load_model()


def load_initial_policy(
    model_name: str,
    device: torch.device,
    seed: int,
) -> tuple[torch.nn.Module, Any, dict[str, torch.Tensor]]:

    set_seed(seed)

    wrapper = BaseModel(
        model_name=model_name,
        device=str(device),
    )

    wrapper.load()

    policy = wrapper.model
    tokenizer = wrapper.tokenizer

    if policy is None or tokenizer is None:
        raise RuntimeError(
            "Failed to load policy model or tokenizer."
        )

    if tokenizer.pad_token_id is None:
        raise ValueError(
            "Tokenizer must have a valid pad token."
        )

    policy.config.pad_token_id = tokenizer.pad_token_id

    initial_state = clone_state_dict(policy)

    return policy, tokenizer, initial_state


def create_fresh_policy(
    model_name: str,
    device: torch.device,
    seed: int,
    initial_state: dict[str, torch.Tensor],
) -> tuple[torch.nn.Module, Any]:

    set_seed(seed)

    wrapper = BaseModel(
        model_name=model_name,
        device=str(device),
    )

    wrapper.load()

    policy = wrapper.model
    tokenizer = wrapper.tokenizer

    if policy is None or tokenizer is None:
        raise RuntimeError(
            "Failed to initialize fresh policy."
        )

    policy.load_state_dict(initial_state)

    policy.config.pad_token_id = tokenizer.pad_token_id
    policy.train()

    return policy, tokenizer


def percentile_95(values: list[float]) -> float:

    if not values:
        raise ValueError("Cannot calculate percentile of empty values.")

    ordered = sorted(values)

    position = (len(ordered) - 1) * 0.95

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    weight = position - lower

    return (
        ordered[lower] * (1 - weight)
        + ordered[upper] * weight
    )


def run_training_step(
    trainer: DPOTrainer,
    records: list[dict[str, str]],
) -> dict[str, float]:

    return trainer.train_step(records)


def benchmark_batch_size(
    trainer: DPOTrainer,
    dataset: list[dict[str, str]],
    device: torch.device,
    batch_size: int,
    warmup_iterations: int,
    benchmark_iterations: int,
) -> dict[str, Any]:

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if len(dataset) < batch_size:
        raise ValueError(
            f"Dataset has {len(dataset)} samples, "
            f"but batch size is {batch_size}."
        )

    if benchmark_iterations <= 0:
        raise ValueError("iterations must be positive.")

    # Warm-up: updates are intentionally excluded from measurements.
    for iteration in range(warmup_iterations):

        start = (
            iteration * batch_size
        ) % (len(dataset) - batch_size + 1)

        batch = dataset[start:start + batch_size]

        run_training_step(trainer, batch)

    synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    process = psutil.Process()

    ram_before = (
        process.memory_info().rss / (1024 ** 2)
    )

    process.cpu_percent(interval=None)

    latencies: list[float] = []

    metric_values = {
        "loss": [],
        "preference_accuracy": [],
        "mean_chosen_reward": [],
        "mean_rejected_reward": [],
        "mean_reward_margin": [],
        "gradient_norm": [],
    }

    processed_samples = 0

    for iteration in range(benchmark_iterations):

        start = (
            iteration * batch_size
        ) % (len(dataset) - batch_size + 1)

        batch = dataset[start:start + batch_size]

        synchronize(device)

        iteration_start = time.perf_counter()

        metrics = run_training_step(
            trainer,
            batch,
        )

        synchronize(device)

        iteration_end = time.perf_counter()

        latencies.append(
            (iteration_end - iteration_start) * 1000
        )

        processed_samples += len(batch)

        for key in metric_values:

            value = metrics.get(key)

            if value is not None:
                metric_values[key].append(float(value))

    cpu_usage = process.cpu_percent(interval=None)

    ram_after = (
        process.memory_info().rss / (1024 ** 2)
    )

    total_time = sum(latencies) / 1000

    throughput = (
        processed_samples / total_time
        if total_time > 0
        else 0.0
    )

    metric_summary = {}

    for key, values in metric_values.items():

        metric_summary[key] = {
            "mean": (
                round(statistics.mean(values), 6)
                if values else None
            ),
            "observations": len(values),
        }

    return {
        "batch_size": batch_size,
        "warmup_iterations": warmup_iterations,
        "benchmark_iterations": benchmark_iterations,
        "processed_samples": processed_samples,
        "optimizer_steps": trainer.optimizer_steps,
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 3),
            "median": round(statistics.median(latencies), 3),
            "min": round(min(latencies), 3),
            "max": round(max(latencies), 3),
            "p95": round(percentile_95(latencies), 3),
        },
        "throughput_samples_per_second": round(
            throughput, 3
        ),
        "metrics": metric_summary,
        "cpu_usage_percent": round(cpu_usage, 2),
        "ram": {
            "before_mb": round(ram_before, 2),
            "after_mb": round(ram_after, 2),
            "delta_mb": round(
                ram_after - ram_before, 2
            ),
        },
        "gpu_memory": get_gpu_memory(device),
    }


def run_benchmark(
    args: argparse.Namespace,
) -> dict[str, Any]:

    if args.warmup < 0:
        raise ValueError("warmup cannot be negative.")

    if args.iterations <= 0:
        raise ValueError("iterations must be positive.")

    if not args.batch_sizes:
        raise ValueError("At least one batch size is required.")

    if any(size <= 0 for size in args.batch_sizes):
        raise ValueError("All batch sizes must be positive.")

    device = get_device()

    print(f"Selected device: {device}")

    print("\nLoading preference dataset...")

    dataset = load_preference_data(args.dataset)

    print(f"Loaded {len(dataset)} preference samples.")

    if max(args.batch_sizes) > len(dataset):
        raise ValueError(
            "Maximum batch size cannot exceed dataset size."
        )

    print("\nLoading initial policy model...")

    initial_policy, _, initial_state = load_initial_policy(
        model_name=args.model_name,
        device=device,
        seed=args.seed,
    )

    hidden_size = initial_policy.config.hidden_size

    print("\nLoading frozen reference model...")

    reference_model = load_reference_model(
        model_name=args.model_name,
        device=device,
    )

    del initial_policy
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    results = []

    for batch_size in args.batch_sizes:

        print(
            f"\nBenchmarking DPO batch size: {batch_size}"
        )

        # Each experiment starts from identical policy weights.
        policy, tokenizer = create_fresh_policy(
            model_name=args.model_name,
            device=device,
            seed=args.seed,
            initial_state=initial_state,
        )

        trainer = DPOTrainer(
            policy_model=policy,
            reference_model=reference_model,
            tokenizer=tokenizer,
            beta=args.beta,
            learning_rate=args.learning_rate,
            max_length=args.max_length,
            gradient_accumulation_steps=1,
        )

        result = benchmark_batch_size(
            trainer=trainer,
            dataset=dataset,
            device=device,
            batch_size=batch_size,
            warmup_iterations=args.warmup,
            benchmark_iterations=args.iterations,
        )

        results.append(result)

        print(
            f"Latency: {result['latency_ms']['mean']} ms | "
            f"Throughput: "
            f"{result['throughput_samples_per_second']} samples/sec | "
            f"Loss: "
            f"{result['metrics']['loss']['mean']}"
        )

        del trainer
        del policy
        del tokenizer

        gc.collect()

        if device.type == "cuda":
            torch.cuda.empty_cache()

    del reference_model
    gc.collect()

    report = {
        "benchmark": "dpo_training",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model_name,
        "dataset": args.dataset,
        "device": str(device),
        "torch_version": torch.__version__,
        "configuration": {
            "batch_sizes": args.batch_sizes,
            "warmup_iterations": args.warmup,
            "benchmark_iterations": args.iterations,
            "beta": args.beta,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "gradient_accumulation_steps": 1,
            "seed": args.seed,
        },
        "results": results,
    }

    output_path = Path(args.output)

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("DPO BENCHMARK SUMMARY")
    print("=" * 65)

    print(
        f"{'Batch':<10}"
        f"{'Latency(ms)':<16}"
        f"{'P95(ms)':<14}"
        f"{'Samples/sec':<16}"
        f"{'Loss':<12}"
    )

    for item in results:

        print(
            f"{item['batch_size']:<10}"
            f"{item['latency_ms']['mean']:<16}"
            f"{item['latency_ms']['p95']:<14}"
            f"{item['throughput_samples_per_second']:<16}"
            f"{item['metrics']['loss']['mean']}"
        )

    print("=" * 65)
    print(f"Results saved to: {output_path}")

    return report


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="DPO Training Performance Benchmark"
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="openai-community/gpt2",
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="data/preference/preferences.jsonl",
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
        "--beta",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output",
        type=str,
        default="benchmarks/results/dpo_benchmark.json",
    )

    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()

    run_benchmark(args)
