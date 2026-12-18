
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import torch
from transformers import AutoTokenizer

from src.models.reward_model import RewardModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------
# Device utilities
# ---------------------------------------------------------

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def get_gpu_memory(
    device: torch.device,
    baseline_allocated: float = 0.0,
) -> dict[str, float | None]:

    if device.type != "cuda":
        return {
            "allocated_mb": None,
            "reserved_mb": None,
            "peak_allocated_mb": None,
            "peak_incremental_mb": None,
        }

    allocated = torch.cuda.memory_allocated(device) / (1024 ** 2)

    peak_allocated = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    )

    return {
        "allocated_mb": round(allocated, 2),
        "reserved_mb": round(
            torch.cuda.memory_reserved(device) / (1024 ** 2),
            2,
        ),
        "peak_allocated_mb": round(peak_allocated, 2),
        "peak_incremental_mb": round(
            max(0.0, peak_allocated - baseline_allocated),
            2,
        ),
    }


# ---------------------------------------------------------
# Validation
# ---------------------------------------------------------

def validate_arguments(args: argparse.Namespace) -> None:

    if not args.batch_sizes:
        raise ValueError("At least one batch size is required.")

    if any(batch_size <= 0 for batch_size in args.batch_sizes):
        raise ValueError("All batch sizes must be positive.")

    if args.num_samples <= 0:
        raise ValueError("num_samples must be positive.")

    if args.warmup < 0:
        raise ValueError("warmup cannot be negative.")

    if args.iterations <= 0:
        raise ValueError("iterations must be positive.")

    if args.max_length <= 0:
        raise ValueError("max_length must be positive.")

    if max(args.batch_sizes) > args.num_samples:
        raise ValueError(
            "num_samples must be greater than or equal to "
            "the largest batch size."
        )


# ---------------------------------------------------------
# Model loading
# ---------------------------------------------------------

def load_reward_model(
    model_name: str,
    checkpoint_path: str | None,
    device: torch.device,
) -> tuple[RewardModel, Any]:

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError(
                "Tokenizer requires a pad_token or eos_token."
            )

        tokenizer.pad_token = tokenizer.eos_token

    # RewardModel uses the last valid token for pooling.
    # Right padding keeps that position correct.
    tokenizer.padding_side = "right"

    model = RewardModel(
        model_name=model_name,
        freeze_backbone=False,
    )

    if checkpoint_path:

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        if isinstance(checkpoint, dict) and "model" in checkpoint:
            state_dict = checkpoint["model"]

        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    return model, tokenizer


# ---------------------------------------------------------
# Synthetic data preparation
# ---------------------------------------------------------

def prepare_samples(
    tokenizer: Any,
    num_samples: int,
    max_length: int,
) -> dict[str, torch.Tensor]:

    prompts = [
        (
            "Explain artificial intelligence and machine learning. "
            f"Example {i}."
        )
        for i in range(num_samples)
    ]

    responses = [
        (
            "Artificial intelligence enables machines to perform "
            "intelligent tasks. "
            f"This is benchmark response number {i}."
        )
        for i in range(num_samples)
    ]

    # RewardModel accepts one complete sequence.
    combined_texts = [
        f"{prompt} {response}"
        for prompt, response in zip(prompts, responses)
    ]

    inputs = tokenizer(
        combined_texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    return dict(inputs)


# ---------------------------------------------------------
# Reward calculation
# ---------------------------------------------------------

def calculate_scores(
    model: RewardModel,
    inputs: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:

    input_ids = inputs["input_ids"].to(device)

    attention_mask = inputs["attention_mask"].to(device)

    # Actual RewardModel.forward() interface.
    rewards = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    return rewards


# ---------------------------------------------------------
# Batch selection
# ---------------------------------------------------------

def select_batch(
    inputs: dict[str, torch.Tensor],
    start: int,
    batch_size: int,
) -> dict[str, torch.Tensor]:

    total_samples = inputs["input_ids"].size(0)

    # Cyclic indexing prevents empty or incomplete batches.
    indices = (
        torch.arange(start, start + batch_size) % total_samples
    )

    return {
        key: value.index_select(0, indices)
        for key, value in inputs.items()
    }


# ---------------------------------------------------------
# Percentile calculation
# ---------------------------------------------------------

def calculate_percentile(
    values: list[float],
    percentile: float,
) -> float:

    if not values:
        raise ValueError("Cannot calculate percentile of empty data.")

    if not 0 <= percentile <= 100:
        raise ValueError("Percentile must be between 0 and 100.")

    sorted_values = sorted(values)

    position = (len(sorted_values) - 1) * percentile / 100

    lower_index = math.floor(position)
    upper_index = math.ceil(position)

    if lower_index == upper_index:
        return sorted_values[lower_index]

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]

    fraction = position - lower_index

    return lower_value + fraction * (upper_value - lower_value)


# ---------------------------------------------------------
# Single batch-size benchmark
# ---------------------------------------------------------

def benchmark_batch_size(
    model: RewardModel,
    inputs: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
    warmup_iterations: int,
    benchmark_iterations: int,
) -> dict[str, Any]:

    # -----------------------------
    # Warm-up
    # -----------------------------

    with torch.inference_mode():

        for iteration in range(warmup_iterations):

            start = (iteration * batch_size) % (
                inputs["input_ids"].size(0)
            )

            batch = select_batch(
                inputs,
                start,
                batch_size,
            )

            calculate_scores(
                model,
                batch,
                device,
            )

    synchronize(device)

    # -----------------------------
    # Reset GPU peak statistics
    # -----------------------------

    baseline_allocated = 0.0

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(device)

        baseline_allocated = (
            torch.cuda.memory_allocated(device) / (1024 ** 2)
        )

    # -----------------------------
    # CPU and RAM baseline
    # -----------------------------

    process = psutil.Process()

    process.cpu_percent(interval=None)

    ram_before = (
        process.memory_info().rss / (1024 ** 2)
    )

    # -----------------------------
    # Benchmark execution
    # -----------------------------

    latencies: list[float] = []

    processed_samples = 0

    synchronize(device)

    benchmark_start = time.perf_counter()

    with torch.inference_mode():

        for iteration in range(benchmark_iterations):

            start = (iteration * batch_size) % (
                inputs["input_ids"].size(0)
            )

            batch = select_batch(
                inputs,
                start,
                batch_size,
            )

            synchronize(device)

            iteration_start = time.perf_counter()

            calculate_scores(
                model,
                batch,
                device,
            )

            synchronize(device)

            iteration_end = time.perf_counter()

            latency_ms = (
                iteration_end - iteration_start
            ) * 1000

            latencies.append(latency_ms)

            processed_samples += batch_size

    benchmark_end = time.perf_counter()

    total_time_seconds = (
        benchmark_end - benchmark_start
    )

    # -----------------------------
    # CPU and RAM after benchmark
    # -----------------------------

    cpu_percent = process.cpu_percent(interval=None)

    ram_after = (
        process.memory_info().rss / (1024 ** 2)
    )

    # -----------------------------
    # Performance calculations
    # -----------------------------

    mean_latency = statistics.mean(latencies)

    median_latency = statistics.median(latencies)

    throughput = (
        processed_samples / total_time_seconds
        if total_time_seconds > 0
        else 0.0
    )

    average_batch_latency = mean_latency

    average_sample_latency = (
        mean_latency / batch_size
    )

    return {
        "batch_size": batch_size,

        "benchmark_iterations": benchmark_iterations,

        "processed_samples": processed_samples,

        "total_time_seconds": round(
            total_time_seconds,
            4,
        ),

        "latency_ms": {
            "mean": round(mean_latency, 3),

            "median": round(median_latency, 3),

            "min": round(min(latencies), 3),

            "max": round(max(latencies), 3),

            "p95": round(
                calculate_percentile(latencies, 95),
                3,
            ),
        },

        "average_batch_latency_ms": round(
            average_batch_latency,
            3,
        ),

        "average_sample_latency_ms": round(
            average_sample_latency,
            3,
        ),

        "throughput_samples_per_second": round(
            throughput,
            2,
        ),

        "cpu_usage_percent": round(
            cpu_percent,
            2,
        ),

        "ram": {
            "before_mb": round(ram_before, 2),

            "after_mb": round(ram_after, 2),

            "delta_mb": round(
                ram_after - ram_before,
                2,
            ),
        },

        "gpu_memory": get_gpu_memory(
            device,
            baseline_allocated,
        ),
    }


# ---------------------------------------------------------
# Complete benchmark
# ---------------------------------------------------------

def run_benchmark(
    args: argparse.Namespace,
) -> dict[str, Any]:

    validate_arguments(args)

    device = get_device()

    print(f"Device selected: {device}")

    print("Loading reward model...")

    model, tokenizer = load_reward_model(
        model_name=args.model_name,
        checkpoint_path=args.checkpoint,
        device=device,
    )

    print("Preparing synthetic benchmark samples...")

    # Tokenization happens once, outside inference timing.
    inputs = prepare_samples(
        tokenizer=tokenizer,
        num_samples=args.num_samples,
        max_length=args.max_length,
    )

    results = []

    for batch_size in args.batch_sizes:

        print(
            f"\nBenchmarking batch size: {batch_size}"
        )

        result = benchmark_batch_size(
            model=model,
            inputs=inputs,
            device=device,
            batch_size=batch_size,
            warmup_iterations=args.warmup,
            benchmark_iterations=args.iterations,
        )

        results.append(result)

    # -----------------------------------------------------
    # Report
    # -----------------------------------------------------

    report = {
        "benchmark": "reward_model",

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "model_name": args.model_name,

        "checkpoint": args.checkpoint,

        "device": str(device),

        "torch_version": torch.__version__,

        "cuda_available": torch.cuda.is_available(),

        "configuration": {
            "num_samples": args.num_samples,

            "warmup_iterations": args.warmup,

            "benchmark_iterations": args.iterations,

            "max_length": args.max_length,

            "padding": "max_length",

            "padding_side": tokenizer.padding_side,

            "batch_sizes": args.batch_sizes,

            "input_format": "prompt + response",

            "tokenization_included_in_latency": False,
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

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    # -----------------------------------------------------
    # Console summary
    # -----------------------------------------------------

    print("\nBenchmark completed.")

    print(f"Report saved to: {output_path}")

    print("\nPerformance Summary")

    print("-" * 75)

    for result in results:

        print(
            f"Batch size: {result['batch_size']} | "
            f"Mean latency: "
            f"{result['latency_ms']['mean']} ms | "
            f"P95: "
            f"{result['latency_ms']['p95']} ms | "
            f"Throughput: "
            f"{result['throughput_samples_per_second']} samples/sec"
        )

    return report


# ---------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Reward Model Performance Benchmark"
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="openai-community/gpt2",
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
    )

    parser.add_argument(
        "--num-samples",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--output",
        type=str,
        default="benchmarks/results/reward_benchmark.json",
    )

    return parser.parse_args()


# ---------------------------------------------------------
# Entry point
# ---------------------------------------------------------

if __name__ == "__main__":

    arguments = parse_args()

    run_benchmark(arguments)
