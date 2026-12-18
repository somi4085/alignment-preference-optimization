
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.dpo.dpo_trainer import DPOTrainer


MODEL_NAME = "openai-community/gpt2"
DEFAULT_DATASET = "data/preference/preferences.jsonl"


class DPOProfiler:
    """
    Profiles individual operations inside DPOTrainer
    without modifying the original trainer implementation.
    """

    def __init__(self, trainer: DPOTrainer) -> None:
        self.trainer = trainer
        self.timings = defaultdict(list)
        self.wrappers = []

    def _measure(
        self,
        name: str,
        function: Callable,
        *args: Any,
        **kwargs: Any,
    ) -> Any:

        start = time.perf_counter()

        try:
            return function(*args, **kwargs)

        finally:
            elapsed = time.perf_counter() - start
            self.timings[name].append(elapsed * 1000)

    def _patch_method(
        self,
        target: Any,
        method_name: str,
        timing_name: str,
    ) -> None:

        original = getattr(target, method_name)

        def wrapped(*args, **kwargs):
            return self._measure(
                timing_name,
                original,
                *args,
                **kwargs,
            )

        self.wrappers.append(
            (target, method_name, original)
        )

        setattr(target, method_name, wrapped)

    def install(self) -> None:

        trainer = self.trainer

        # Tokenization
        self._patch_method(
            trainer,
            "_tokenize_pair",
            "tokenization",
        )

        # Policy and reference forward passes
        original_get_sequence_logps = (
            trainer._get_sequence_logps
        )

        def instrumented_sequence_logps(
            model,
            batch,
        ):

            if model is trainer.policy_model:
                name = "policy_forward"
            elif model is trainer.reference_model:
                name = "reference_forward"
            else:
                name = "unknown_model_forward"

            return self._measure(
                name,
                original_get_sequence_logps,
                model,
                batch,
            )

        self.wrappers.append(
            (
                trainer,
                "_get_sequence_logps",
                original_get_sequence_logps,
            )
        )

        trainer._get_sequence_logps = (
            instrumented_sequence_logps
        )

        # DPO loss
        self._patch_method(
            trainer.dpo_loss,
            "forward",
            "dpo_loss",
        )

        # Backward pass
        original_backward = torch.Tensor.backward

        def instrumented_backward(tensor, *args, **kwargs):
            return self._measure(
                "backward",
                original_backward,
                tensor,
                *args,
                **kwargs,
            )

        self.wrappers.append(
            (
                torch.Tensor,
                "backward",
                original_backward,
            )
        )

        torch.Tensor.backward = instrumented_backward

        # Gradient clipping
        original_clip = nn.utils.clip_grad_norm_

        def instrumented_clip(*args, **kwargs):
            return self._measure(
                "gradient_clipping",
                original_clip,
                *args,
                **kwargs,
            )

        self.wrappers.append(
            (
                nn.utils,
                "clip_grad_norm_",
                original_clip,
            )
        )

        nn.utils.clip_grad_norm_ = instrumented_clip

        # Optimizer step
        self._patch_method(
            trainer.optimizer,
            "step",
            "optimizer_step",
        )

        # Complete training step
        self._patch_method(
            trainer,
            "train_step",
            "total_train_step",
        )

    def restore(self) -> None:

        for target, method_name, original in reversed(
            self.wrappers
        ):
            setattr(target, method_name, original)

        self.wrappers.clear()

    def report(self) -> dict:

        report = {}

        for name, values in self.timings.items():

            if not values:
                continue

            report[name] = {
                "calls": len(values),
                "mean_ms": statistics.mean(values),
                "median_ms": statistics.median(values),
                "min_ms": min(values),
                "max_ms": max(values),
                "total_ms": sum(values),
            }

        return report


def load_records(
    dataset_path: str,
    num_samples: int,
) -> list[dict]:

    path = Path(dataset_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    dataset = load_dataset(
        "json",
        data_files=str(path),
        split="train",
    )

    if num_samples > 0:
        dataset = dataset.select(
            range(min(num_samples, len(dataset)))
        )

    return [
        {
            "prompt": record["prompt"],
            "chosen": record["chosen"],
            "rejected": record["rejected"],
        }
        for record in dataset
    ]


def create_trainer(
    model_name: str,
    max_length: int,
    learning_rate: float,
    beta: float,
) -> tuple[DPOTrainer, Any]:

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    policy_model = AutoModelForCausalLM.from_pretrained(
        model_name
    )

    reference_model = AutoModelForCausalLM.from_pretrained(
        model_name
    )

    policy_model.config.pad_token_id = (
        tokenizer.pad_token_id
    )

    reference_model.config.pad_token_id = (
        tokenizer.pad_token_id
    )

    policy_model.to(device)
    reference_model.to(device)

    trainer = DPOTrainer(
        policy_model=policy_model,
        reference_model=reference_model,
        tokenizer=tokenizer,
        beta=beta,
        learning_rate=learning_rate,
        max_length=max_length,
    )

    return trainer, device


def run_profile(args) -> None:

    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)

    records = load_records(
        args.dataset,
        args.num_samples,
    )

    if not records:
        raise ValueError("No records available.")

    trainer, device = create_trainer(
        MODEL_NAME,
        args.max_length,
        args.learning_rate,
        args.beta,
    )

    profiler = DPOProfiler(trainer)

    print("\nDPO PROFILING")
    print("=" * 65)
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")
    print(f"Dataset samples: {len(records)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Warmup steps: {args.warmup}")
    print(f"Measured steps: {args.iterations}")
    print("=" * 65)

    batches = []

    for start in range(
        0,
        len(records),
        args.batch_size,
    ):
        batch = records[start:start + args.batch_size]

        if len(batch) == args.batch_size:
            batches.append(batch)

    if not batches:
        raise ValueError(
            "Not enough records for the selected batch size."
        )

    profiler.install()

    try:

        # Warmup: do not include warmup timings.
        for index in range(args.warmup):
            trainer.train_step(
                batches[index % len(batches)]
            )

        profiler.timings.clear()

        # Measured execution
        for index in range(args.iterations):

            batch = batches[index % len(batches)]

            trainer.train_step(batch)

            print(
                f"Completed profile step "
                f"{index + 1}/{args.iterations}"
            )

    finally:
        profiler.restore()

    profile_results = profiler.report()

    total_time = sum(
        item["total_ms"]
        for name, item in profile_results.items()
        if name == "total_train_step"
    )

    if total_time <= 0:
        raise RuntimeError(
            "Total profiling time is zero."
        )

    print("\nPROFILE RESULTS")
    print("=" * 65)

    for name, metrics in profile_results.items():

        percentage = (
            metrics["total_ms"] / total_time * 100
            if name != "total_train_step"
            else 100.0
        )

        print(
            f"{name:25s} "
            f"calls={metrics['calls']:4d} "
            f"mean={metrics['mean_ms']:10.3f} ms "
            f"total={metrics['total_ms']:10.3f} ms "
            f"share={percentage:7.2f}%"
        )

    output = {
        "profile": "dpo_training",
        "model_name": MODEL_NAME,
        "device": str(device),
        "torch_version": torch.__version__,
        "configuration": {
            "batch_size": args.batch_size,
            "warmup_steps": args.warmup,
            "measured_steps": args.iterations,
            "max_length": args.max_length,
            "num_samples": len(records),
            "cpu_threads": torch.get_num_threads(),
        },
        "timings": profile_results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            indent=4,
        )

    print("\nProfile saved:", output_path)


def parse_args():

    parser = argparse.ArgumentParser(
        description="Profile DPO training operations."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--num-samples",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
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
        "--cpu-threads",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--output",
        type=str,
        default="benchmarks/results/dpo_profile.json",
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")

    if args.num_samples <= 0:
        parser.error("--num-samples must be positive.")

    if args.warmup < 0:
        parser.error("--warmup cannot be negative.")

    if args.iterations <= 0:
        parser.error("--iterations must be positive.")

    if args.max_length <= 0:
        parser.error("--max-length must be positive.")

    if args.cpu_threads < 0:
        parser.error("--cpu-threads cannot be negative.")

    return args


if __name__ == "__main__":
    run_profile(parse_args())
