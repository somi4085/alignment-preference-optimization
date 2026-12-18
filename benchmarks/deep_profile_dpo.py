
import argparse
import json
import time
from pathlib import Path

import torch
from torch.profiler import (
    ProfilerActivity,
    profile,
    record_function,
)

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.dpo.dpo_trainer import DPOTrainer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Deep PyTorch profiling for DPO training"
    )

    parser.add_argument(
        "--model-name",
        default="openai-community/gpt2",
    )
    parser.add_argument(
        "--dataset-path",
        default="data/preference/preferences.jsonl",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results/dpo_deep_profile",
    )

    return parser.parse_args()


def load_preference_records(dataset_path, num_samples):
    path = Path(dataset_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Preference dataset not found: {path}"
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
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

            records.append(record)

            if num_samples > 0 and len(records) >= num_samples:
                break

    if not records:
        raise ValueError("Dataset contains no valid records.")

    return records


def load_models(model_name, device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy_model = AutoModelForCausalLM.from_pretrained(
        model_name
    )

    reference_model = AutoModelForCausalLM.from_pretrained(
        model_name
    )

    policy_model.config.pad_token_id = tokenizer.pad_token_id
    reference_model.config.pad_token_id = tokenizer.pad_token_id

    policy_model.to(device)
    reference_model.to(device)

    return policy_model, reference_model, tokenizer


def create_batches(records, batch_size, count):
    batches = []

    for batch_index in range(count):
        start = (batch_index * batch_size) % len(records)

        batch = [
            records[(start + offset) % len(records)]
            for offset in range(batch_size)
        ]

        batches.append(batch)

    return batches


def main():
    args = parse_args()

    if args.batch_size <= 0:
        raise ValueError("batch-size must be greater than zero.")

    if args.iterations <= 0 or args.warmup < 0:
        raise ValueError("Invalid warmup or iterations value.")

    if args.num_samples <= 0:
        raise ValueError("num-samples must be greater than zero.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nDPO DEEP PROFILING")
    print(f"Model: {args.model_name}")
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Dataset samples: {args.num_samples}")
    print(f"Warmup steps: {args.warmup}")
    print(f"Profiled steps: {args.iterations}")
    print(f"Max length: {args.max_length}")

    records = load_preference_records(
        args.dataset_path,
        args.num_samples,
    )

    policy_model, reference_model, tokenizer = load_models(
        args.model_name,
        device,
    )

    trainer = DPOTrainer(
        policy_model=policy_model,
        reference_model=reference_model,
        tokenizer=tokenizer,
        beta=args.beta,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
    )

    batches = create_batches(
        records,
        args.batch_size,
        args.warmup + args.iterations,
    )

    # Warmup is intentionally outside the profiler.
    print("\nRunning warmup...")

    for batch in batches[:args.warmup]:
        trainer.train_step(batch)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    activities = [ProfilerActivity.CPU]

    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    print("\nStarting PyTorch Profiler...")

    start_time = time.perf_counter()

    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:

        for step_index, batch in enumerate(
            batches[args.warmup:],
            start=1,
        ):
            with record_function("DPO_TRAIN_STEP"):
                metrics = trainer.train_step(batch)

            prof.step()

            print(
                f"Profile step {step_index}/{args.iterations} "
                f"| loss={metrics['loss']:.6f} "
                f"| accuracy={metrics['preference_accuracy']:.4f}"
            )

    if device.type == "cuda":
        torch.cuda.synchronize()

    total_time_ms = (
        time.perf_counter() - start_time
    ) * 1000

    # Operator-level CPU time report.
    cpu_table = prof.key_averages().table(
        sort_by="self_cpu_time_total",
        row_limit=40,
    )

    shape_table = prof.key_averages(
        group_by_input_shape=True
    ).table(
        sort_by="self_cpu_time_total",
        row_limit=50,
    )

    shape_report_path = output_dir / "operator_shapes.txt"

    shape_report_path.write_text(
        shape_table,
        encoding="utf-8",
    )

    cpu_report_path = output_dir / "cpu_operator_profile.txt"
    cpu_report_path.write_text(
        cpu_table,
        encoding="utf-8",
    )

    # Operator-level memory report.
    memory_table = prof.key_averages().table(
        sort_by="self_cpu_memory_usage",
        row_limit=40,
    )

    memory_report_path = output_dir / "memory_operator_profile.txt"
    memory_report_path.write_text(
        memory_table,
        encoding="utf-8",
    )

    # Chrome trace can be opened in Chrome tracing tools.
    trace_path = output_dir / "dpo_trace.json"
    prof.export_chrome_trace(str(trace_path))

    gpu_peak_memory = None

    if device.type == "cuda":
        gpu_peak_memory = (
            torch.cuda.max_memory_allocated(device)
            / (1024 ** 2)
        )

    summary = {
        "benchmark": "dpo_deep_profile",
        "model_name": args.model_name,
        "device": str(device),
        "batch_size": args.batch_size,
        "dataset_samples": len(records),
        "warmup_steps": args.warmup,
        "profiled_steps": args.iterations,
        "max_length": args.max_length,
        "total_profile_time_ms": total_time_ms,
        "average_profile_step_ms": (
            total_time_ms / args.iterations
        ),
        "gpu_peak_memory_mb": gpu_peak_memory,
        "outputs": {
            "cpu_operator_profile": str(cpu_report_path),
            "memory_operator_profile": str(memory_report_path),
            "chrome_trace": str(trace_path),
            "operator_shapes": str(shape_report_path),
        },
    }

    summary_path = output_dir / "profile_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\nPROFILING COMPLETED")
    print(f"Total profiling time: {total_time_ms:.2f} ms")
    print(
        f"Average profiled step: "
        f"{total_time_ms / args.iterations:.2f} ms"
    )

    print("\nGenerated files:")
    print(cpu_report_path)
    print(memory_report_path)
    print(shape_report_path)
    print(trace_path)
    print(summary_path)

    print("\nTop CPU operators:")
    print(cpu_table)


if __name__ == "__main__":
    main()
