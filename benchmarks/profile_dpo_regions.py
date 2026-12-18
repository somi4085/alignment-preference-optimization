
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

from transformers import AutoModelForCausalLM, AutoTokenizer

from src.dpo.dpo_trainer import DPOTrainer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Targeted DPO training region profiler"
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
        default="benchmarks/results/dpo_region_profile",
    )

    return parser.parse_args()


def load_records(dataset_path, num_samples):
    path = Path(dataset_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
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
                    f"Invalid JSON at line {line_number}"
                ) from exc

            records.append(record)

            if len(records) >= num_samples:
                break

    if not records:
        raise ValueError("No preference records found.")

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


def instrument_trainer(trainer):
    """
    Add named profiling regions around DPO operations.

    Original methods are restored after profiling.
    """

    original_sequence_logps = trainer._get_sequence_logps
    original_loss_forward = trainer.dpo_loss.forward
    original_optimizer_step = trainer.optimizer.step
    original_tensor_backward = torch.Tensor.backward

    def identify_model(args, kwargs):
        values = list(args) + list(kwargs.values())

        if any(value is trainer.policy_model for value in values):
            return "DPO_POLICY_FORWARD"

        if any(value is trainer.reference_model for value in values):
            return "DPO_REFERENCE_FORWARD"

        return "DPO_SEQUENCE_LOGPS_OTHER"

    def wrapped_sequence_logps(*args, **kwargs):
        region_name = identify_model(args, kwargs)

        with record_function(region_name):
            return original_sequence_logps(*args, **kwargs)

    def wrapped_loss_forward(*args, **kwargs):
        with record_function("DPO_LOSS"):
            return original_loss_forward(*args, **kwargs)

    def wrapped_backward(tensor, *args, **kwargs):
        with record_function("DPO_BACKWARD"):
            return original_tensor_backward(
                tensor,
                *args,
                **kwargs,
            )

    def wrapped_optimizer_step(*args, **kwargs):
        with record_function("DPO_OPTIMIZER_STEP"):
            return original_optimizer_step(*args, **kwargs)

    trainer._get_sequence_logps = wrapped_sequence_logps
    trainer.dpo_loss.forward = wrapped_loss_forward
    trainer.optimizer.step = wrapped_optimizer_step
    torch.Tensor.backward = wrapped_backward

    def restore():
        trainer._get_sequence_logps = original_sequence_logps
        trainer.dpo_loss.forward = original_loss_forward
        trainer.optimizer.step = original_optimizer_step
        torch.Tensor.backward = original_tensor_backward

    return restore


def main():
    args = parse_args()

    if args.batch_size <= 0:
        raise ValueError("batch-size must be greater than zero.")

    if args.num_samples <= 0:
        raise ValueError("num-samples must be greater than zero.")

    if args.iterations <= 0 or args.warmup < 0:
        raise ValueError("Invalid warmup or iterations.")

    if args.max_length <= 0:
        raise ValueError("max-length must be greater than zero.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nDPO REGION PROFILING")
    print(f"Model: {args.model_name}")
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Warmup: {args.warmup}")
    print(f"Iterations: {args.iterations}")

    records = load_records(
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

    print("\nRunning warmup...")

    for batch in batches[:args.warmup]:
        trainer.train_step(batch)

    if device.type == "cuda":
        torch.cuda.synchronize()

    activities = [ProfilerActivity.CPU]

    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    restore_instrumentation = instrument_trainer(trainer)

    try:
        print("\nStarting targeted profiling...")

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
                with record_function("DPO_COMPLETE_TRAIN_STEP"):
                    metrics = trainer.train_step(batch)

                prof.step()

                print(
                    f"Step {step_index}/{args.iterations} "
                    f"| loss={metrics['loss']:.6f} "
                    f"| accuracy={metrics['preference_accuracy']:.4f}"
                )

        if device.type == "cuda":
            torch.cuda.synchronize()

        total_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

    finally:
        restore_instrumentation()

    # Generate region-level report.
    averages = prof.key_averages()

    region_names = [
        "DPO_POLICY_FORWARD",
        "DPO_REFERENCE_FORWARD",
        "DPO_LOSS",
        "DPO_BACKWARD",
        "DPO_OPTIMIZER_STEP",
        "DPO_COMPLETE_TRAIN_STEP",
    ]

    region_results = []

    for region_name in region_names:
        matching_events = [
            event
            for event in averages
            if event.key == region_name
        ]

        if not matching_events:
            region_results.append({
                "region": region_name,
                "found": False,
            })
            continue

        event = matching_events[0]

        region_results.append({
            "region": region_name,
            "found": True,
            "calls": event.count,
            "self_cpu_time_ms": (
                event.self_cpu_time_total / 1000
            ),
            "total_cpu_time_ms": (
                event.cpu_time_total / 1000
            ),
            "average_cpu_time_ms": (
                event.cpu_time_total / event.count / 1000
            ),
            "self_cpu_memory_mb": (
                event.self_cpu_memory_usage / (1024 ** 2)
            ),
        })

    # Save complete operator report.
    operator_table = averages.table(
        sort_by="self_cpu_time_total",
        row_limit=50,
    )

    operator_path = output_dir / "region_operator_profile.txt"
    operator_path.write_text(
        operator_table,
        encoding="utf-8",
    )

    # Save region report.
    region_path = output_dir / "dpo_regions.json"

    region_path.write_text(
        json.dumps(region_results, indent=4),
        encoding="utf-8",
    )

    # Save shape report.
    shape_table = prof.key_averages(
        group_by_input_shape=True
    ).table(
        sort_by="self_cpu_time_total",
        row_limit=50,
    )

    shape_path = output_dir / "region_operator_shapes.txt"

    shape_path.write_text(
        shape_table,
        encoding="utf-8",
    )

    # Export Chrome trace.
    trace_path = output_dir / "region_trace.json"
    prof.export_chrome_trace(str(trace_path))

    summary = {
        "benchmark": "dpo_region_profile",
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
        "regions": region_results,
        "outputs": {
            "region_report": str(region_path),
            "operator_report": str(operator_path),
            "shape_report": str(shape_path),
            "chrome_trace": str(trace_path),
        },
    }

    summary_path = output_dir / "region_profile_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\nTARGETED PROFILING COMPLETED")
    print(f"Total time: {total_time_ms:.2f} ms")

    print("\nRegion timings:")

    for result in region_results:
        if not result["found"]:
            print(f"{result['region']}: NOT FOUND")
            continue

        print(
            f"{result['region']}: "
            f"{result['total_cpu_time_ms']:.2f} ms "
            f"| Calls: {result['calls']}"
        )

    print("\nGenerated files:")
    print(region_path)
    print(operator_path)
    print(shape_path)
    print(trace_path)
    print(summary_path)


if __name__ == "__main__":
    main()
