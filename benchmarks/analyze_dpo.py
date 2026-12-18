
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


DEFAULT_INPUT = Path("benchmarks/results/dpo_benchmark.json")
DEFAULT_OUTPUT = Path("benchmarks/results/dpo_analysis")


def load_results(file_path: Path) -> dict:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Benchmark file not found: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if "results" not in data or not isinstance(data["results"], list):
        raise ValueError("Invalid benchmark JSON: missing results list.")

    if not data["results"]:
        raise ValueError("Benchmark results are empty.")

    return data


def extract_results(data: dict) -> list:
    extracted = []

    for result in data["results"]:
        latency = result.get("latency_ms", {})
        metrics = result.get("metrics", {})
        ram = result.get("ram", {})
        gpu = result.get("gpu_memory", {})

        extracted.append({
            "batch_size": result.get("batch_size"),
            "processed_samples": result.get("processed_samples"),
            "optimizer_steps": result.get("optimizer_steps"),

            "latency_mean": latency.get("mean"),
            "latency_median": latency.get("median"),
            "latency_min": latency.get("min"),
            "latency_max": latency.get("max"),
            "latency_p95": latency.get("p95"),

            "throughput": result.get(
                "throughput_samples_per_second"
            ),

            "loss": metrics.get("loss", {}).get("mean"),
            "preference_accuracy": metrics.get(
                "preference_accuracy", {}
            ).get("mean"),

            "chosen_reward": metrics.get(
                "mean_chosen_reward", {}
            ).get("mean"),

            "rejected_reward": metrics.get(
                "mean_rejected_reward", {}
            ).get("mean"),

            "reward_margin": metrics.get(
                "mean_reward_margin", {}
            ).get("mean"),

            "gradient_norm": metrics.get(
                "gradient_norm", {}
            ).get("mean"),

            "cpu_usage": result.get("cpu_usage_percent"),

            "ram_before": ram.get("before_mb"),
            "ram_after": ram.get("after_mb"),
            "ram_delta": ram.get("delta_mb"),

            "gpu_peak": gpu.get("peak_allocated_mb"),
        })

    return extracted


def fmt(value, precision=3):
    if value is None:
        return "N/A"

    if isinstance(value, (int, float)):
        return f"{value:.{precision}f}"

    return str(value)


def print_summary(data: dict, results: list):
    print("\n" + "=" * 100)
    print("DPO BENCHMARK PERFORMANCE ANALYSIS")
    print("=" * 100)

    print(f"Model: {data.get('model_name', 'Unknown')}")
    print(f"Device: {data.get('device', 'Unknown')}")
    print(f"PyTorch: {data.get('torch_version', 'Unknown')}")
    print(f"Dataset: {data.get('dataset', 'Unknown')}")

    config = data.get("configuration", {})

    print(f"Max length: {config.get('max_length', 'N/A')}")
    print(
        f"Warmup iterations: "
        f"{config.get('warmup_iterations', 'N/A')}"
    )
    print(
        f"Measured iterations: "
        f"{config.get('benchmark_iterations', 'N/A')}"
    )

    print("\n" + "-" * 100)

    print(
        f"{'Batch':<8}"
        f"{'Mean(ms)':<13}"
        f"{'P95(ms)':<13}"
        f"{'Samples/s':<13}"
        f"{'Loss':<12}"
        f"{'Accuracy':<12}"
        f"{'RAM Δ(MB)':<13}"
    )

    print("-" * 100)

    for item in results:
        print(
            f"{fmt(item['batch_size'], 0):<8}"
            f"{fmt(item['latency_mean']):<13}"
            f"{fmt(item['latency_p95']):<13}"
            f"{fmt(item['throughput']):<13}"
            f"{fmt(item['loss']):<12}"
            f"{fmt(item['preference_accuracy']):<12}"
            f"{fmt(item['ram_delta']):<13}"
        )

    print("-" * 100)


def analyze_performance(results: list):
    print("\nPERFORMANCE FINDINGS")
    print("=" * 70)

    valid = [
        item for item in results
        if isinstance(item["throughput"], (int, float))
    ]

    if not valid:
        print("No valid throughput measurements.")
        return

    best = max(valid, key=lambda x: x["throughput"])

    print(
        f"Highest throughput: Batch size {best['batch_size']}"
    )
    print(
        f"Throughput: {best['throughput']:.4f} samples/sec"
    )

    lowest_latency = [
        item for item in results
        if isinstance(item["latency_mean"], (int, float))
    ]

    if lowest_latency:
        fastest = min(
            lowest_latency,
            key=lambda x: x["latency_mean"]
        )

        print(
            f"Lowest mean latency: Batch size "
            f"{fastest['batch_size']}"
        )
        print(
            f"Mean latency: {fastest['latency_mean']:.3f} ms"
        )

    highest_loss = [
        item for item in results
        if isinstance(item["loss"], (int, float))
    ]

    if highest_loss:
        print("\nDPO training metrics:")

        for item in results:
            if item["loss"] is not None:
                print(
                    f"Batch {item['batch_size']}: "
                    f"Loss={item['loss']:.6f}, "
                    f"Preference Accuracy="
                    f"{fmt(item['preference_accuracy'])}"
                )

    if len(valid) >= 2:
        smallest = min(valid, key=lambda x: x["batch_size"])
        largest = max(valid, key=lambda x: x["batch_size"])

        if smallest["throughput"] > 0:
            ratio = (
                largest["throughput"] /
                smallest["throughput"]
            )

            print(
                f"\nThroughput ratio (largest/smallest batch): "
                f"{ratio:.3f}x"
            )

    print("\nInterpretation:")
    print("- Higher throughput means more samples processed per second.")
    print("- Lower latency means faster training steps.")
    print("- Lower P95 indicates fewer slow training-step outliers.")
    print("- Lower DPO loss alone does not prove better alignment.")
    print("- Compare accuracy and reward margin alongside loss.")


def create_charts(results: list, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    charts = [
        ("latency_mean", "Mean Latency (ms)", "mean_latency.png"),
        ("latency_p95", "P95 Latency (ms)", "p95_latency.png"),
        ("throughput", "Throughput (samples/sec)", "throughput.png"),
        ("loss", "DPO Loss", "loss.png"),
        (
            "preference_accuracy",
            "Preference Accuracy",
            "preference_accuracy.png"
        ),
        ("reward_margin", "Mean Reward Margin", "reward_margin.png"),
        ("ram_delta", "RAM Delta (MB)", "ram_delta.png"),
    ]

    for key, label, filename in charts:
        valid = [
            item for item in results
            if isinstance(item.get(key), (int, float))
        ]

        if not valid:
            continue

        batch_sizes = [item["batch_size"] for item in valid]
        values = [item[key] for item in valid]

        plt.figure(figsize=(8, 5))
        plt.plot(batch_sizes, values, marker="o")
        plt.xlabel("Batch Size")
        plt.ylabel(label)
        plt.title(f"DPO Benchmark - {label}")
        plt.xticks(batch_sizes)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=150)
        plt.close()

    print(f"\nCharts saved at: {output_dir.resolve()}")


def save_analysis(data: dict, results: list, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "benchmark": data.get("benchmark"),
        "model_name": data.get("model_name"),
        "device": data.get("device"),
        "configuration": data.get("configuration"),
        "analysis": results,
    }

    output_file = output_dir / "analysis_report.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"Analysis report saved at: {output_file.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze DPO benchmark performance."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    benchmark_data = load_results(args.input)
    results = extract_results(benchmark_data)

    print_summary(benchmark_data, results)
    analyze_performance(results)
    create_charts(results, args.output)
    save_analysis(benchmark_data, results, args.output)


if __name__ == "__main__":
    main()
