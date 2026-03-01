import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


def _load_summary_paths(results_dir: Path) -> List[Tuple[str, Path]]:
    runs: List[Tuple[str, Path]] = []
    for run_dir in sorted(results_dir.iterdir()):
        if not run_dir.is_dir() or run_dir.name == "latest":
            continue
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            runs.append((run_dir.name, summary_path))
    return runs


def _read_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _plot_main_vs_baseline_metrics(summary: Dict, out_path: Path) -> None:
    main_metrics = summary["main"]["test_metrics"]
    base_metrics = summary.get("baseline", {}).get("test_metrics", {})
    metric_keys = ["HR@5", "HR@10", "NDCG@5", "NDCG@10", "MRR@5", "MRR@10"]

    x = list(range(len(metric_keys)))
    width = 0.35
    main_vals = [main_metrics.get(k, 0.0) for k in metric_keys]
    base_vals = [base_metrics.get(k, 0.0) for k in metric_keys]

    plt.figure(figsize=(10, 5))
    plt.bar([i - width / 2 for i in x], main_vals, width=width, label="E3-Rec-TM+")
    if base_metrics:
        plt.bar([i + width / 2 for i in x], base_vals, width=width, label="Dense Baseline")
    plt.xticks(x, metric_keys, rotation=20)
    plt.ylim(0.0, 1.0)
    plt.ylabel("Score")
    plt.title("Test Ranking Metrics")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _plot_efficiency(summary: Dict, out_path: Path) -> None:
    main = summary["main"]
    baseline = summary.get("baseline")
    labels = ["Train Epoch Sec", "Inference ms/Batch", "Params (K)"]
    main_vals = [
        float(main["avg_epoch_seconds"]),
        float(main["test_metrics"]["inference_ms_per_batch"]),
        float(main["num_parameters"]) / 1000.0,
    ]

    plt.figure(figsize=(8, 4.5))
    x = [0, 1, 2]
    width = 0.35
    plt.bar([i - width / 2 for i in x], main_vals, width=width, label="E3-Rec-TM+")
    if baseline:
        base_vals = [
            float(baseline["avg_epoch_seconds"]),
            float(baseline["test_metrics"]["inference_ms_per_batch"]),
            float(baseline["num_parameters"]) / 1000.0,
        ]
        plt.bar([i + width / 2 for i in x], base_vals, width=width, label="Dense Baseline")
    plt.xticks(x, labels)
    plt.title("Efficiency Profile")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _plot_preprocess_stats(summary: Dict, out_path: Path) -> None:
    stats = summary.get("preprocess_stats", {})
    keys = [
        "num_interactions_after_filtering",
        "num_users",
        "num_items",
        "num_train_samples",
        "num_val_samples",
        "num_test_samples",
    ]
    vals = [int(stats.get(k, 0)) for k in keys]
    labels = [
        "Interactions",
        "Users",
        "Items",
        "Train Samples",
        "Val Samples",
        "Test Samples",
    ]

    plt.figure(figsize=(10, 4.5))
    plt.bar(labels, vals, color="#4C78A8")
    plt.xticks(rotation=20)
    plt.title("Preprocess Snapshot")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    for idx, val in enumerate(vals):
        plt.text(idx, val, str(val), ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _plot_cross_run_trend(run_summaries: List[Tuple[str, Dict]], out_path: Path) -> None:
    run_names = [name for name, _ in run_summaries]
    hr10_vals = [summary["main"]["test_metrics"].get("HR@10", 0.0) for _, summary in run_summaries]
    ndcg10_vals = [summary["main"]["test_metrics"].get("NDCG@10", 0.0) for _, summary in run_summaries]
    tradeoff = [summary.get("comparison", {}).get("main_tradeoff_score", 0.0) for _, summary in run_summaries]

    plt.figure(figsize=(11, 5))
    plt.plot(run_names, hr10_vals, marker="o", label="Main HR@10")
    plt.plot(run_names, ndcg10_vals, marker="o", label="Main NDCG@10")
    plt.plot(run_names, tradeoff, marker="o", label="Main Tradeoff Score")
    plt.xticks(rotation=30, ha="right")
    plt.title("Cross-Run Metric Trend")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def generate_visualizations(results_dir: Path, output_dir: Path) -> None:
    run_paths = _load_summary_paths(results_dir)
    _ensure_dir(output_dir)

    loaded: List[Tuple[str, Dict]] = []
    for run_name, summary_path in run_paths:
        summary = _read_json(summary_path)
        loaded.append((run_name, summary))

        run_out = output_dir / run_name
        _ensure_dir(run_out)
        _plot_main_vs_baseline_metrics(summary, run_out / "test_metrics.png")
        _plot_efficiency(summary, run_out / "efficiency.png")
        _plot_preprocess_stats(summary, run_out / "preprocess.png")

    if loaded:
        _plot_cross_run_trend(loaded, output_dir / "cross_run_trend.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate run-wise visualizations from result summaries.")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory containing run outputs.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="visualization/run_wise",
        help="Directory to write visualization PNG files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")
    generate_visualizations(results_dir=results_dir, output_dir=output_dir)
    print(f"Visualizations generated in: {output_dir}")


if __name__ == "__main__":
    main()
