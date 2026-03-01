from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt


def _bar_plot(labels: list[str], values: list[float], title: str, ylabel: str, out_path: Path) -> None:
    plt.figure(figsize=(8.5, 4.5))
    plt.bar(labels, values, color="#4C78A8")
    plt.title(title)
    plt.ylabel(ylabel)
    plt.ylim(0.0, 1.0)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=20, ha="right")
    for idx, val in enumerate(values):
        plt.text(idx, val, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()


def generate_required_plots(config: dict, run_outputs: Dict[str, Dict[str, dict]]) -> None:
    results_root = Path(config["output"]["results_root"])
    main_models = ["gru4rec", "sasrec", "lightgcn", "dense_baseline", "FULL"]
    main_labels = ["GRU4Rec", "SASRec", "LightGCN", "Dense", "E3-Rec-TM"]

    for dataset in ["beauty", "ml1m"]:
        metrics = run_outputs[dataset]
        hr10 = [metrics[name]["HR@10"] for name in main_models]
        ndcg10 = [metrics[name]["NDCG@10"] for name in main_models]

        _bar_plot(
            labels=main_labels,
            values=hr10,
            title=f"HR@10 Comparison ({dataset})",
            ylabel="HR@10",
            out_path=results_root / dataset / f"hr10_bar_{dataset}.png",
        )
        _bar_plot(
            labels=main_labels,
            values=ndcg10,
            title=f"NDCG@10 Comparison ({dataset})",
            ylabel="NDCG@10",
            out_path=results_root / dataset / f"ndcg10_bar_{dataset}.png",
        )

    beauty_metrics = run_outputs["beauty"]
    ablation_order = ["FULL", "NO_GNN", "NO_ROUTER", "NO_META", "SEQ_ONLY", "NO_IB"]
    hr10 = [beauty_metrics[name]["HR@10"] for name in ablation_order]
    ndcg10 = [beauty_metrics[name]["NDCG@10"] for name in ablation_order]

    _bar_plot(
        labels=ablation_order,
        values=hr10,
        title="Beauty Ablation HR@10",
        ylabel="HR@10",
        out_path=results_root / "beauty" / "ablation_hr10_beauty.png",
    )
    _bar_plot(
        labels=ablation_order,
        values=ndcg10,
        title="Beauty Ablation NDCG@10",
        ylabel="NDCG@10",
        out_path=results_root / "beauty" / "ablation_ndcg10_beauty.png",
    )
