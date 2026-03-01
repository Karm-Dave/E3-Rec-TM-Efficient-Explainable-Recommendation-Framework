import argparse
from pathlib import Path
from typing import Dict, List

from tqdm.auto import tqdm

from training.trainer import Trainer
from utils.config import load_config, resolve_device, save_json, seed_everything
from utils.preprocess import preprocess_all_datasets
from visualization.visualization import generate_required_plots


def _result_path(config: dict, dataset: str, variant: str) -> Path:
    return Path(config["output"]["results_root"]) / dataset / variant / "summary.json"


def _save_run_summary(config: dict, dataset: str, variant: str, summary: dict) -> None:
    path = _result_path(config, dataset, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(summary, path)


def _run_dataset(config: dict, dataset: str, variants: List[dict], device) -> Dict[str, dict]:
    trainer = Trainer(config=config, dataset_name=dataset, device=device)
    outputs: Dict[str, dict] = {}
    bar = tqdm(variants, desc=f"{dataset} variants", unit="run")
    for spec in bar:
        seed_everything(int(config["runtime"]["seed"]), bool(config["runtime"]["deterministic"]))
        print(f"[{dataset}] starting {spec['variant_name']} ({spec['model_name']})")
        summary = trainer.run_single(model_name=spec["model_name"], variant_name=spec["variant_name"])
        outputs[spec["variant_name"]] = summary
        _save_run_summary(config, dataset, spec["variant_name"], summary)
        bar.set_postfix(HR10=f"{summary['HR@10']:.4f}", NDCG10=f"{summary['NDCG@10']:.4f}")
        print(f"[{dataset}] {spec['variant_name']} done: HR@10={summary['HR@10']:.4f}")
    return outputs


def _build_variants(config: dict) -> Dict[str, List[dict]]:
    beauty_variants: List[dict] = []
    for model_name in config["experiments"]["beauty_models"]:
        if model_name == "e3_rectm":
            beauty_variants.append({"model_name": model_name, "variant_name": "FULL"})
        else:
            beauty_variants.append({"model_name": model_name, "variant_name": model_name})
    for ablation_name in config["experiments"]["beauty_ablations"]:
        beauty_variants.append({"model_name": "e3_rectm", "variant_name": ablation_name})

    ml_variants: List[dict] = []
    for model_name in config["experiments"]["ml1m_models"]:
        if model_name == "e3_rectm":
            ml_variants.append({"model_name": model_name, "variant_name": "FULL"})
        else:
            ml_variants.append({"model_name": model_name, "variant_name": model_name})
    return {"beauty": beauty_variants, "ml1m": ml_variants}


def _export_main_table(config: dict, run_outputs: Dict[str, Dict[str, dict]]) -> None:
    model_map = [
        ("gru4rec", "GRU4Rec"),
        ("sasrec", "SASRec"),
        ("lightgcn", "LightGCN"),
        ("dense_baseline", "Dense"),
        ("FULL", "Ours"),
    ]
    rows = []
    for dataset_name, label in [("beauty", "Beauty"), ("ml1m", "ML-1M")]:
        for variant_name, model_label in model_map:
            metrics = run_outputs[dataset_name][variant_name]
            rows.append(
                {
                    "Dataset": label,
                    "Model": model_label,
                    "HR@10": metrics["HR@10"],
                    "NDCG@10": metrics["NDCG@10"],
                    "MRR@10": metrics["MRR@10"],
                }
            )

    tables_root = Path(config["output"]["tables_root"])
    tables_root.mkdir(parents=True, exist_ok=True)
    save_json({"rows": rows}, tables_root / "final_metrics.json")

    md_lines = ["| Dataset | Model | HR@10 | NDCG@10 | MRR@10 |", "| --- | --- | --- | --- | --- |"]
    for row in rows:
        md_lines.append(
            f"| {row['Dataset']} | {row['Model']} | {row['HR@10']:.4f} | {row['NDCG@10']:.4f} | {row['MRR@10']:.4f} |"
        )
    (tables_root / "main_table.md").write_text("\n".join(md_lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run two-dataset benchmark matrix and ablations.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--skip-preprocess", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    seed_everything(int(config["runtime"]["seed"]), bool(config["runtime"]["deterministic"]))
    device = resolve_device(str(config["runtime"]["device"]))
    if not args.skip_preprocess:
        print("Preprocessing datasets: beauty, ml1m")
        preprocess_stats = preprocess_all_datasets(config, datasets=["beauty", "ml1m"])
        save_json(preprocess_stats, Path(config["output"]["tables_root"]) / "preprocess_stats.json")
        print(f"Preprocess done: {preprocess_stats}")

    variants = _build_variants(config)
    print(f"Running Beauty ({len(variants['beauty'])} runs) and ML-1M ({len(variants['ml1m'])} runs)")
    run_outputs = {
        "beauty": _run_dataset(config, "beauty", variants["beauty"], device=device),
        "ml1m": _run_dataset(config, "ml1m", variants["ml1m"], device=device),
    }
    _export_main_table(config, run_outputs)
    generate_required_plots(config=config, run_outputs=run_outputs)
    save_json(run_outputs, Path(config["output"]["tables_root"]) / "all_run_metrics.json")
    print("All experiments finished.")


if __name__ == "__main__":
    main()
