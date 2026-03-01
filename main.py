import argparse
from datetime import datetime
from pathlib import Path

from training.trainer import Trainer
from utils.config import load_config, resolve_device, save_config, save_json, seed_everything
from utils.preprocess import preprocess_amazon


def _processed_artifacts_exist(processed_dir: str) -> bool:
    base = Path(processed_dir)
    needed = ["id_maps.pkl", "sequences.pkl", "train.pkl", "val.pkl", "test.pkl"]
    return all((base / name).exists() for name in needed)


def _build_claim_report(summary: dict) -> dict:
    main = summary["main"]
    report = {
        "claim_1_compute_efficient_framework": {
            "implemented_components": [
                "contrastive item pretraining",
                "sparse transformer user encoder",
                "adaptive mutual-information router",
            ],
            "evidence": {
                "pretraining_loss": main["pretrain"]["contrastive_pretrain_loss"],
                "num_parameters": main["num_parameters"],
            },
        },
        "claim_2_information_bottleneck_objective": {
            "implemented": True,
            "ib_terms": ["ranking", "kl", "mi_proxy", "route_entropy"],
            "special_case_support_in_code": [
                "beta=alpha=gamma=0 gives pure ranking objective",
                "non-zero beta/alpha/gamma enables compression + MI routing objective",
            ],
        },
        "claim_3_gnn_and_meta_adapter_for_cold_start": {
            "implemented_components": ["lightweight gnn", "meta adapter"],
            "enabled_in_main_run": {
                "use_gnn": main["config"]["model"]["use_gnn"],
                "use_meta_adapter": main["config"]["model"]["use_meta_adapter"],
            },
        },
        "claim_4_efficiency_tradeoff": summary.get("comparison", {}),
        "note": "Kaggle GPU reproducibility is supported by device config and deterministic seeds; this run may execute on CPU if GPU is unavailable.",
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate E3-Rec-TM+.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--force-preprocess", action="store_true", help="Force regeneration of processed artifacts.")
    parser.add_argument("--run-tag", type=str, default="", help="Optional folder suffix for results.")
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(int(config["runtime"]["seed"]), bool(config["runtime"]["deterministic"]))
    device = resolve_device(str(config["runtime"]["device"]))

    needs_preprocess = args.force_preprocess or bool(config["training"]["run_preprocess"]) or (
        not _processed_artifacts_exist(config["data"]["processed_dir"])
    )
    preprocess_stats = {}
    if needs_preprocess:
        preprocess_stats = preprocess_amazon(config)

    trainer = Trainer(config=config, device=device)
    summary = trainer.run()
    summary["device_used"] = str(device)
    summary["preprocess_stats"] = preprocess_stats

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{timestamp}_{args.run_tag}" if args.run_tag else timestamp
    result_dir = Path(config["output"]["results_dir"]) / run_name
    result_dir.mkdir(parents=True, exist_ok=True)

    save_config(config, result_dir / "config_snapshot.yaml")
    save_json(summary, result_dir / "summary.json")
    save_json(_build_claim_report(summary), result_dir / "claim_report.json")

    latest_dir = Path(config["output"]["results_dir"]) / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    save_json(summary, latest_dir / "summary.json")
    save_json(_build_claim_report(summary), latest_dir / "claim_report.json")

    print(f"Run complete. Results stored in: {result_dir}")


if __name__ == "__main__":
    main()
