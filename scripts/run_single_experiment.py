import argparse
from pathlib import Path

from training.trainer import Trainer
from utils.config import load_config, resolve_device, save_json, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one experiment variant.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--dataset", type=str, required=True, choices=["beauty", "ml1m"])
    parser.add_argument("--model", type=str, required=True, choices=["gru4rec", "sasrec", "lightgcn", "dense_baseline", "e3_rectm"])
    parser.add_argument("--variant", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config["runtime"]["seed"]), bool(config["runtime"]["deterministic"]))
    device = resolve_device(str(config["runtime"]["device"]))
    print("=" * 80)
    print(
        f"Running dataset={args.dataset} | model={args.model} | variant={args.variant} | "
        f"device={device} | seed={config['runtime']['seed']}"
    )
    print("=" * 80)

    trainer = Trainer(config=config, dataset_name=args.dataset, device=device)
    summary = trainer.run_single(model_name=args.model, variant_name=args.variant)

    out_path = Path(config["output"]["results_root"]) / args.dataset / args.variant / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(summary, out_path)
    print(
        f"{args.dataset}/{args.variant} -> "
        f"HR@10={summary['HR@10']:.4f}, NDCG@10={summary['NDCG@10']:.4f}, MRR@10={summary['MRR@10']:.4f}"
    )


if __name__ == "__main__":
    main()
