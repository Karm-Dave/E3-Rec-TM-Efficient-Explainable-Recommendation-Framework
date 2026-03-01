from pathlib import Path

from main import _export_main_table
from utils.config import load_config, save_json
from visualization.visualization import generate_required_plots


def _load_summary(path: Path) -> dict:
    import json

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    config = load_config("configs/config.yaml")
    run_outputs = {"beauty": {}, "ml1m": {}}

    beauty_variants = ["gru4rec", "sasrec", "lightgcn", "dense_baseline", "FULL", "NO_GNN", "NO_ROUTER", "NO_META", "SEQ_ONLY", "NO_IB"]
    ml_variants = ["gru4rec", "sasrec", "lightgcn", "dense_baseline", "FULL"]

    for variant in beauty_variants:
        path = Path(config["output"]["results_root"]) / "beauty" / variant / "summary.json"
        run_outputs["beauty"][variant] = _load_summary(path)
    for variant in ml_variants:
        path = Path(config["output"]["results_root"]) / "ml1m" / variant / "summary.json"
        run_outputs["ml1m"][variant] = _load_summary(path)

    _export_main_table(config, run_outputs)
    generate_required_plots(config, run_outputs)
    save_json(run_outputs, Path(config["output"]["tables_root"]) / "all_run_metrics.json")
    print("Reports generated.")


if __name__ == "__main__":
    main()
