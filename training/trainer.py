import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from losses.contrastive import info_nce_loss
from losses.info_bottleneck import InformationBottleneckLoss
from models.e3_rectm import E3RecTM
from training.evaluator import evaluate_ranking
from utils.config import deep_update
from utils.graph import build_item_cooccurrence_graph
from utils.preprocess import load_processed_data


class SequenceTrainDataset(Dataset):
    def __init__(self, samples: List[dict], max_seq_len: int):
        self.samples = samples
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        row = self.samples[idx]
        history = row["history"][-self.max_seq_len :]
        return {"history": history, "target": row["target"]}


def _collate_rows(rows: List[dict], max_seq_len: int, device: torch.device) -> Dict[str, torch.Tensor]:
    histories = []
    masks = []
    targets = []
    for row in rows:
        history = row["history"]
        pad = max_seq_len - len(history)
        histories.append([0] * pad + history)
        masks.append([0] * pad + [1] * len(history))
        targets.append(row["target"])
    return {
        "histories": torch.tensor(histories, dtype=torch.long, device=device),
        "mask": torch.tensor(masks, dtype=torch.bool, device=device),
        "targets": torch.tensor(targets, dtype=torch.long, device=device),
    }


def _sample_negatives(positives: torch.Tensor, num_items: int, num_negatives: int) -> torch.Tensor:
    negatives = torch.randint(
        low=1,
        high=num_items + 1,
        size=(positives.size(0), num_negatives),
        device=positives.device,
    )
    clash = negatives.eq(positives.unsqueeze(1))
    while clash.any():
        negatives[clash] = torch.randint(
            low=1,
            high=num_items + 1,
            size=(int(clash.sum().item()),),
            device=positives.device,
        )
        clash = negatives.eq(positives.unsqueeze(1))
    return negatives


class Trainer:
    def __init__(self, config: dict, device: torch.device):
        self.config = config
        self.device = device

        processed = load_processed_data(config["data"]["processed_dir"])
        self.id_maps = processed["id_maps"]
        self.sequences = processed["sequences"]
        self.train_data = processed["train"]
        self.val_data = processed["val"]
        self.test_data = processed["test"]

        self.num_items = int(self.id_maps["num_items"])
        self.max_seq_len = int(config["preprocess"]["max_seq_len"])
        self.k_values = [int(k) for k in config["evaluation"]["k_values"]]

        freq = torch.ones(self.num_items + 1, dtype=torch.float32)
        for item_id, count in self.id_maps["item_frequencies"].items():
            freq[int(item_id)] = float(count)
        self.item_frequencies = freq.to(self.device)

        adjacency = build_item_cooccurrence_graph(
            self.sequences,
            num_items=self.num_items,
            window_size=int(config["preprocess"]["graph_window_size"]),
        )
        self.adjacency = adjacency.to(self.device)

        output_cfg = config["output"]
        self.checkpoint_dir = Path(output_cfg["checkpoint_dir"])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _build_loader(self, batch_size: int) -> DataLoader:
        dataset = SequenceTrainDataset(self.train_data, max_seq_len=self.max_seq_len)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=lambda rows: _collate_rows(rows, self.max_seq_len, self.device),
        )

    @staticmethod
    def _count_parameters(model: torch.nn.Module) -> int:
        return sum(param.numel() for param in model.parameters() if param.requires_grad)

    def _contrastive_pretrain(self, model: E3RecTM, run_cfg: dict) -> Dict[str, float]:
        pre_epochs = int(run_cfg["training"]["contrastive_pretrain_epochs"])
        if pre_epochs <= 0:
            return {"contrastive_pretrain_loss": 0.0}

        batch_size = int(run_cfg["training"]["contrastive_batch_size"])
        lr = float(run_cfg["training"]["learning_rate"])
        temperature = float(run_cfg["losses"]["contrastive_temperature"])
        optimizer = torch.optim.Adam(model.item_encoder.parameters(), lr=lr)

        item_ids = torch.arange(1, self.num_items + 1, device=self.device)
        losses = []
        model.train()
        for _ in range(pre_epochs):
            perm = item_ids[torch.randperm(item_ids.size(0), device=self.device)]
            for start in range(0, perm.size(0), batch_size):
                batch_ids = perm[start : start + batch_size]
                view_a = model.item_encoder.augment(batch_ids)
                view_b = model.item_encoder.augment(batch_ids)
                loss = info_nce_loss(view_a, view_b, temperature=temperature)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
        return {"contrastive_pretrain_loss": float(np.mean(losses)) if losses else 0.0}

    def _train_single(self, run_name: str, config_override: dict | None = None) -> Dict[str, float]:
        run_cfg = deepcopy(self.config)
        if config_override:
            run_cfg = deep_update(run_cfg, config_override)

        model = E3RecTM(
            num_items=self.num_items,
            item_frequencies=self.item_frequencies,
            adjacency=self.adjacency,
            config=run_cfg,
        ).to(self.device)

        train_loader = self._build_loader(batch_size=int(run_cfg["training"]["batch_size"]))
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(run_cfg["training"]["learning_rate"]),
            weight_decay=float(run_cfg["training"]["weight_decay"]),
        )
        objective = InformationBottleneckLoss(
            ranking_type=str(run_cfg["losses"]["ranking_type"]),
            ranking_temperature=float(run_cfg["losses"]["temperature"]),
            beta_kl=float(run_cfg["losses"]["beta_kl"]),
            alpha_mi=float(run_cfg["losses"]["alpha_mi"]),
            gamma_route=float(run_cfg["losses"]["gamma_route"]),
        )

        pretrain_stats = self._contrastive_pretrain(model, run_cfg)
        max_epochs = int(run_cfg["training"]["epochs"])
        patience = int(run_cfg["training"]["early_stopping_patience"])
        num_negatives = int(run_cfg["training"]["num_negatives"])
        grad_clip = float(run_cfg["training"]["grad_clip_norm"])
        eval_batch_size = int(run_cfg["evaluation"]["batch_size"])

        best_key = "HR@10" if 10 in self.k_values else f"HR@{self.k_values[-1]}"
        best_metric = -1.0
        best_epoch = -1
        best_ckpt_path = self.checkpoint_dir / f"{run_name}.pt"
        epochs_no_improve = 0
        epoch_times = []

        for epoch in range(max_epochs):
            model.train()
            running_loss = 0.0
            step_count = 0
            epoch_start = time.perf_counter()

            for batch in train_loader:
                positives = batch["targets"]
                negatives = _sample_negatives(positives, self.num_items, num_negatives=num_negatives)
                out = model(
                    histories=batch["histories"],
                    history_mask=batch["mask"],
                    positives=positives,
                    negatives=negatives,
                )
                losses = objective(
                    pos_logits=out["pos_logits"],
                    neg_logits=out["neg_logits"],
                    mu=out["mu"],
                    logvar=out["logvar"],
                    route_entropy=out["route_entropy"],
                )
                loss = losses["total"]
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

                running_loss += float(loss.item())
                step_count += 1

            epoch_time = time.perf_counter() - epoch_start
            epoch_times.append(epoch_time)

            val_metrics = evaluate_ranking(
                model=model,
                dataset=self.val_data,
                num_items=self.num_items,
                max_seq_len=self.max_seq_len,
                batch_size=eval_batch_size,
                k_values=self.k_values,
                device=self.device,
            )

            metric_value = float(val_metrics.get(best_key, 0.0))
            if metric_value > best_metric:
                best_metric = metric_value
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "run_config": run_cfg,
                        "best_val": best_metric,
                    },
                    best_ckpt_path,
                )
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    break

        checkpoint = torch.load(best_ckpt_path, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_metrics = evaluate_ranking(
            model=model,
            dataset=self.test_data,
            num_items=self.num_items,
            max_seq_len=self.max_seq_len,
            batch_size=eval_batch_size,
            k_values=self.k_values,
            device=self.device,
        )

        return {
            "run_name": run_name,
            "best_val_metric": best_metric,
            "best_val_key": best_key,
            "best_epoch": best_epoch,
            "avg_epoch_seconds": float(np.mean(epoch_times)) if epoch_times else 0.0,
            "train_loss_last_epoch": running_loss / max(step_count, 1),
            "num_parameters": self._count_parameters(model),
            "checkpoint_path": str(best_ckpt_path),
            "pretrain": pretrain_stats,
            "test_metrics": test_metrics,
            "config": run_cfg,
        }

    @staticmethod
    def _tradeoff_score(metrics: Dict[str, float], avg_epoch_seconds: float, num_parameters: int) -> float:
        hr10 = float(metrics.get("HR@10", 0.0))
        ndcg10 = float(metrics.get("NDCG@10", 0.0))
        quality = 0.5 * hr10 + 0.5 * ndcg10
        efficiency_penalty = max(avg_epoch_seconds, 1e-6) * float(np.log10(max(num_parameters, 10)))
        return quality / max(efficiency_penalty, 1e-6)

    def run(self) -> Dict[str, dict]:
        main_result = self._train_single(run_name="e3_rectm_plus")
        output = {"main": main_result}

        if bool(self.config["training"].get("run_baseline_comparison", False)):
            baseline_override = {
                "model": {
                    "embedding_dim": 96,
                    "use_gnn": False,
                    "use_meta_adapter": False,
                    "use_mi_router": False,
                    "n_layers": 3,
                    "ff_dim": 192,
                    "sparse_window_size": int(self.config["preprocess"]["max_seq_len"]),
                },
                "losses": {
                    "beta_kl": 0.0,
                    "alpha_mi": 0.0,
                    "gamma_route": 0.0,
                },
                "training": {
                    "contrastive_pretrain_epochs": 0,
                    "epochs": int(self.config["training"]["baseline_epochs"]),
                },
            }
            baseline_result = self._train_single(run_name="dense_baseline", config_override=baseline_override)
            output["baseline"] = baseline_result

            main_score = self._tradeoff_score(
                main_result["test_metrics"],
                main_result["avg_epoch_seconds"],
                main_result["num_parameters"],
            )
            base_score = self._tradeoff_score(
                baseline_result["test_metrics"],
                baseline_result["avg_epoch_seconds"],
                baseline_result["num_parameters"],
            )
            output["comparison"] = {
                "main_tradeoff_score": main_score,
                "baseline_tradeoff_score": base_score,
                "main_is_better": bool(main_score > base_score),
                "definition": "0.5*(HR@10 + NDCG@10) divided by avg_epoch_seconds*log10(num_parameters)",
            }

        return output
