from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from losses.contrastive import info_nce_loss
from losses.info_bottleneck import InformationBottleneckLoss
from losses.ranking import RankingLoss
from models.registry import build_model
from training.evaluator import evaluate_ranking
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
    def __init__(self, config: dict, dataset_name: str, device: torch.device):
        self.config = config
        self.dataset_name = dataset_name
        self.device = device

        processed = load_processed_data(config["data"]["processed_root"], dataset_name=dataset_name)
        self.id_maps = processed["id_maps"]
        self.sequences = processed["sequences"]
        self.train_data = processed["train"]
        self.val_data = processed["val"]
        self.test_data = processed["test"]
        self.stats = processed["stats"]

        self.num_items = int(self.id_maps["num_items"])
        self.max_seq_len = int(config["model"]["max_seq_len"])
        self.ks = [int(k) for k in config["evaluation"]["ks"]]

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

        self.checkpoint_root = Path(config["output"]["checkpoint_root"]) / dataset_name
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)

    def _build_loader(self) -> DataLoader:
        dataset = SequenceTrainDataset(self.train_data, max_seq_len=self.max_seq_len)
        return DataLoader(
            dataset,
            batch_size=int(self.config["training"]["batch_size"]),
            shuffle=True,
            num_workers=0,
            collate_fn=lambda rows: _collate_rows(rows, self.max_seq_len, self.device),
        )

    def _contrastive_pretrain(self, model: torch.nn.Module) -> None:
        pre_epochs = int(self.config["training"]["contrastive_pretrain_epochs"])
        if pre_epochs <= 0:
            return
        if not hasattr(model, "item_encoder"):
            return

        print(
            f"[{self.dataset_name}] contrastive pretrain: epochs={pre_epochs}, "
            f"batch_size={int(self.config['training']['contrastive_batch_size'])}"
        )
        optimizer = torch.optim.Adam(
            model.item_encoder.parameters(),
            lr=float(self.config["training"]["learning_rate"]),
            weight_decay=float(self.config["training"]["weight_decay"]),
        )
        item_ids = torch.arange(1, self.num_items + 1, device=self.device)
        batch_size = int(self.config["training"]["contrastive_batch_size"])
        temp = float(self.config["losses"]["contrastive_temperature"])

        model.train()
        for _ in tqdm(range(pre_epochs), desc=f"{self.dataset_name} contrastive", unit="epoch", leave=False):
            perm = item_ids[torch.randperm(item_ids.size(0), device=self.device)]
            for start in tqdm(range(0, perm.size(0), batch_size), desc="contrastive batch", unit="batch", leave=False):
                batch = perm[start : start + batch_size]
                view_a = model.item_encoder.augment(batch)
                view_b = model.item_encoder.augment(batch)
                loss = info_nce_loss(view_a, view_b, temperature=temp)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    def _objective(self, metadata: dict):
        if metadata["use_info_bottleneck"]:
            loss_cfg = metadata["loss_config"]
            return InformationBottleneckLoss(
                ranking_type=str(loss_cfg["ranking_type"]),
                ranking_temperature=float(loss_cfg["temperature"]),
                beta_kl=float(loss_cfg["beta_kl"]),
                alpha_mi=float(loss_cfg["alpha_mi"]),
                gamma_route=float(loss_cfg["gamma_route"]),
            )
        return RankingLoss(
            ranking_type=str(self.config["losses"]["ranking_type"]),
            temperature=float(self.config["losses"]["temperature"]),
        )

    def run_single(self, model_name: str, variant_name: str) -> dict:
        model, metadata = build_model(
            model_name=model_name,
            num_items=self.num_items,
            item_frequencies=self.item_frequencies,
            adjacency=self.adjacency,
            config=self.config,
            ablation_name=variant_name if model_name == "e3_rectm" else None,
        )
        model = model.to(self.device)

        if metadata["use_contrastive_pretrain"]:
            self._contrastive_pretrain(model)

        objective = self._objective(metadata)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(self.config["training"]["learning_rate"]),
            weight_decay=float(self.config["training"]["weight_decay"]),
        )
        train_loader = self._build_loader()

        best_ckpt = self.checkpoint_root / f"{variant_name}.pt"
        best_metric = -1.0
        best_epoch = -1
        no_improve = 0
        patience = int(self.config["training"]["patience"])
        max_epochs = int(self.config["training"]["epochs"])
        early_metric = str(self.config["training"]["early_stopping_metric"])
        print(
            f"[{self.dataset_name}/{variant_name}] training start | model={model_name} | "
            f"epochs={max_epochs} | batch_size={int(self.config['training']['batch_size'])}"
        )

        epoch_bar = tqdm(range(max_epochs), desc=f"{self.dataset_name}/{variant_name}", unit="epoch")
        for epoch in epoch_bar:
            model.train()
            batch_bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{max_epochs}", unit="batch", leave=False)
            last_loss = 0.0
            for step, batch in enumerate(batch_bar, start=1):
                positives = batch["targets"]
                negatives = _sample_negatives(
                    positives=positives,
                    num_items=self.num_items,
                    num_negatives=int(self.config["training"]["num_negatives"]),
                )
                out = model(
                    histories=batch["histories"],
                    history_mask=batch["mask"],
                    positives=positives,
                    negatives=negatives,
                )
                if metadata["use_info_bottleneck"]:
                    losses = objective(
                        pos_logits=out["pos_logits"],
                        neg_logits=out["neg_logits"],
                        mu=out["mu"],
                        logvar=out["logvar"],
                        route_entropy=out["route_entropy"],
                    )
                    loss = losses["total"]
                else:
                    loss = objective(out["pos_logits"], out["neg_logits"])

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(self.config["training"]["gradient_clip"]))
                optimizer.step()
                last_loss = float(loss.item())
                if step % 50 == 0:
                    batch_bar.set_postfix(loss=f"{last_loss:.4f}")

            val_metrics = evaluate_ranking(
                model=model,
                dataset=self.val_data,
                num_items=self.num_items,
                max_seq_len=self.max_seq_len,
                batch_size=int(self.config["evaluation"]["batch_size"]),
                k_values=self.ks,
                device=self.device,
            )
            metric_value = float(val_metrics.get(early_metric, 0.0))
            if metric_value > best_metric:
                best_metric = metric_value
                best_epoch = epoch
                no_improve = 0
                torch.save({"model_state_dict": model.state_dict()}, best_ckpt)
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(
                        f"[{self.dataset_name}/{variant_name}] early stop at epoch {epoch + 1} "
                        f"(best {early_metric}={best_metric:.4f} @ epoch {best_epoch + 1})"
                    )
                    break
            epoch_bar.set_postfix(
                val=f"{metric_value:.4f}",
                best=f"{best_metric:.4f}",
                loss=f"{last_loss:.4f}",
            )
            print(
                f"[{self.dataset_name}/{variant_name}] epoch {epoch + 1}/{max_epochs} | "
                f"loss={last_loss:.4f} | val_{early_metric}={metric_value:.4f} | best={best_metric:.4f}"
            )

        checkpoint = torch.load(best_ckpt, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_metrics = evaluate_ranking(
            model=model,
            dataset=self.test_data,
            num_items=self.num_items,
            max_seq_len=self.max_seq_len,
            batch_size=int(self.config["evaluation"]["batch_size"]),
            k_values=self.ks,
            device=self.device,
        )
        print(
            f"[{self.dataset_name}/{variant_name}] test | HR@10={test_metrics.get('HR@10', 0.0):.4f} | "
            f"NDCG@10={test_metrics.get('NDCG@10', 0.0):.4f} | MRR@10={test_metrics.get('MRR@10', 0.0):.4f}"
        )

        return {
            "HR@5": float(test_metrics.get("HR@5", 0.0)),
            "HR@10": float(test_metrics.get("HR@10", 0.0)),
            "HR@20": float(test_metrics.get("HR@20", 0.0)),
            "NDCG@5": float(test_metrics.get("NDCG@5", 0.0)),
            "NDCG@10": float(test_metrics.get("NDCG@10", 0.0)),
            "NDCG@20": float(test_metrics.get("NDCG@20", 0.0)),
            "MRR@10": float(test_metrics.get("MRR@10", 0.0)),
            "InferenceLatency_ms": float(test_metrics.get("inference_ms_per_batch", 0.0)),
            "NumUsers": int(self.stats["num_users"]),
            "NumItems": int(self.stats["num_items"]),
            "AvgSeqLen": float(self.stats["avg_seq_len"]),
            "BestEpoch": int(best_epoch),
        }
