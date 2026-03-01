from copy import deepcopy

import torch

from models.dense_baseline import DenseBaselineRec
from models.e3_rectm import E3RecTM
from models.gru4rec import GRU4Rec
from models.lightgcn_rec import LightGCNRec
from models.sasrec import SASRec


def build_model(
    model_name: str,
    num_items: int,
    item_frequencies: torch.Tensor,
    adjacency: torch.Tensor,
    config: dict,
    ablation_name: str | None = None,
) -> tuple[torch.nn.Module, dict]:
    model_cfg = config["model"]
    loss_cfg = deepcopy(config["losses"])
    metadata = {
        "use_info_bottleneck": model_name == "e3_rectm",
        "use_contrastive_pretrain": model_name == "e3_rectm",
        "loss_config": loss_cfg,
    }

    if model_name == "gru4rec":
        model = GRU4Rec(
            num_items=num_items,
            embedding_dim=int(model_cfg["embedding_dim"]),
            hidden_dim=int(model_cfg["hidden_dim"]),
            num_layers=int(model_cfg["num_layers"]),
            dropout=float(model_cfg["dropout"]),
        )
        metadata["use_info_bottleneck"] = False
        metadata["use_contrastive_pretrain"] = False
        return model, metadata

    if model_name == "sasrec":
        model = SASRec(
            num_items=num_items,
            embedding_dim=int(model_cfg["embedding_dim"]),
            num_heads=int(model_cfg["n_heads"]),
            ff_dim=int(model_cfg["ff_dim"]),
            num_layers=int(model_cfg["num_layers"]),
            max_seq_len=int(model_cfg["max_seq_len"]),
            dropout=float(model_cfg["dropout"]),
        )
        metadata["use_info_bottleneck"] = False
        metadata["use_contrastive_pretrain"] = False
        return model, metadata

    if model_name == "lightgcn":
        model = LightGCNRec(
            num_items=num_items,
            embedding_dim=int(model_cfg["embedding_dim"]),
            n_layers=int(model_cfg["num_layers"]),
            adjacency=adjacency,
        )
        metadata["use_info_bottleneck"] = False
        metadata["use_contrastive_pretrain"] = False
        return model, metadata

    if model_name == "dense_baseline":
        model = DenseBaselineRec(
            num_items=num_items,
            embedding_dim=int(model_cfg["embedding_dim"]),
            hidden_dim=int(model_cfg["hidden_dim"]),
            dropout=float(model_cfg["dropout"]),
        )
        metadata["use_info_bottleneck"] = False
        metadata["use_contrastive_pretrain"] = False
        return model, metadata

    if model_name != "e3_rectm":
        raise ValueError(f"Unknown model_name: {model_name}")

    e3_cfg = deepcopy(config)
    if ablation_name == "NO_GNN":
        e3_cfg["model"]["use_gnn"] = False
    elif ablation_name == "NO_ROUTER":
        e3_cfg["model"]["use_mi_router"] = False
    elif ablation_name == "NO_META":
        e3_cfg["model"]["use_meta_adapter"] = False
    elif ablation_name == "SEQ_ONLY":
        e3_cfg["model"]["use_gnn"] = False
        e3_cfg["model"]["use_mi_router"] = False
        e3_cfg["model"]["use_meta_adapter"] = False
    elif ablation_name == "NO_IB":
        e3_cfg["losses"]["beta_kl"] = 0.0
        e3_cfg["losses"]["alpha_mi"] = 0.0
        e3_cfg["losses"]["gamma_route"] = 0.0
        metadata["loss_config"] = deepcopy(e3_cfg["losses"])
    elif ablation_name in (None, "FULL"):
        pass
    else:
        raise ValueError(f"Unknown ablation_name: {ablation_name}")

    model = E3RecTM(
        num_items=num_items,
        item_frequencies=item_frequencies,
        adjacency=adjacency,
        config=e3_cfg,
    )
    metadata["loss_config"] = deepcopy(e3_cfg["losses"])
    return model, metadata
