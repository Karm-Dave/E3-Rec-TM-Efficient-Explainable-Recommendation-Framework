import torch

from models.registry import build_model


def _config():
    return {
        "model": {
            "embedding_dim": 16,
            "hidden_dim": 16,
            "num_layers": 2,
            "n_layers": 2,
            "dropout": 0.1,
            "max_seq_len": 10,
            "n_heads": 4,
            "ff_dim": 32,
            "sparse_window_size": 5,
            "gnn_layers": 1,
            "gnn_dropout": 0.1,
            "adapter_hidden_dim": 8,
            "mi_router_hidden_dim": 8,
            "use_gnn": True,
            "use_meta_adapter": True,
            "use_mi_router": True,
        },
        "preprocess": {"max_seq_len": 10},
        "losses": {
            "ranking_type": "sampled_softmax",
            "temperature": 0.2,
            "beta_kl": 0.01,
            "alpha_mi": 0.02,
            "gamma_route": 0.005,
            "contrastive_temperature": 0.2,
        },
    }


def test_model_registry_forward_shapes():
    cfg = _config()
    num_items = 30
    freq = torch.ones(num_items + 1)
    idx = torch.arange(num_items + 1)
    adjacency = torch.sparse_coo_tensor(torch.stack([idx, idx], dim=0), torch.ones(num_items + 1), (num_items + 1, num_items + 1))

    histories = torch.randint(1, num_items + 1, size=(4, 10))
    mask = torch.ones(4, 10, dtype=torch.bool)
    positives = torch.randint(1, num_items + 1, size=(4,))
    negatives = torch.randint(1, num_items + 1, size=(4, 6))

    for name in ["gru4rec", "sasrec", "lightgcn", "dense_baseline", "e3_rectm"]:
        model, _ = build_model(name, num_items, freq, adjacency, cfg, ablation_name="FULL" if name == "e3_rectm" else None)
        out = model(histories, mask, positives, negatives)
        assert out["pos_logits"].shape == (4,)
        assert out["neg_logits"].shape == (4, 6)
        scores = model.score_all(histories, mask)
        assert scores.shape == (4, num_items)
