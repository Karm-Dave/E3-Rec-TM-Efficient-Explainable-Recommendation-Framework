import torch

from models.e3_rectm import E3RecTM


def test_e3_model_forward_shapes():
    config = {
        "preprocess": {"max_seq_len": 6},
        "model": {
            "embedding_dim": 16,
            "dropout": 0.1,
            "n_heads": 4,
            "ff_dim": 32,
            "n_layers": 1,
            "sparse_window_size": 3,
            "gnn_layers": 1,
            "gnn_dropout": 0.1,
            "adapter_hidden_dim": 8,
            "mi_router_hidden_dim": 8,
            "use_gnn": True,
            "use_meta_adapter": True,
            "use_mi_router": True,
        },
    }
    num_items = 20
    item_freq = torch.ones(num_items + 1)
    idx = torch.arange(num_items + 1)
    indices = torch.stack([idx, idx], dim=0)
    values = torch.ones(num_items + 1)
    adjacency = torch.sparse_coo_tensor(indices, values, size=(num_items + 1, num_items + 1))

    model = E3RecTM(num_items=num_items, item_frequencies=item_freq, adjacency=adjacency, config=config)
    histories = torch.randint(1, num_items + 1, size=(4, 6))
    mask = torch.ones(4, 6, dtype=torch.bool)
    positives = torch.randint(1, num_items + 1, size=(4,))
    negatives = torch.randint(1, num_items + 1, size=(4, 5))

    out = model(histories, mask, positives, negatives)
    assert out["pos_logits"].shape == (4,)
    assert out["neg_logits"].shape == (4, 5)
