import torch

from models.sparse_transformer import SparseTransformerEncoder, build_sparse_causal_mask


def test_sparse_causal_mask_respects_window():
    mask = build_sparse_causal_mask(seq_len=6, window_size=2, device=torch.device("cpu"))
    # Position 5 can attend to 4 and 5 only.
    assert mask[5, 3].item() is True
    assert mask[5, 4].item() is False
    assert mask[5, 5].item() is False


def test_sparse_transformer_output_shape():
    encoder = SparseTransformerEncoder(
        embed_dim=16,
        num_heads=4,
        ff_dim=32,
        n_layers=2,
        dropout=0.1,
        window_size=3,
    )
    x = torch.randn(4, 10, 16)
    mask = torch.zeros(4, 10, dtype=torch.bool)
    out = encoder(x, key_padding_mask=mask)
    assert out.shape == x.shape
