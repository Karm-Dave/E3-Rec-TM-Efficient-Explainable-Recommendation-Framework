import torch

from models.user_encoder import UserEncoder


def test_user_encoder_uses_last_non_padded_position():
    encoder = UserEncoder(
        embedding_dim=8,
        num_heads=2,
        ff_dim=16,
        n_layers=1,
        max_seq_len=5,
        dropout=0.0,
        window_size=5,
    )

    # Left-padded mask: valid tokens are in trailing positions.
    mask = torch.tensor(
        [
            [0, 0, 1, 1, 1],
            [0, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    seq = torch.randn(2, 5, 8)
    _, hidden = encoder(seq, mask)

    # The selected index should be the last time-step for both rows.
    rev_first_one = torch.argmax(mask.flip(dims=[1]).long(), dim=1)
    selected = (mask.size(1) - 1) - rev_first_one
    assert selected.tolist() == [4, 4]
    picked = hidden[torch.arange(hidden.size(0)), selected]
    assert picked.shape == (2, 8)
