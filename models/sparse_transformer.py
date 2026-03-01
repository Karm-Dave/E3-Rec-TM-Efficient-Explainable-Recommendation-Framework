import torch
import torch.nn as nn


def build_sparse_causal_mask(seq_len: int, window_size: int, device: torch.device) -> torch.Tensor:
    mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
    for query_idx in range(seq_len):
        start = max(0, query_idx - window_size + 1)
        end = query_idx + 1
        mask[query_idx, start:end] = False
    return mask


class SparseTransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_out, _ = self.attn(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        # Fully-masked query rows can yield NaNs in attention output; sanitize in-place.
        attn_out = torch.nan_to_num(attn_out, nan=0.0, posinf=0.0, neginf=0.0)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x


class SparseTransformerEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        n_layers: int,
        dropout: float,
        window_size: int,
    ):
        super().__init__()
        self.window_size = window_size
        self.blocks = nn.ModuleList(
            [
                SparseTransformerBlock(embed_dim=embed_dim, num_heads=num_heads, ff_dim=ff_dim, dropout=dropout)
                for _ in range(n_layers)
            ]
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = x.size(1)
        attn_mask = build_sparse_causal_mask(seq_len, self.window_size, x.device)
        out = x
        for block in self.blocks:
            out = block(out, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
            if key_padding_mask is not None:
                # Keep padded token states as exact zeros so they cannot contaminate later layers.
                out = out.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return out
