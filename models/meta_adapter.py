import torch
import torch.nn as nn


class MetaAdapter(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim * 2),
        )

    def forward(self, item_embeddings: torch.Tensor, item_frequencies: torch.Tensor) -> torch.Tensor:
        freq_feat = torch.log1p(item_frequencies.float()).unsqueeze(-1)
        scale_shift = self.mlp(freq_feat)
        scale, shift = torch.chunk(scale_shift, 2, dim=-1)
        return item_embeddings * (1.0 + torch.tanh(scale)) + shift
