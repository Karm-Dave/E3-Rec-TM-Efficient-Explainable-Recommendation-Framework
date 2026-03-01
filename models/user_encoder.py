import torch
import torch.nn as nn

from models.sparse_transformer import SparseTransformerEncoder


class UserEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        ff_dim: int,
        n_layers: int,
        max_seq_len: int,
        dropout: float,
        window_size: int,
    ):
        super().__init__()
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)
        self.encoder = SparseTransformerEncoder(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            ff_dim=ff_dim,
            n_layers=n_layers,
            dropout=dropout,
            window_size=window_size,
        )
        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(self, sequence_embeddings: torch.Tensor, sequence_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = sequence_embeddings.shape
        positions = torch.arange(seq_len, device=sequence_embeddings.device).unsqueeze(0).expand(batch_size, -1)
        x = sequence_embeddings + self.position_embedding(positions)
        key_padding_mask = ~sequence_mask.bool()
        hidden = self.encoder(x, key_padding_mask=key_padding_mask)

        lengths = sequence_mask.sum(dim=1).long().clamp(min=1) - 1
        batch_indices = torch.arange(batch_size, device=sequence_embeddings.device)
        user_embeddings = hidden[batch_indices, lengths]
        return self.output_norm(user_embeddings), hidden
