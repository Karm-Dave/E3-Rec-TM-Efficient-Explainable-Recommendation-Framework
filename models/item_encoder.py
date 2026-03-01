import torch
import torch.nn as nn


class ItemEncoder(nn.Module):
    def __init__(self, num_items: int, embedding_dim: int, dropout: float = 0.1):
        super().__init__()
        self.num_items = num_items
        self.embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.projection = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(item_ids)
        return self.projection(emb)

    def augment(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.forward(item_ids))

    def full_item_matrix(self) -> torch.Tensor:
        ids = torch.arange(self.num_items + 1, device=self.embedding.weight.device)
        return self.forward(ids)
