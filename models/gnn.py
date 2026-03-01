import torch
import torch.nn as nn


class _GraphConvLayer(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.linear = nn.Linear(embedding_dim, embedding_dim, bias=False)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        neigh = torch.sparse.mm(adjacency, x)
        return self.linear(neigh)


class LightweightGNN(nn.Module):
    def __init__(self, embedding_dim: int, n_layers: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([_GraphConvLayer(embedding_dim) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, item_embeddings: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        states = [item_embeddings]
        x = item_embeddings
        for layer in self.layers:
            x = layer(x, adjacency)
            x = self.dropout(torch.relu(x))
            states.append(x)
        stacked = torch.stack(states, dim=0)
        return stacked.mean(dim=0)
