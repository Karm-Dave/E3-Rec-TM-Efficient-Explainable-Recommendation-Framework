import torch
import torch.nn as nn


class DotProductPredictor(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, user_embeddings: torch.Tensor, item_embeddings: torch.Tensor) -> torch.Tensor:
        return user_embeddings @ item_embeddings.T
