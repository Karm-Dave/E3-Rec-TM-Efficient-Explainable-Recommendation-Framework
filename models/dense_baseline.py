import torch
import torch.nn as nn


class DenseBaselineRec(nn.Module):
    def __init__(self, num_items: int, embedding_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.float().unsqueeze(-1)
        summed = (x * weights).sum(dim=1)
        denom = weights.sum(dim=1).clamp(min=1.0)
        return summed / denom

    def encode_user(self, histories: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        hist_emb = self.embedding(histories)
        pooled = self._masked_mean(hist_emb, history_mask)
        return self.mlp(pooled)

    def forward(self, histories: torch.Tensor, history_mask: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor) -> dict:
        user_repr = self.encode_user(histories, history_mask)
        item_matrix = self.embedding.weight
        pos_emb = item_matrix[positives]
        neg_emb = item_matrix[negatives]
        pos_logits = (user_repr * pos_emb).sum(dim=-1)
        neg_logits = torch.einsum("bd,bnd->bn", user_repr, neg_emb)
        return {"pos_logits": pos_logits, "neg_logits": neg_logits}

    def score_all(self, histories: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        user_repr = self.encode_user(histories, history_mask)
        return user_repr @ self.embedding.weight[1:].T
