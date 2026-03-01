import torch
import torch.nn as nn


class LightGCNRec(nn.Module):
    def __init__(self, num_items: int, embedding_dim: int, n_layers: int, adjacency: torch.Tensor):
        super().__init__()
        self.embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.n_layers = max(int(n_layers), 1)
        self.register_buffer("adjacency", adjacency)

    def _build_item_matrix(self) -> torch.Tensor:
        x = self.embedding.weight
        states = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(self.adjacency, x)
            states.append(x)
        stacked = torch.stack(states, dim=0)
        out = stacked.mean(dim=0)
        out[0] = 0.0
        return out

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.float().unsqueeze(-1)
        summed = (x * weights).sum(dim=1)
        denom = weights.sum(dim=1).clamp(min=1.0)
        return summed / denom

    def encode_user(self, histories: torch.Tensor, history_mask: torch.Tensor, item_matrix: torch.Tensor) -> torch.Tensor:
        return self._masked_mean(item_matrix[histories], history_mask)

    def forward(self, histories: torch.Tensor, history_mask: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor) -> dict:
        item_matrix = self._build_item_matrix()
        user_repr = self.encode_user(histories, history_mask, item_matrix)
        pos_emb = item_matrix[positives]
        neg_emb = item_matrix[negatives]
        pos_logits = (user_repr * pos_emb).sum(dim=-1)
        neg_logits = torch.einsum("bd,bnd->bn", user_repr, neg_emb)
        return {"pos_logits": pos_logits, "neg_logits": neg_logits}

    def score_all(self, histories: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        item_matrix = self._build_item_matrix()
        user_repr = self.encode_user(histories, history_mask, item_matrix)
        return user_repr @ item_matrix[1:].T
