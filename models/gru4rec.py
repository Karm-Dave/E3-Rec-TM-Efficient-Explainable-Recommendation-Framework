import torch
import torch.nn as nn


def _last_valid_indices(mask: torch.Tensor) -> torch.Tensor:
    seq_len = mask.size(1)
    rev_first_one = torch.argmax(mask.flip(dims=[1]).long(), dim=1)
    return (seq_len - 1) - rev_first_one


class GRU4Rec(nn.Module):
    def __init__(self, num_items: int, embedding_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.proj = nn.Linear(hidden_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.num_items = num_items

    def _item_matrix(self) -> torch.Tensor:
        return self.embedding.weight

    def encode_user(self, histories: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(histories))
        out, _ = self.gru(emb)
        idx = _last_valid_indices(history_mask)
        batch_idx = torch.arange(histories.size(0), device=histories.device)
        state = out[batch_idx, idx]
        return self.proj(state)

    def forward(self, histories: torch.Tensor, history_mask: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor) -> dict:
        user_repr = self.encode_user(histories, history_mask)
        item_matrix = self._item_matrix()
        pos_emb = item_matrix[positives]
        neg_emb = item_matrix[negatives]
        pos_logits = (user_repr * pos_emb).sum(dim=-1)
        neg_logits = torch.einsum("bd,bnd->bn", user_repr, neg_emb)
        return {"pos_logits": pos_logits, "neg_logits": neg_logits}

    def score_all(self, histories: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        user_repr = self.encode_user(histories, history_mask)
        return user_repr @ self._item_matrix()[1:].T
