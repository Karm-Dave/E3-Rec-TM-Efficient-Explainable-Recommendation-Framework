import torch
import torch.nn as nn


def _last_valid_indices(mask: torch.Tensor) -> torch.Tensor:
    seq_len = mask.size(1)
    rev_first_one = torch.argmax(mask.flip(dims=[1]).long(), dim=1)
    return (seq_len - 1) - rev_first_one


class SASRec(nn.Module):
    def __init__(
        self,
        num_items: int,
        embedding_dim: int,
        num_heads: int,
        ff_dim: int,
        num_layers: int,
        max_seq_len: int,
        dropout: float,
    ):
        super().__init__()
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_seq_len, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.num_items = num_items

    def _build_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1)

    def _item_matrix(self) -> torch.Tensor:
        return self.item_embedding.weight

    def encode_user(self, histories: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = histories.shape
        pos = torch.arange(seq_len, device=histories.device).unsqueeze(0).expand(batch_size, -1)
        x = self.item_embedding(histories) + self.pos_embedding(pos)
        x = self.dropout(x)
        key_padding_mask = ~history_mask.bool()
        causal_mask = self._build_causal_mask(seq_len, histories.device)
        hidden = self.encoder(x, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        hidden = hidden.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        idx = _last_valid_indices(history_mask)
        batch_idx = torch.arange(batch_size, device=histories.device)
        return hidden[batch_idx, idx]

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
