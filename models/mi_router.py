import torch
import torch.nn as nn


class AdaptiveMIRouter(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, sequential_repr: torch.Tensor, graph_repr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gate_logits = self.gate_net(torch.cat([sequential_repr, graph_repr], dim=-1))
        gate = torch.sigmoid(gate_logits)
        fused = gate * sequential_repr + (1.0 - gate) * graph_repr
        eps = 1e-8
        entropy = -(gate * (gate + eps).log() + (1.0 - gate) * (1.0 - gate + eps).log()).mean()
        return fused, gate.squeeze(-1), entropy
