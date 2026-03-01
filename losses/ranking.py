import torch
import torch.nn.functional as F


def bpr_loss(pos_logits: torch.Tensor, neg_logits: torch.Tensor) -> torch.Tensor:
    diff = pos_logits.unsqueeze(1) - neg_logits
    return -F.logsigmoid(diff).mean()


def sampled_softmax_loss(pos_logits: torch.Tensor, neg_logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    logits = torch.cat([pos_logits.unsqueeze(1), neg_logits], dim=1) / temperature
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)


class RankingLoss:
    def __init__(self, ranking_type: str = "sampled_softmax", temperature: float = 1.0):
        self.ranking_type = ranking_type
        self.temperature = temperature

    def __call__(self, pos_logits: torch.Tensor, neg_logits: torch.Tensor) -> torch.Tensor:
        if self.ranking_type == "bpr":
            return bpr_loss(pos_logits, neg_logits)
        return sampled_softmax_loss(pos_logits, neg_logits, self.temperature)
