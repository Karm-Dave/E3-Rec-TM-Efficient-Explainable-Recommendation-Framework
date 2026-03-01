import torch


def hit_rate_at_k(scores: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    k_eff = min(k, scores.size(1))
    topk = scores.topk(k_eff, dim=1).indices
    hits = (topk == targets.unsqueeze(1)).any(dim=1).float().mean()
    return float(hits.item())


def ndcg_at_k(scores: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    k_eff = min(k, scores.size(1))
    topk = scores.topk(k_eff, dim=1).indices
    matches = (topk == targets.unsqueeze(1)).float()
    ranks = torch.arange(2, k_eff + 2, device=scores.device, dtype=torch.float32)
    discounts = 1.0 / torch.log2(ranks)
    dcg = (matches * discounts.unsqueeze(0)).sum(dim=1)
    return float(dcg.mean().item())


def mrr_at_k(scores: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    k_eff = min(k, scores.size(1))
    topk = scores.topk(k_eff, dim=1).indices
    matches = (topk == targets.unsqueeze(1)).float()
    reciprocal = torch.zeros(scores.size(0), device=scores.device)
    for idx in range(k_eff):
        reciprocal = torch.where(
            (matches[:, idx] > 0) & (reciprocal == 0),
            torch.tensor(1.0 / (idx + 1), device=scores.device),
            reciprocal,
        )
    return float(reciprocal.mean().item())
