import torch
import torch.nn.functional as F


def info_nce_loss(view_a: torch.Tensor, view_b: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    z_a = F.normalize(view_a, dim=-1)
    z_b = F.normalize(view_b, dim=-1)
    logits = (z_a @ z_b.T) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_ab = F.cross_entropy(logits, labels)
    loss_ba = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_ab + loss_ba)
