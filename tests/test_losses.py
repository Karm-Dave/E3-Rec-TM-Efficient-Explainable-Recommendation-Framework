import torch

from losses.contrastive import info_nce_loss
from losses.info_bottleneck import InformationBottleneckLoss


def test_info_nce_positive_scalar():
    x = torch.randn(8, 32)
    y = x + 0.01 * torch.randn(8, 32)
    loss = info_nce_loss(x, y, temperature=0.2)
    assert loss.item() > 0.0


def test_ib_reduces_to_ranking_when_coefficients_zero():
    criterion = InformationBottleneckLoss(
        ranking_type="sampled_softmax",
        ranking_temperature=1.0,
        beta_kl=0.0,
        alpha_mi=0.0,
        gamma_route=0.0,
    )
    pos = torch.tensor([2.0, 1.5])
    neg = torch.tensor([[0.5, 0.2], [0.3, 0.1]])
    mu = torch.zeros(2, 4)
    logvar = torch.zeros(2, 4)
    route_entropy = torch.tensor(0.25)
    out = criterion(pos, neg, mu, logvar, route_entropy)
    assert torch.isclose(out["total"], out["ranking"])
