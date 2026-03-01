import torch

from losses.ranking import RankingLoss


class InformationBottleneckLoss:
    """
    IB objective:
        L = L_rank + beta * KL(q(z|x) || p(z)) - alpha * MI_proxy(z, y) - gamma * H(route)

    Special-case interpretations:
        beta=alpha=gamma=0 => pure ranking baseline (RecFormer-style objective family).
        beta>0 with contrastive pretraining and routing enabled => unified compressed objective
        approximating UniSRec-style robust representation learning in this implementation.
    """

    def __init__(
        self,
        ranking_type: str,
        ranking_temperature: float,
        beta_kl: float,
        alpha_mi: float,
        gamma_route: float,
    ):
        self.ranking = RankingLoss(ranking_type, ranking_temperature)
        self.beta_kl = beta_kl
        self.alpha_mi = alpha_mi
        self.gamma_route = gamma_route

    @staticmethod
    def kl_to_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()

    @staticmethod
    def mutual_information_proxy(pos_logits: torch.Tensor, neg_logits: torch.Tensor) -> torch.Tensor:
        return pos_logits.mean() - neg_logits.mean()

    def __call__(
        self,
        pos_logits: torch.Tensor,
        neg_logits: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        route_entropy: torch.Tensor,
    ) -> dict:
        rank_loss = self.ranking(pos_logits, neg_logits)
        kl = self.kl_to_standard_normal(mu, logvar)
        mi_proxy = self.mutual_information_proxy(pos_logits, neg_logits)

        total = rank_loss + self.beta_kl * kl - self.alpha_mi * mi_proxy - self.gamma_route * route_entropy
        return {
            "total": total,
            "ranking": rank_loss.detach(),
            "kl": kl.detach(),
            "mi_proxy": mi_proxy.detach(),
            "route_entropy": route_entropy.detach(),
        }
