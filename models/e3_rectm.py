import torch
import torch.nn as nn

from models.gnn import LightweightGNN
from models.item_encoder import ItemEncoder
from models.meta_adapter import MetaAdapter
from models.mi_router import AdaptiveMIRouter
from models.predictor import DotProductPredictor
from models.user_encoder import UserEncoder


class E3RecTM(nn.Module):
    def __init__(
        self,
        num_items: int,
        item_frequencies: torch.Tensor,
        adjacency: torch.Tensor,
        config: dict,
    ):
        super().__init__()
        model_cfg = config["model"]
        prep_cfg = config["preprocess"]

        self.num_items = num_items
        self.embedding_dim = int(model_cfg["embedding_dim"])
        self.use_gnn = bool(model_cfg.get("use_gnn", True))
        self.use_meta_adapter = bool(model_cfg.get("use_meta_adapter", True))
        self.use_mi_router = bool(model_cfg.get("use_mi_router", True))

        self.item_encoder = ItemEncoder(
            num_items=num_items,
            embedding_dim=self.embedding_dim,
            dropout=float(model_cfg["dropout"]),
        )
        self.user_encoder = UserEncoder(
            embedding_dim=self.embedding_dim,
            num_heads=int(model_cfg["n_heads"]),
            ff_dim=int(model_cfg["ff_dim"]),
            n_layers=int(model_cfg["n_layers"]),
            max_seq_len=int(prep_cfg["max_seq_len"]),
            dropout=float(model_cfg["dropout"]),
            window_size=int(model_cfg["sparse_window_size"]),
        )
        self.gnn = LightweightGNN(
            embedding_dim=self.embedding_dim,
            n_layers=max(int(model_cfg["gnn_layers"]), 0),
            dropout=float(model_cfg["gnn_dropout"]),
        )
        self.meta_adapter = MetaAdapter(
            embedding_dim=self.embedding_dim,
            hidden_dim=int(model_cfg["adapter_hidden_dim"]),
        )
        self.mi_router = AdaptiveMIRouter(
            embedding_dim=self.embedding_dim,
            hidden_dim=int(model_cfg["mi_router_hidden_dim"]),
        )
        self.predictor = DotProductPredictor()

        self.posterior_mu = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.posterior_logvar = nn.Linear(self.embedding_dim, self.embedding_dim)

        self.register_buffer("item_frequencies", item_frequencies.float())
        self.register_buffer("adjacency", adjacency)

    def build_item_matrix(self) -> torch.Tensor:
        item_matrix = self.item_encoder.full_item_matrix()
        if self.use_gnn:
            item_matrix = self.gnn(item_matrix, self.adjacency)
        if self.use_meta_adapter:
            item_matrix = self.meta_adapter(item_matrix, self.item_frequencies)
        item_matrix[0] = 0.0
        return item_matrix

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.float().unsqueeze(-1)
        summed = (x * weights).sum(dim=1)
        denom = weights.sum(dim=1).clamp(min=1.0)
        return summed / denom

    @staticmethod
    def _reparameterize(mu: torch.Tensor, logvar: torch.Tensor, training: bool) -> torch.Tensor:
        if not training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode_user(
        self,
        histories: torch.Tensor,
        history_mask: torch.Tensor,
        item_matrix: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        seq_emb = item_matrix[histories]
        sequential_repr, _ = self.user_encoder(seq_emb, history_mask)
        graph_repr = self._masked_mean(item_matrix[histories], history_mask)

        if self.use_mi_router:
            fused, gate, route_entropy = self.mi_router(sequential_repr, graph_repr)
        else:
            fused = sequential_repr
            gate = torch.ones(histories.size(0), device=histories.device)
            route_entropy = torch.tensor(0.0, device=histories.device)

        mu = self.posterior_mu(fused)
        logvar = self.posterior_logvar(fused).clamp(min=-6.0, max=2.0)
        z = self._reparameterize(mu, logvar, self.training)
        aux = {"mu": mu, "logvar": logvar, "gate": gate, "route_entropy": route_entropy}
        return z, aux

    def forward(
        self,
        histories: torch.Tensor,
        history_mask: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> dict:
        item_matrix = self.build_item_matrix()
        user_repr, aux = self.encode_user(histories, history_mask, item_matrix)
        pos_emb = item_matrix[positives]
        neg_emb = item_matrix[negatives]

        pos_logits = (user_repr * pos_emb).sum(dim=-1)
        neg_logits = torch.einsum("bd,bnd->bn", user_repr, neg_emb)
        return {
            "pos_logits": pos_logits,
            "neg_logits": neg_logits,
            "mu": aux["mu"],
            "logvar": aux["logvar"],
            "route_entropy": aux["route_entropy"],
            "gates": aux["gate"],
            "item_matrix": item_matrix,
        }

    def score_all(self, histories: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        item_matrix = self.build_item_matrix()
        user_repr, _ = self.encode_user(histories, history_mask, item_matrix)
        # Exclude padding index from candidate items.
        return self.predictor(user_repr, item_matrix[1:])
