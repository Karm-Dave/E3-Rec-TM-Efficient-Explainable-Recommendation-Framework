import torch

from models.gnn import LightweightGNN
from models.meta_adapter import MetaAdapter
from models.mi_router import AdaptiveMIRouter


def test_mi_router_gate_bounds():
    router = AdaptiveMIRouter(embedding_dim=16, hidden_dim=8)
    a = torch.randn(5, 16)
    b = torch.randn(5, 16)
    _, gate, entropy = router(a, b)
    assert torch.all(gate >= 0.0)
    assert torch.all(gate <= 1.0)
    assert entropy.item() >= 0.0


def test_lightweight_gnn_output_shape():
    gnn = LightweightGNN(embedding_dim=16, n_layers=1, dropout=0.0)
    x = torch.randn(7, 16)
    indices = torch.tensor([[0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6]])
    values = torch.ones(7)
    adj = torch.sparse_coo_tensor(indices, values, size=(7, 7))
    out = gnn(x, adj)
    assert out.shape == x.shape


def test_meta_adapter_output_shape():
    adapter = MetaAdapter(embedding_dim=16, hidden_dim=8)
    x = torch.randn(9, 16)
    freq = torch.arange(9).float() + 1
    out = adapter(x, freq)
    assert out.shape == x.shape
