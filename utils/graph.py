from collections import defaultdict
from typing import Dict, List, Tuple

import torch


def build_item_cooccurrence_graph(
    sequences: Dict[int, List[int]],
    num_items: int,
    window_size: int = 3,
) -> torch.Tensor:
    edge_weights: dict[Tuple[int, int], float] = defaultdict(float)

    for seq in sequences.values():
        for i, src in enumerate(seq):
            left = max(0, i - window_size)
            right = min(len(seq), i + window_size + 1)
            for j in range(left, right):
                if i == j:
                    continue
                dst = seq[j]
                distance = abs(i - j)
                edge_weights[(src, dst)] += 1.0 / max(distance, 1)

    # Add self loops for numerical stability.
    for item_id in range(num_items + 1):
        edge_weights[(item_id, item_id)] += 1.0

    src_indices = []
    dst_indices = []
    values = []
    row_sums = defaultdict(float)
    for (src, dst), weight in edge_weights.items():
        row_sums[src] += weight
    for (src, dst), weight in edge_weights.items():
        src_indices.append(src)
        dst_indices.append(dst)
        values.append(weight / row_sums[src])

    indices = torch.tensor([src_indices, dst_indices], dtype=torch.long)
    vals = torch.tensor(values, dtype=torch.float32)
    size = (num_items + 1, num_items + 1)
    return torch.sparse_coo_tensor(indices, vals, size=size).coalesce()
