import time
from typing import Dict, List

import torch

from utils.metrics import hit_rate_at_k, mrr_at_k, ndcg_at_k


def _pad_histories(batch_rows: List[dict], max_seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    histories = []
    masks = []
    for row in batch_rows:
        history = row["history"][-max_seq_len:]
        pad = max_seq_len - len(history)
        histories.append([0] * pad + history)
        masks.append([0] * pad + [1] * len(history))
    history_tensor = torch.tensor(histories, dtype=torch.long, device=device)
    mask_tensor = torch.tensor(masks, dtype=torch.bool, device=device)
    return history_tensor, mask_tensor


def evaluate_ranking(
    model: torch.nn.Module,
    dataset: List[dict],
    num_items: int,
    max_seq_len: int,
    batch_size: int,
    k_values: List[int],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    totals = {f"HR@{k}": 0.0 for k in k_values}
    totals.update({f"NDCG@{k}": 0.0 for k in k_values})
    totals.update({f"MRR@{k}": 0.0 for k in k_values})

    processed = 0
    total_batches = 0
    inference_seconds = 0.0

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            rows = dataset[start : start + batch_size]
            histories, masks = _pad_histories(rows, max_seq_len=max_seq_len, device=device)
            targets = torch.tensor([row["target"] for row in rows], dtype=torch.long, device=device)

            t0 = time.perf_counter()
            scores = model.score_all(histories, masks)
            inference_seconds += time.perf_counter() - t0
            total_batches += 1

            # Mask items already observed in the history for fair next-item ranking.
            for row_idx, row in enumerate(rows):
                seen = set(row["history"])
                target_item = row["target"]
                if target_item in seen:
                    seen.remove(target_item)
                if seen:
                    seen_indices = torch.tensor([item - 1 for item in seen], dtype=torch.long, device=device)
                    scores[row_idx, seen_indices] = -1e9

            # Scores are indexed from item 1..N as columns 0..N-1.
            target_idx = targets - 1
            for k in k_values:
                batch_size_now = len(rows)
                totals[f"HR@{k}"] += hit_rate_at_k(scores, target_idx, k) * batch_size_now
                totals[f"NDCG@{k}"] += ndcg_at_k(scores, target_idx, k) * batch_size_now
                totals[f"MRR@{k}"] += mrr_at_k(scores, target_idx, k) * batch_size_now
            processed += len(rows)

    if processed == 0:
        return {key: 0.0 for key in totals}

    averaged = {key: value / processed for key, value in totals.items()}
    averaged["inference_ms_per_batch"] = (inference_seconds / max(total_batches, 1)) * 1000.0
    return averaged
