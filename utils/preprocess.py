import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


Interaction = Tuple[str, str, int, float]


def _read_jsonl(path: Path, max_records: int | None = None) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if max_records is not None and idx >= max_records:
                break
            rows.append(json.loads(line))
    return rows


def _load_meta_text(meta_path: Path) -> Dict[str, str]:
    meta_rows = _read_jsonl(meta_path)
    asin_to_text: Dict[str, str] = {}
    for row in meta_rows:
        asin = row.get("asin")
        if not asin:
            continue
        title = row.get("title", "") or ""
        brand = row.get("brand", "") or ""
        category = " ".join(row.get("category", []) or [])
        desc = " ".join(row.get("description", [])[:1]) if isinstance(row.get("description"), list) else ""
        text = " ".join(part.strip() for part in [title, brand, category, desc] if part and part.strip())
        asin_to_text[asin] = text if text else "unknown"
    return asin_to_text


def _extract_interactions(rows: List[dict], min_rating: float) -> List[Interaction]:
    interactions: List[Interaction] = []
    for row in rows:
        user = row.get("reviewerID")
        item = row.get("asin")
        ts = int(row.get("unixReviewTime", 0))
        rating = float(row.get("overall", 0.0))
        if not user or not item:
            continue
        if rating < min_rating:
            continue
        interactions.append((user, item, ts, rating))
    return interactions


def _sample_users(interactions: List[Interaction], fraction: float, seed: int) -> List[Interaction]:
    if fraction >= 1.0:
        return interactions
    users = sorted({row[0] for row in interactions})
    keep_count = max(1, int(len(users) * fraction))
    rng = np.random.default_rng(seed)
    keep_users = set(rng.choice(users, size=keep_count, replace=False).tolist())
    return [row for row in interactions if row[0] in keep_users]


def _iterative_filter(
    interactions: List[Interaction],
    min_user_interactions: int,
    min_item_interactions: int,
) -> List[Interaction]:
    filtered = interactions
    changed = True
    while changed:
        changed = False
        user_counts = Counter(row[0] for row in filtered)
        item_counts = Counter(row[1] for row in filtered)
        new_filtered = [
            row
            for row in filtered
            if user_counts[row[0]] >= min_user_interactions and item_counts[row[1]] >= min_item_interactions
        ]
        if len(new_filtered) != len(filtered):
            changed = True
            filtered = new_filtered
    return filtered


def _build_sequences(interactions: List[Interaction], max_seq_len: int) -> Dict[int, List[int]]:
    by_user: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for user_id, item_id, ts, _ in interactions:
        by_user[user_id].append((ts, item_id))

    sequences: Dict[int, List[int]] = {}
    for uid, events in by_user.items():
        sorted_items = [item for _, item in sorted(events, key=lambda x: x[0])]
        if len(sorted_items) >= 3:
            sequences[uid] = sorted_items[-max_seq_len:]
    return sequences


def _split_sequences(sequences: Dict[int, List[int]]) -> Tuple[list, list, list]:
    train_samples = []
    val_samples = []
    test_samples = []
    for uid, seq in sequences.items():
        train_cutoff = len(seq) - 2
        for idx in range(1, train_cutoff):
            train_samples.append({"user_id": uid, "history": seq[:idx], "target": seq[idx]})
        val_samples.append({"user_id": uid, "history": seq[:-2], "target": seq[-2]})
        test_samples.append({"user_id": uid, "history": seq[:-1], "target": seq[-1]})
    return train_samples, val_samples, test_samples


def preprocess_amazon(config: dict) -> dict:
    data_cfg = config["data"]
    prep_cfg = config["preprocess"]
    runtime_cfg = config["runtime"]

    raw_path = Path(data_cfg["raw_reviews_path"])
    meta_path = Path(data_cfg["raw_meta_path"])
    processed_dir = Path(data_cfg["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = _read_jsonl(raw_path, prep_cfg.get("max_raw_records"))
    interactions = _extract_interactions(raw_rows, float(prep_cfg["min_rating"]))
    interactions = _sample_users(interactions, float(data_cfg["fraction"]), int(runtime_cfg["seed"]))
    interactions = _iterative_filter(
        interactions,
        int(prep_cfg["min_user_interactions"]),
        int(prep_cfg["min_item_interactions"]),
    )

    users = sorted({row[0] for row in interactions})
    items = sorted({row[1] for row in interactions})
    user2id = {user: idx + 1 for idx, user in enumerate(users)}
    item2id = {item: idx + 1 for idx, item in enumerate(items)}
    id2user = {idx: user for user, idx in user2id.items()}
    id2item = {idx: item for item, idx in item2id.items()}

    encoded_interactions: List[Tuple[int, int, int, float]] = [
        (user2id[user], item2id[item], ts, rating) for user, item, ts, rating in interactions
    ]
    sequences = _build_sequences(encoded_interactions, int(prep_cfg["max_seq_len"]))
    train_samples, val_samples, test_samples = _split_sequences(sequences)

    item_freq_counter = Counter(row[1] for row in encoded_interactions)
    item_frequencies = {item_id: int(item_freq_counter[item_id]) for item_id in range(1, len(item2id) + 1)}

    meta_text_map = _load_meta_text(meta_path)
    item_texts = {
        item_id: meta_text_map.get(id2item[item_id], "unknown")
        for item_id in range(1, len(item2id) + 1)
    }

    id_maps = {
        "user2id": user2id,
        "item2id": item2id,
        "id2user": id2user,
        "id2item": id2item,
        "item_frequencies": item_frequencies,
        "item_texts": item_texts,
        "num_users": len(user2id),
        "num_items": len(item2id),
    }

    with (processed_dir / "id_maps.pkl").open("wb") as handle:
        pickle.dump(id_maps, handle)
    with (processed_dir / "sequences.pkl").open("wb") as handle:
        pickle.dump(sequences, handle)
    with (processed_dir / "train.pkl").open("wb") as handle:
        pickle.dump(train_samples, handle)
    with (processed_dir / "val.pkl").open("wb") as handle:
        pickle.dump(val_samples, handle)
    with (processed_dir / "test.pkl").open("wb") as handle:
        pickle.dump(test_samples, handle)

    stats = {
        "num_raw_rows": len(raw_rows),
        "num_interactions_after_filtering": len(interactions),
        "num_users": len(user2id),
        "num_items": len(item2id),
        "num_train_samples": len(train_samples),
        "num_val_samples": len(val_samples),
        "num_test_samples": len(test_samples),
        "fraction_used": float(data_cfg["fraction"]),
    }
    with (processed_dir / "stats.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
    return stats


def load_processed_data(processed_dir: str) -> dict:
    path = Path(processed_dir)
    outputs = {}
    for name in ["id_maps", "sequences", "train", "val", "test"]:
        with (path / f"{name}.pkl").open("rb") as handle:
            outputs[name] = pickle.load(handle)
    return outputs
