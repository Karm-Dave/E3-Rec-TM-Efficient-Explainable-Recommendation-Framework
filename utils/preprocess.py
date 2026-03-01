import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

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


def _read_amazon_interactions(path: Path, rating_threshold: float, max_records: int | None) -> List[Interaction]:
    rows = _read_jsonl(path, max_records=max_records)
    interactions: List[Interaction] = []
    for row in rows:
        user = row.get("reviewerID")
        item = row.get("asin")
        rating = float(row.get("overall", 0.0))
        timestamp = int(row.get("unixReviewTime", 0))
        if not user or not item:
            continue
        if rating < rating_threshold:
            continue
        interactions.append((str(user), str(item), timestamp, rating))
    return interactions


def _read_ml1m_interactions(path: Path, rating_threshold: float, max_records: int | None) -> List[Interaction]:
    interactions: List[Interaction] = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if max_records is not None and idx >= max_records:
                break
            parts = line.strip().split("::")
            if len(parts) != 4:
                continue
            user, item, rating, timestamp = parts
            score = float(rating)
            if score < rating_threshold:
                continue
            interactions.append((user, item, int(timestamp), score))
    return interactions


def _sample_users(interactions: List[Interaction], fraction: float, seed: int) -> List[Interaction]:
    if fraction >= 1.0:
        return interactions
    users = sorted({row[0] for row in interactions})
    keep_count = max(1, int(len(users) * fraction))
    rng = np.random.default_rng(seed)
    selected_users = set(rng.choice(users, size=keep_count, replace=False).tolist())
    return [row for row in interactions if row[0] in selected_users]


def _iterative_filter(
    interactions: List[Interaction],
    min_user_interactions: int,
    min_item_interactions: int,
) -> List[Interaction]:
    filtered = interactions
    while True:
        user_counts = Counter(row[0] for row in filtered)
        item_counts = Counter(row[1] for row in filtered)
        new_filtered = [
            row
            for row in filtered
            if user_counts[row[0]] >= min_user_interactions and item_counts[row[1]] >= min_item_interactions
        ]
        if len(new_filtered) == len(filtered):
            return filtered
        filtered = new_filtered


def _build_sequences(interactions: List[Tuple[int, int, int, float]], max_seq_len: int) -> Dict[int, List[int]]:
    by_user: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for user_id, item_id, timestamp, _ in interactions:
        by_user[user_id].append((timestamp, item_id))

    sequences: Dict[int, List[int]] = {}
    for user_id, events in by_user.items():
        sorted_items = [item_id for _, item_id in sorted(events, key=lambda x: x[0])]
        if len(sorted_items) >= 3:
            sequences[user_id] = sorted_items[-max_seq_len:]
    return sequences


def _leave_one_out_split(sequences: Dict[int, List[int]]) -> Tuple[List[dict], List[dict], List[dict]]:
    train_samples: List[dict] = []
    val_samples: List[dict] = []
    test_samples: List[dict] = []
    for user_id, seq in sequences.items():
        train_cutoff = len(seq) - 2
        for idx in range(1, train_cutoff):
            train_samples.append({"user_id": user_id, "history": seq[:idx], "target": seq[idx]})
        val_samples.append({"user_id": user_id, "history": seq[:-2], "target": seq[-2]})
        test_samples.append({"user_id": user_id, "history": seq[:-1], "target": seq[-1]})
    return train_samples, val_samples, test_samples


def _mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return 0.0
    return float(sum(vals) / len(vals))


def preprocess_dataset(config: dict, dataset_name: str) -> dict:
    runtime_cfg = config["runtime"]
    data_cfg = config["data"]
    prep_cfg = config["preprocess"]

    dataset_cfg = data_cfg["datasets"][dataset_name]
    dataset_type = dataset_cfg["type"]
    rating_threshold = float(prep_cfg["rating_threshold"])
    max_records = prep_cfg.get("max_raw_records")

    if dataset_type == "amazon_beauty":
        interactions = _read_amazon_interactions(
            path=Path(dataset_cfg["raw_reviews_path"]),
            rating_threshold=rating_threshold,
            max_records=max_records,
        )
    elif dataset_type == "movielens_1m":
        interactions = _read_ml1m_interactions(
            path=Path(dataset_cfg["ratings_path"]),
            rating_threshold=rating_threshold,
            max_records=max_records,
        )
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")

    interactions = _sample_users(interactions, fraction=float(data_cfg["fraction"]), seed=int(runtime_cfg["seed"]))
    interactions = _iterative_filter(
        interactions,
        min_user_interactions=int(prep_cfg["min_user_interactions"]),
        min_item_interactions=int(prep_cfg["min_item_interactions"]),
    )

    users = sorted({row[0] for row in interactions})
    items = sorted({row[1] for row in interactions})
    user2id = {user: idx + 1 for idx, user in enumerate(users)}
    item2id = {item: idx + 1 for idx, item in enumerate(items)}
    id2user = {idx: user for user, idx in user2id.items()}
    id2item = {idx: item for item, idx in item2id.items()}

    encoded: List[Tuple[int, int, int, float]] = [
        (user2id[user], item2id[item], timestamp, rating) for user, item, timestamp, rating in interactions
    ]
    sequences = _build_sequences(encoded, max_seq_len=int(prep_cfg["max_seq_len"]))
    train_samples, val_samples, test_samples = _leave_one_out_split(sequences)

    item_freq_counter = Counter(item_id for _, item_id, _, _ in encoded)
    item_frequencies = {item_id: int(item_freq_counter[item_id]) for item_id in range(1, len(item2id) + 1)}

    id_maps = {
        "user2id": user2id,
        "item2id": item2id,
        "id2user": id2user,
        "id2item": id2item,
        "item_frequencies": item_frequencies,
        "num_users": len(user2id),
        "num_items": len(item2id),
    }

    processed_dir = Path(data_cfg["processed_root"]) / dataset_name
    processed_dir.mkdir(parents=True, exist_ok=True)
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
        "dataset": dataset_name,
        "num_users": len(user2id),
        "num_items": len(item2id),
        "avg_seq_len": _mean(len(seq) for seq in sequences.values()),
        "num_interactions_after_filtering": len(interactions),
        "num_train_samples": len(train_samples),
        "num_val_samples": len(val_samples),
        "num_test_samples": len(test_samples),
    }
    with (processed_dir / "stats.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
    return stats


def preprocess_all_datasets(config: dict, datasets: List[str] | None = None) -> Dict[str, dict]:
    dataset_names = datasets if datasets is not None else list(config["data"]["datasets"].keys())
    outputs: Dict[str, dict] = {}
    for dataset_name in dataset_names:
        outputs[dataset_name] = preprocess_dataset(config, dataset_name)
    return outputs


def load_processed_data(processed_root: str, dataset_name: str) -> dict:
    path = Path(processed_root) / dataset_name
    outputs = {}
    for name in ["id_maps", "sequences", "train", "val", "test"]:
        with (path / f"{name}.pkl").open("rb") as handle:
            outputs[name] = pickle.load(handle)
    with (path / "stats.json").open("r", encoding="utf-8") as handle:
        outputs["stats"] = json.load(handle)
    return outputs
