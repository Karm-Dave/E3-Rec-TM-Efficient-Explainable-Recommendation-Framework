import json

from utils.preprocess import preprocess_dataset


def _base_config(tmp_path):
    return {
        "runtime": {"seed": 42},
        "data": {
            "fraction": 1.0,
            "processed_root": str(tmp_path / "processed"),
            "datasets": {},
        },
        "preprocess": {
            "min_user_interactions": 3,
            "min_item_interactions": 2,
            "rating_threshold": 3.5,
            "split": "leave_one_out_chronological",
            "max_seq_len": 20,
            "graph_window_size": 3,
            "max_raw_records": None,
        },
    }


def test_preprocess_amazon_dataset(tmp_path):
    raw_path = tmp_path / "amazon.json"
    rows = [
        {"reviewerID": "u1", "asin": "i1", "overall": 5.0, "unixReviewTime": 1},
        {"reviewerID": "u1", "asin": "i2", "overall": 5.0, "unixReviewTime": 2},
        {"reviewerID": "u1", "asin": "i3", "overall": 5.0, "unixReviewTime": 3},
        {"reviewerID": "u2", "asin": "i1", "overall": 5.0, "unixReviewTime": 1},
        {"reviewerID": "u2", "asin": "i2", "overall": 5.0, "unixReviewTime": 2},
        {"reviewerID": "u2", "asin": "i3", "overall": 5.0, "unixReviewTime": 3},
    ]
    with raw_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    cfg = _base_config(tmp_path)
    cfg["data"]["datasets"]["beauty"] = {"type": "amazon_beauty", "raw_reviews_path": str(raw_path)}
    stats = preprocess_dataset(cfg, "beauty")
    assert stats["num_users"] == 2
    assert stats["num_items"] == 3
    assert (tmp_path / "processed" / "beauty" / "train.pkl").exists()


def test_preprocess_ml1m_dataset(tmp_path):
    ratings_path = tmp_path / "ratings.dat"
    lines = [
        "1::10::5::1\n",
        "1::11::5::2\n",
        "1::12::4::3\n",
        "2::10::5::1\n",
        "2::11::4::2\n",
        "2::12::4::3\n",
    ]
    ratings_path.write_text("".join(lines), encoding="utf-8")

    cfg = _base_config(tmp_path)
    cfg["data"]["datasets"]["ml1m"] = {"type": "movielens_1m", "ratings_path": str(ratings_path)}
    stats = preprocess_dataset(cfg, "ml1m")
    assert stats["num_users"] == 2
    assert stats["num_items"] == 3
    assert stats["avg_seq_len"] >= 3.0
