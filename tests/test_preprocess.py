import json

from utils.preprocess import preprocess_amazon


def test_preprocess_generates_required_artifacts(tmp_path):
    raw_path = tmp_path / "raw.json"
    meta_path = tmp_path / "meta.json"
    processed_dir = tmp_path / "processed"

    rows = [
        {"reviewerID": "u1", "asin": "i1", "unixReviewTime": 1, "overall": 5.0},
        {"reviewerID": "u1", "asin": "i2", "unixReviewTime": 2, "overall": 5.0},
        {"reviewerID": "u1", "asin": "i3", "unixReviewTime": 3, "overall": 5.0},
        {"reviewerID": "u2", "asin": "i1", "unixReviewTime": 1, "overall": 5.0},
        {"reviewerID": "u2", "asin": "i2", "unixReviewTime": 2, "overall": 5.0},
        {"reviewerID": "u2", "asin": "i3", "unixReviewTime": 3, "overall": 5.0},
    ]
    with raw_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    meta_rows = [
        {"asin": "i1", "title": "item one", "brand": "brand", "category": ["beauty"], "description": ["desc"]},
        {"asin": "i2", "title": "item two", "brand": "brand", "category": ["beauty"], "description": ["desc"]},
        {"asin": "i3", "title": "item three", "brand": "brand", "category": ["beauty"], "description": ["desc"]},
    ]
    with meta_path.open("w", encoding="utf-8") as handle:
        for row in meta_rows:
            handle.write(json.dumps(row) + "\n")

    config = {
        "runtime": {"seed": 7},
        "data": {
            "raw_reviews_path": str(raw_path),
            "raw_meta_path": str(meta_path),
            "processed_dir": str(processed_dir),
            "fraction": 1.0,
        },
        "preprocess": {
            "min_rating": 4.0,
            "min_user_interactions": 3,
            "min_item_interactions": 2,
            "max_raw_records": None,
            "max_seq_len": 10,
            "graph_window_size": 2,
        },
    }

    stats = preprocess_amazon(config)
    assert stats["num_users"] == 2
    assert stats["num_items"] == 3
    assert (processed_dir / "id_maps.pkl").exists()
    assert (processed_dir / "train.pkl").exists()
    assert (processed_dir / "val.pkl").exists()
    assert (processed_dir / "test.pkl").exists()
