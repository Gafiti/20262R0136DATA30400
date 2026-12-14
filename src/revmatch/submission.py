"""Writing and validating the Kaggle submission file."""
import csv

TOP_K = 10                                                                  # Recall@10 -> 10 products per query
FIELDNAMES = ["query_id"] + [f"item_id_{rank}" for rank in range(1, TOP_K + 1)]


def write_submission(path, query_ids, ranked_idx, item_ids):
    """Write one row per test instance with its 10 highest-ranked distinct product IDs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDNAMES)
        for query_id, row in zip(query_ids, ranked_idx):
            ranked = list(dict.fromkeys(item_ids[i] for i in row))[:TOP_K]   # dedupe, keep order
            assert len(ranked) == TOP_K, f"fewer than {TOP_K} distinct items for {query_id}"
            writer.writerow([query_id] + ranked)


def validate_submission(path, test_instances, item_ids):
    """Check header, query order, 10 distinct known IDs per row -> number of rows."""
    valid_ids = set(item_ids)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == FIELDNAMES
    assert [row["query_id"] for row in rows] == [inst["query_id"] for inst in test_instances]
    for row in rows:
        predicted = [row[f"item_id_{rank}"] for rank in range(1, TOP_K + 1)]
        assert len(set(predicted)) == TOP_K and all(p in valid_ids for p in predicted)
    return len(rows)
