"""Pipeline stage: category classifiers (reviews -> category, product -> category).

Trained on the fit split only; stores P(category | reviews) for every instance (simulated queries
included) and P(category | product) for every catalog item, used later as a learning-to-rank feature.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revmatch.category import CategoryModel, agreement  # noqa: E402
from revmatch.data import Dataset  # noqa: E402
from revmatch.metrics import format_report, report  # noqa: E402
from revmatch.utils import OUT_DIR, load_candidates, set_seed  # noqa: E402


def level_accuracy(pred, gold, taxonomy):
    """Accuracy of the top-1 prediction at each depth of the 4-level taxonomy."""
    paths = [path.split(" > ") for path in taxonomy]
    return [float(np.mean([paths[p][:d] == paths[g][:d] for p, g in zip(pred, gold)])) for d in range(1, 5)]


def main():
    set_seed()

    # === 1. Train both classifiers, store probabilities for all instances and products ===
    data = Dataset.load()
    model = CategoryModel(data.taxonomy).fit(data, data.split("fit"))
    instances = data.train + data.test + data.split("dev_sim") + data.split("ltr_sim")
    review_probs = model.review_probs(instances)
    product_probs = model.product_probs(data.catalog)
    out = OUT_DIR / "features"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "category.npz",
        query_ids=np.array([inst["query_id"] for inst in instances]),
        review_probs=review_probs.astype(np.float16),
        product_probs=product_probs.astype(np.float16),
    )

    # === 2. Dev accuracy per taxonomy level ===
    dev = data.split("dev")
    rows = {inst["query_id"]: row for row, inst in enumerate(instances)}
    dev_rows = np.array([rows[inst["query_id"]] for inst in dev])
    gold_cat = np.array([model.label_of[inst["category_path"]] for inst in dev])
    gold_item = data.gold(dev)
    print("review classifier acc by level:", np.round(level_accuracy(review_probs[dev_rows].argmax(1), gold_cat, data.taxonomy), 4))
    print("product classifier acc by level:", np.round(level_accuracy(product_probs[gold_item].argmax(1), gold_cat, data.taxonomy), 4))

    # === 3. Quick check of the signal: BM25 candidates re-ranked with log-agreement added ===
    qids, item_idx, scores = load_candidates("bm25", "dev")
    agree = agreement(review_probs[dev_rows].astype(np.float32), product_probs.astype(np.float32), item_idx)
    print("bm25 only        :", format_report(report(item_idx, gold_item)))
    z = (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-6)
    for weight in (0.25, 0.5, 1.0):
        fused = z + weight * np.log(agree + 1e-4)
        order = np.argsort(-fused, axis=1)
        print(f"bm25 + {weight} log(agree):", format_report(report(np.take_along_axis(item_idx, order, 1), gold_item)))


if __name__ == "__main__":
    main()
