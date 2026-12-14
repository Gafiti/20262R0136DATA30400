"""Pipeline stage 1: BM25 candidate generation for every split plus BM25-only submissions.

bm25:     product documents only, searched over the full catalog.
bm25_mem: product documents extended with the memory reviews of seen products (the training
          reviews on test, the simulated memories on dev_sim / ltr_sim).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revmatch.bm25 import TUNED_CONFIG, BM25Retriever  # noqa: E402
from revmatch.data import Dataset  # noqa: E402
from revmatch.metrics import format_split_report  # noqa: E402
from revmatch.submission import validate_submission, write_submission  # noqa: E402
from revmatch.utils import OUT_DIR, save_candidates, set_seed  # noqa: E402

SPLITS = ("fit", "dev", "ltr", "dev_sim", "ltr_sim", "test")
MEMORY_SPLITS = ("dev_sim", "ltr_sim", "test")


def run(data, retriever, name, split, k, mask=None):
    """Retrieve, save candidates, then report (held-out splits) or write a submission (test)."""
    instances = data.split(split)
    item_idx, scores = retriever.retrieve(instances, mask=mask, k=k)
    save_candidates(name, split, [inst["query_id"] for inst in instances], item_idx, scores)
    if split == "test":
        path = OUT_DIR / "submissions" / f"{name}.csv"
        write_submission(path, [inst["query_id"] for inst in instances], item_idx, data.item_ids)
        print(f"[{name}] wrote {validate_submission(path, data.test, data.item_ids)} rows to {path}", flush=True)
    else:
        print(f"[{name}] {split}: {format_split_report(item_idx, instances, data.gold(instances))}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=300, help="candidates kept per instance")
    parser.add_argument("--exclude-train", action="store_true",
                        help="ablation: remove the other training products from the search (bm25_excl)")
    args = parser.parse_args()
    set_seed()

    # === 1. Plain BM25 over product documents ===
    data = Dataset.load()
    query_idf_instances = data.train + data.test                            # review collection for the query IDF
    retriever = BM25Retriever(data.catalog, TUNED_CONFIG)
    retriever.fit_query_idf(query_idf_instances)
    if args.exclude_train:                                                  # ablation only (wrong assumption, see README)
        for split in ("dev", "test"):
            run(data, retriever, "bm25_excl", split, args.k, mask=data.candidate_mask(split))
        return

    for split in SPLITS:
        run(data, retriever, "bm25", split, args.k)

    # === 2. BM25 with memory reviews: one index per split world ===
    for split in MEMORY_SPLITS:
        memory_retriever = BM25Retriever(data.catalog, TUNED_CONFIG, extra=data.memory_texts(data.memory(split)))
        memory_retriever.fit_query_idf(query_idf_instances)
        run(data, memory_retriever, "bm25_mem", split, args.k)


if __name__ == "__main__":
    main()
