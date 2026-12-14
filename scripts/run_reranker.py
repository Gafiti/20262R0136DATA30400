"""Pipeline stage: rerank the top of the fused candidate pool of dev_sim / ltr_sim / test with the cross-encoder."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revmatch.data import Dataset, product_text, review_texts  # noqa: E402
from revmatch.fusion import rrf_pool  # noqa: E402
from revmatch.metrics import format_split_report  # noqa: E402
from revmatch.reranker import CrossEncoder, rerank_pool, sort_by_scores  # noqa: E402
from revmatch.submission import validate_submission, write_submission  # noqa: E402
from revmatch.utils import OUT_DIR, REPO_ROOT, device, save_candidates, set_seed  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(REPO_ROOT / "models" / "reranker"))
    parser.add_argument("--sources", default="bm25_mem,ft_e5-base,ft_e5-base_mem")
    parser.add_argument("--k", type=int, default=50, help="top of the fused pool that is scored")
    parser.add_argument("--name", default="reranker")
    parser.add_argument("--splits", default="dev_sim,ltr_sim,test")
    args = parser.parse_args()
    set_seed()

    # === Score the top of each fused pool with the fine-tuned cross-encoder ===
    data = Dataset.load()
    catalog = [product_text(item) for item in data.catalog]
    model = CrossEncoder(args.checkpoint).to(device())
    for split in args.splits.split(","):
        instances = data.split(split)
        query_ids, pool = rrf_pool(args.sources.split(","), split, k=args.k)
        scores = rerank_pool(model, instances, pool, catalog, lambda inst: " ".join(review_texts(inst)))   # -> n, k
        ranked, ranked_scores = sort_by_scores(pool, scores)
        save_candidates(args.name, split, query_ids, ranked, ranked_scores)   # scores reused as LTR features
        if split == "test":
            path = OUT_DIR / "submissions" / f"{args.name}.csv"
            write_submission(path, query_ids, ranked, data.item_ids)
            print(f"[{args.name}] wrote {validate_submission(path, data.test, data.item_ids)} rows to {path}")
        else:
            gold = data.gold(instances)
            print(f"[{args.name}] {split}: pool {format_split_report(pool, instances, gold, ks=(10, args.k))}")
            print(f"[{args.name}] {split}: reranked {format_split_report(ranked, instances, gold, ks=(1, 10))}", flush=True)


if __name__ == "__main__":
    main()
