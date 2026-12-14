"""Ablation grid for BM25 on the dev split (results feed the report's BM25 rows)."""
import argparse
import itertools
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revmatch.bm25 import BM25Config, BM25Retriever  # noqa: E402
from revmatch.data import Dataset  # noqa: E402
from revmatch.metrics import format_report, report  # noqa: E402
from revmatch.utils import OUT_DIR, set_seed  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="structure", choices=["structure", "params", "query_idf"])
    args = parser.parse_args()
    set_seed()
    data = Dataset.load()
    dev = data.split("dev")
    gold = data.gold(dev)
    mask = data.candidate_mask("dev")                                       # grid was run in the unseen-only setting

    # === Variants of one stage of the grid ===
    base = BM25Config()
    if args.stage == "structure":
        variants = [
            replace(base, query_tf="raw"),
            replace(base, query_tf="binary"),
            replace(base, query_tf="sqrt"),
            base,
            replace(base, query_mode="per_review"),
            replace(base, title_boost=1),
            replace(base, title_boost=3),
            replace(base, use_description=False),
            replace(base, stem=False),
            replace(base, stopwords=False),
        ]
    elif args.stage == "query_idf":
        variants = [replace(base, query_idf_power=p) for p in (0.0, 0.5, 1.0, 1.5, 2.0)]
    else:
        variants = [replace(base, k1=k1, b=b) for k1, b in itertools.product([0.9, 1.2, 1.6, 2.0], [0.5, 0.75, 0.9])]

    # === Evaluate every variant on dev, log as JSON lines ===
    log_path = OUT_DIR / "logs" / f"bm25_grid_{args.stage}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    for config in variants:
        start = time.time()
        key = (config.k1, config.b, config.title_boost, config.use_description, config.stem, config.stopwords)
        if key not in cache:                                                # rebuild index only if document side changes
            cache = {key: BM25Retriever(data.catalog, config)}
            cache[key].fit_query_idf(data.train + data.test)
        retriever = cache[key]
        retriever.config = config                                           # query-side settings apply at search time
        ranked, _ = retriever.retrieve(dev, mask=mask, k=200, show_progress=False)
        unmasked, _ = retriever.retrieve(dev, mask=None, k=10, show_progress=False)
        metrics = report(ranked, gold)
        metrics["R@10_full_catalog"] = report(unmasked, gold, ks=(10,))["R@10"]
        print(f"{asdict(config)}\n    {format_report(metrics)}  ({time.time() - start:.0f}s)", flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps({"config": asdict(config), "metrics": metrics}) + "\n")


if __name__ == "__main__":
    main()
