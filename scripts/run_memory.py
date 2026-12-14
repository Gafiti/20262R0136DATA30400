"""Pipeline stage: search the memory of seen products with the review-to-review encoder.

For every split world (dev_sim, ltr_sim, test) the joined memory reviews of each seen product and the
joined reviews of each query are embedded; the products whose memory matches best become candidates.
All embeddings are stored for the learning-to-rank features.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revmatch.data import Dataset  # noqa: E402
from revmatch.dense import ENCODERS, BiEncoder, instance_query_texts, search  # noqa: E402
from revmatch.metrics import format_split_report  # noqa: E402
from revmatch.submission import validate_submission, write_submission  # noqa: E402
from revmatch.utils import OUT_DIR, REPO_ROOT, device, save_candidates, set_seed  # noqa: E402

SPLITS = ("dev_sim", "ltr_sim", "test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="e5-base", choices=sorted(ENCODERS))
    parser.add_argument("--checkpoint", default=str(REPO_ROOT / "models" / "memory_e5-base"))
    parser.add_argument("--name", default="memory_e5-base")
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--k", type=int, default=300)
    args = parser.parse_args()
    set_seed()
    data = Dataset.load()
    encoder = BiEncoder(ENCODERS[args.encoder], args.checkpoint).to(device())
    out = {}

    for split in SPLITS:
        # === 1. Embed the split's queries and its memory of seen products ===
        instances = data.split(split)
        texts = data.memory_texts(data.memory(split))
        items = np.array(sorted(texts))
        memory = encoder.encode([texts[item] for item in items], "query", args.max_len, args.batch_size)
        queries = encoder.encode(instance_query_texts(instances), "query", args.max_len, args.batch_size)
        out[f"{split}_items"], out[f"{split}_memory"], out[f"{split}_queries"] = items, memory, queries
        out[f"{split}_query_ids"] = np.array([inst["query_id"] for inst in instances])

        # === 2. Candidates: products whose memory matches the reviews best ===
        idx, scores = search(queries, memory, k=args.k)
        ranked = items[idx]                                                 # memory row -> catalog index
        save_candidates(args.name, split, out[f"{split}_query_ids"], ranked, scores)
        if split == "test":
            path = OUT_DIR / "submissions" / f"{args.name}.csv"
            write_submission(path, out[f"{split}_query_ids"], ranked, data.item_ids)
            print(f"[{args.name}] wrote {validate_submission(path, data.test, data.item_ids)} rows to {path}", flush=True)
        else:
            print(f"[{args.name}] {split}: {format_split_report(ranked, instances, data.gold(instances))}", flush=True)

    (OUT_DIR / "embeddings").mkdir(parents=True, exist_ok=True)
    np.savez(OUT_DIR / "embeddings" / f"{args.name}.npz", **out)


if __name__ == "__main__":
    main()
