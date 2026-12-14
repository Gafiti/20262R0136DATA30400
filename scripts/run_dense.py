"""Pipeline stage 2: dense retrieval with a (zero-shot or fine-tuned) bi-encoder.

Embeds the catalog, all review instances and the simulated queries once, compares query
strategies on dev_sim, and stores candidates for every split plus a dense-only submission.

{name}:     the reviews against the product embeddings (full catalog).
{name}_mem: the reviews against the mean embedding of each seen product's memory reviews.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revmatch.data import Dataset  # noqa: E402
from revmatch.dense import ENCODERS, BiEncoder, embed_everything, instance_query_texts, search  # noqa: E402
from revmatch.features import EmbeddingSource  # noqa: E402
from revmatch.metrics import format_split_report, report  # noqa: E402
from revmatch.submission import validate_submission, write_submission  # noqa: E402
from revmatch.utils import OUT_DIR, device, save_candidates, set_seed  # noqa: E402

SPLITS = ("fit", "dev", "ltr", "dev_sim", "ltr_sim", "test")              # fit / dev / ltr: for training stages
MEMORY_SPLITS = ("dev_sim", "ltr_sim", "test")                             # splits with a memory of seen products
SIM_SPLITS = ("dev_sim", "ltr_sim")
MODES = ("concat", "mean", "hybrid")                                       # query vector strategies


def best_mode(name, data, source, doc_emb, mask=None, seen_only=False, k=100):
    """Query mode with the highest dev_sim Recall@10 (for memory search: on the seen queries)."""
    dev = [inst for inst in data.split("dev_sim") if inst["seen"] or not seen_only]   # memory search: only seen can hit
    results = {}
    for mode in MODES:
        idx, _ = search(source.query(dev, mode), doc_emb, mask, k=k)
        results[mode] = report(idx, data.gold(dev))["R@10"]
        print(f"[{name}] dev_sim{' seen' if seen_only else ''} mode={mode}: R@10={results[mode]:.4f}", flush=True)
    return max(results, key=results.get)


def write(name, data, split, instances, idx, scores):
    """Save candidates, then report (held-out splits) or write a submission (test)."""
    save_candidates(name, split, [inst["query_id"] for inst in instances], idx, scores)
    if split == "test":
        path = OUT_DIR / "submissions" / f"{name}.csv"
        write_submission(path, [inst["query_id"] for inst in instances], idx, data.item_ids)
        print(f"[{name}] wrote {validate_submission(path, data.test, data.item_ids)} rows to {path}", flush=True)
    else:
        print(f"[{name}] {split}: {format_split_report(idx, instances, data.gold(instances))}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="e5-base", choices=sorted(ENCODERS))
    parser.add_argument("--checkpoint", default=None, help="fine-tuned weights (default: pretrained)")
    parser.add_argument("--name", default=None, help="output name (default: dense_<encoder>)")
    parser.add_argument("--mode", default=None, choices=MODES, help="query mode for outputs (default: best on dev_sim)")
    parser.add_argument("--doc-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--k", type=int, default=300)
    parser.add_argument("--reuse", action="store_true", help="keep existing catalog / review embeddings")
    args = parser.parse_args()
    set_seed()
    name = args.name or f"dense_{args.encoder}"

    # === 1. Embeddings: catalog + reviews (reused if present) + simulated queries ===
    data = Dataset.load()
    encoder = BiEncoder(ENCODERS[args.encoder], args.checkpoint).to(device())
    emb_dir = OUT_DIR / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    if not (args.reuse and (emb_dir / f"{name}.npz").exists()):
        np.savez(emb_dir / f"{name}.npz", **embed_everything(encoder, data, doc_len=args.doc_len, batch_size=args.batch_size))
    simulated = [inst for split in SIM_SPLITS for inst in data.split(split)]
    np.savez(
        emb_dir / f"{name}_sim.npz",
        concat=encoder.encode(instance_query_texts(simulated), "query", 512, args.batch_size),
        query_ids=np.array([inst["query_id"] for inst in simulated]),
    )
    del encoder                                                             # free GPU memory before searching
    source = EmbeddingSource(name)

    # === 2. Reviews -> product embeddings (full catalog) ===
    mode = args.mode or best_mode(name, data, source, source.catalog)
    print(f"[{name}] using query mode: {mode}", flush=True)
    for split in SPLITS:
        instances = data.split(split)
        idx, scores = search(source.query(instances, mode), source.catalog, k=args.k)
        write(name, data, split, instances, idx, scores)

    # === 3. Reviews -> memory reviews of seen products (one memory per split world) ===
    dev_view = source.memory_view(data.memory("dev_sim"))
    memory_mode = best_mode(f"{name}_mem", data, source, dev_view.centroid, dev_view.has_memory, seen_only=True)
    print(f"[{name}_mem] using query mode: {memory_mode}", flush=True)
    for split in MEMORY_SPLITS:
        instances = data.split(split)
        view = source.memory_view(data.memory(split))
        idx, scores = search(source.query(instances, memory_mode), view.centroid, view.has_memory, k=args.k)
        write(f"{name}_mem", data, split, instances, idx, scores)


if __name__ == "__main__":
    main()
