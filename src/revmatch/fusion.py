"""Merging candidate lists of several retrievers into one candidate pool per instance."""
import numpy as np

from .utils import load_candidates


def rrf_pool(sources, split, k=100, depth=300, rrf_k=60):
    """Reciprocal-rank fusion of the candidate files in `sources` (list of names or (name, weight)).

    Returns query_ids and an [n, k] array of catalog indices ordered by fused score.
    """
    # === Load every ranked list (same query order required) ===
    query_ids, pools = None, []
    lists = []
    for source in sources:
        name, weight = source if isinstance(source, tuple) else (source, 1.0)
        qids, idx, _ = load_candidates(name, split)
        if query_ids is None:
            query_ids = qids
        assert np.array_equal(qids, query_ids), f"query order differs for {name}"
        lists.append((idx[:, :depth], weight))

    # === Fuse per query: sum of weight / (rrf_k + rank) ===
    for row in range(len(query_ids)):
        fused = {}
        for idx, weight in lists:
            for rank, item in enumerate(idx[row]):
                fused[item] = fused.get(item, 0.0) + weight / (rrf_k + rank + 1)
        ranked = sorted(fused, key=fused.get, reverse=True)[:k]
        pools.append(ranked + [ranked[-1]] * (k - len(ranked)))           # pad short pools to width k
    return query_ids, np.asarray(pools, dtype=np.int32)
