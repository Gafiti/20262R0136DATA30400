"""Final stage: LambdaMART (LightGBM) fusion of all signals over the fused candidate pool.

Trained on the simulated queries of the `ltr` split (never seen by the neural models), early-stopped
on the simulated `dev` queries, then refit on both with the selected number of trees to rank the
test pools. Every split is scored in its own "world": the memory of seen products and the competing
queries are those that would be available when answering that split.
"""
import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revmatch.bm25 import TUNED_CONFIG, BM25Retriever  # noqa: E402
from revmatch.data import Dataset  # noqa: E402
from revmatch.features import (  # noqa: E402
    Competition, EmbeddingSource, MemoryEncoderSource, category_features, lexical_features, per_query_relative,
    rank_within,
)
from revmatch.fusion import rrf_pool  # noqa: E402
from revmatch.metrics import format_split_report, report  # noqa: E402
from revmatch.submission import validate_submission, write_submission  # noqa: E402
from revmatch.utils import OUT_DIR, SEED, candidates_path, load_candidates, set_seed  # noqa: E402

TEMPERATURE = 0.05                                      # dual-softmax temperature (cosine scale)
TRAIN, VALID, TEST = "ltr_sim", "dev_sim", "test"       # fit on ltr_sim, early stop on dev_sim, rank test


def cross_encoder_scores(name, split, query_ids, pool):
    """Cross-encoder score of each pooled candidate (NaN where the reranker did not score it)."""
    out = np.full(pool.shape, np.nan, dtype=np.float32)
    if not name or not candidates_path(name, split).exists():
        return out
    ce_ids, ce_idx, ce_scores = load_candidates(name, split)
    assert np.array_equal(ce_ids, query_ids)
    for row in range(len(pool)):
        score_of = dict(zip(ce_idx[row].tolist(), ce_scores[row].tolist()))
        out[row] = [score_of.get(item, np.nan) for item in pool[row].tolist()]   # NaN = missing for LightGBM
    return out


def simulated_competitors(data):
    """Competing queries of the simulated splits (the test queries compete with each other on test)."""
    return data.split(TRAIN) + data.split(VALID)


def query_level(scores, width):
    """Best score of the pool and its gap to the runner-up, repeated for every candidate (NaN if missing)."""
    filled = np.where(np.isnan(scores), -np.inf, scores)
    top2 = -np.sort(-filled, axis=1)[:, :2]
    top = np.where(np.isinf(top2[:, :1]), np.nan, top2[:, :1])
    gap = np.where(np.isinf(top2).any(axis=1, keepdims=True), np.nan, top2[:, :1] - top2[:, 1:2])
    return np.repeat(top, width, axis=1), np.repeat(gap, width, axis=1)


def memory_encoder_world(data, split, encoder):
    """Memory matrix + query competition of the review-to-review encoder in the split's world."""
    matrix, has = encoder.memory_matrix(split, len(data.catalog))
    if split == TEST:
        competitors, queries = data.test, encoder.queries(TEST, data.test)
    else:
        competitors = simulated_competitors(data)
        queries = np.concatenate([encoder.queries(TRAIN, data.split(TRAIN)), encoder.queries(VALID, data.split(VALID))])
    return matrix, has, Competition.compute(queries, matrix, competitors, TEMPERATURE)


def build_features(data, split, args, bm25, sources, product_competition, chunk=500):
    """Feature tensor [n, k, f] of the fused pool of `split`, computed in the split's own world."""
    # === 1. Candidate pool + the split's world (memory, memory BM25, competing queries) ===
    instances = data.split(split)
    query_ids, pool = rrf_pool(args.pool.split(","), split, k=args.k)       # -> n, k
    assert list(query_ids) == [inst["query_id"] for inst in instances]
    ce = cross_encoder_scores(args.ce, split, query_ids, pool)
    memory = data.memory(split)
    bm25_mem = BM25Retriever(data.catalog, TUNED_CONFIG, extra=data.memory_texts(memory))
    bm25_mem.fit_query_idf(data.train + data.test)                          # own vocabulary -> own query IDF
    views = {source.name: source.memory_view(memory) for source in sources}
    competitors = simulated_competitors(data) if split != TEST else data.test
    memory_competition = {s.name: s.competition(competitors, views[s.name].centroid, TEMPERATURE) for s in sources}
    has_memory = next(iter(views.values())).has_memory
    memory_encoders = [(enc, *memory_encoder_world(data, split, enc)) for enc in args.memory_encoders]

    # === 2. Features chunk by chunk (keeps the n x k x dim tensors small) ===
    parts = []
    for start in range(0, len(instances), chunk):
        inst, p = instances[start:start + chunk], pool[start:start + chunk]

        # --- lexical scores + cross-encoder ---
        feats = {
            "ce": ce[start:start + chunk],
            "bm25": np.take_along_axis(bm25.score_batch(inst), p, axis=1),
            "bm25_mem": np.take_along_axis(bm25_mem.score_batch(inst), p, axis=1),
            "has_memory": has_memory[p].astype(np.float32),
        }
        # --- dense scores per bi-encoder: product, memory, competition ---
        for source in sources:
            feats.update(source.pair_features(inst, p))
            memory_feats = source.memory_features(inst, p, views[source.name])
            feats.update(memory_feats)
            query = source.query(inst, "hybrid")                            # same vectors as the competitors
            sim = np.einsum("nd,nkd->nk", query, source.catalog[p])
            feats.update(product_competition[source.name].features(source.name, inst, p, sim))
            # the memory side: does this query match the memory of the candidate better than all others?
            missing = np.isnan(memory_feats[f"{source.name}_mem_mean"])
            memory_sim = np.einsum("nd,nkd->nk", query, views[source.name].centroid[p])
            for key, value in memory_competition[source.name].features(f"{source.name}_mem", inst, p, memory_sim).items():
                feats[key] = np.where(missing, np.nan, value)
            # query level: how clearly does some remembered product match this query at all?
            memory_mean = np.where(missing, -np.inf, memory_feats[f"{source.name}_mem_mean"])
            top2 = -np.sort(-memory_mean, axis=1)[:, :2]                    # best two remembered candidates
            feats[f"{source.name}_mem_query_top"] = np.repeat(np.where(np.isinf(top2[:, :1]), np.nan, top2[:, :1]), p.shape[1], axis=1)
            gap = np.where(np.isinf(top2).any(axis=1, keepdims=True), np.nan, top2[:, :1] - top2[:, 1:2])
            feats[f"{source.name}_mem_query_gap"] = np.repeat(gap, p.shape[1], axis=1)
        # --- review-to-review encoders: query vs memory reviews of each candidate ---
        for encoder, matrix, has, competition in memory_encoders:
            missing = ~has[p]
            q = encoder.queries(split, inst)
            sim = np.einsum("nd,nkd->nk", q, matrix[p])
            feats[f"{encoder.name}_sim"] = np.where(missing, np.nan, sim)
            for key, value in competition.features(encoder.name, inst, p, sim).items():
                feats[key] = np.where(missing, np.nan, value)
            feats[f"{encoder.name}_query_top"], feats[f"{encoder.name}_query_gap"] = query_level(feats[f"{encoder.name}_sim"], p.shape[1])

        # --- category agreement, lexical overlap ---
        feats.update(category_features(inst, p))
        feats.update(lexical_features(inst, p, data.catalog))

        # --- per-query transforms of the main scores: gap to best, z-score, rank ---
        relative = ["ce", "bm25", "bm25_mem"] + [f"{s.name}_{kind}" for s in sources for kind in ("concat", "dual", "mem_mean", "mem_dual")]
        relative += [f"{enc.name}_{kind}" for enc, *_ in memory_encoders for kind in ("sim", "dual")]
        for key in relative:
            rel, z = per_query_relative(feats[key])
            feats[f"{key}_rel"], feats[f"{key}_z"], feats[f"{key}_rank"] = rel, z, rank_within(feats[key])
        parts.append(feats)
    names = sorted(parts[0])                                                # fixed feature order
    x = np.stack([np.concatenate([part[name] for part in parts]) for name in names], axis=-1)   # -> n, k, num_features
    return query_ids, pool, x.astype(np.float32), names


def labels_for(data, split, pool):
    """1 for the gold product in the pool, else 0 -> n, k."""
    return (pool == data.gold(data.split(split))[:, None]).astype(np.float32)


def rank_with(model, x, pool):
    """Sort each pool by the model's scores."""
    n, k, f = x.shape
    scores = model.predict(x.reshape(-1, f)).reshape(n, k)
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(pool, order, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="bm25_mem,ft_e5-base,ft_e5-base_mem", help="candidate files fused into the pool")
    parser.add_argument("--k", type=int, default=100, help="pool size")
    parser.add_argument("--ce", default="reranker", help="cross-encoder candidate file ('' = no cross-encoder)")
    parser.add_argument("--sources", default="ft_e5-base", help="embedding files")
    parser.add_argument("--memory-encoders", default="", help="review-to-review embedding files ('' = none)")
    parser.add_argument("--name", default="ltr")
    parser.add_argument("--ablations", action="store_true", help="also fit models without each feature group")
    args = parser.parse_args()
    set_seed()

    # === 1. Shared resources: plain BM25, embeddings, product competition per world ===
    data = Dataset.load()
    bm25 = BM25Retriever(data.catalog, TUNED_CONFIG)
    bm25.fit_query_idf(data.train + data.test)
    sources = [EmbeddingSource(name) for name in args.sources.split(",")]
    args.memory_encoders = [MemoryEncoderSource(name) for name in args.memory_encoders.split(",") if name]
    simulated = simulated_competitors(data)
    competition = {split: {} for split in (TRAIN, VALID, TEST)}
    for source in sources:
        competition[TRAIN][source.name] = competition[VALID][source.name] = source.competition(simulated, source.catalog, TEMPERATURE)
        competition[TEST][source.name] = source.competition(data.test, source.catalog, TEMPERATURE)

    # === 2. Features for both simulated splits and test ===
    feats = {}
    for split in (TRAIN, VALID, TEST):
        feats[split] = build_features(data, split, args, bm25, sources, competition[split])
    names = feats[TRAIN][3]

    # === 3. LambdaMART: full model, then one model per removed feature group ===
    # LightGBM settings:
    #  - lambdarank optimises NDCG@10 (close to Recall@10 with a single relevant item)
    #  - feature / bagging fraction 0.8 against overfitting on 2,000 training queries
    params = dict(
        objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.03, num_leaves=31,
        min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
        lambdarank_truncation_level=20, seed=SEED, deterministic=True, verbose=-1, num_threads=8,
    )
    results = {"full": fit_and_submit(data, feats, names, params, args.name, list(range(len(names))))}
    if args.ablations:
        for group, members in feature_groups(names, sources + args.memory_encoders).items():
            keep = [i for i, name in enumerate(names) if name not in members]
            if members and keep:
                results[f"no_{group}"] = fit_and_submit(data, feats, names, params, f"{args.name}_no_{group}", keep, quiet=True)
    (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "logs" / f"{args.name}_ablations.json").write_text(json.dumps(results, indent=2))


def feature_groups(names, sources):
    """Feature groups removed one at a time in the ablation study."""
    groups = {
        "memory": [n for n in names if "mem" in n],
        "competition": [n for n in names if any(tag in n for tag in ("_dual", "_crowd", "_margin", "_is_best"))],
        "memory_competition": [n for n in names if "_mem_" in n and any(tag in n for tag in ("_dual", "_crowd", "_margin", "_is_best"))],
        "cross_encoder": [n for n in names if n.startswith("ce")],
        "bm25": [n for n in names if n.startswith("bm25") and not n.startswith("bm25_mem")],
        "category": [n for n in names if n.startswith("cat_")],
        "lexical": ["store_hit", "title_overlap", "number_overlap"],
    }
    for source in sources:
        groups[source.name] = [n for n in names if n.startswith(source.name + "_")]
    return groups


def fit_and_submit(data, feats, names, params, name, keep, quiet=False):
    """Train on ltr_sim (early stopping on dev_sim), report dev_sim, refit on both and write the test submission."""
    k = feats[TRAIN][1].shape[1]
    cols = [names[i] for i in keep]

    def lgb_data(x, y, num_queries):
        return lgb.Dataset(x[..., keep].reshape(-1, len(keep)), y.ravel(), group=[k] * num_queries, feature_name=cols)   # one group = one query pool

    def labelled(split):
        _, pool, x, _ = feats[split]
        return lgb_data(x, labels_for(data, split, pool), len(pool))

    # === 1. Train on ltr_sim, early stopping on dev_sim ===
    model = lgb.train(params, labelled(TRAIN), num_boost_round=2000, valid_sets=[labelled(VALID)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    # === 2. Dev report, overall and for seen / unseen products ===
    _, dev_pool, dev_x, _ = feats[VALID]
    dev = data.split(VALID)
    dev_gold = data.gold(dev)
    dev_ranked = rank_with(model, dev_x[..., keep], dev_pool)
    dev_metrics = report(dev_ranked, dev_gold, ks=(1, 10, 50))
    for group in ("seen", "unseen"):
        rows = np.array([inst["seen"] == (group == "seen") for inst in dev])
        dev_metrics[f"R@10_{group}"] = report(dev_ranked[rows], dev_gold[rows], ks=(10,))["R@10"]
    if not quiet:
        print(f"[{name}] {VALID} pool: {format_split_report(dev_pool, dev, dev_gold, ks=(1, 10, 50, 100))}")
        importance = dict(zip(cols, model.feature_importance("gain").round(1).tolist()))
        print("top features:", sorted(importance.items(), key=lambda kv: -kv[1])[:12])
        (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "logs" / f"{name}_importance.json").write_text(json.dumps(importance, indent=2))
        np.savez_compressed(                                                # dev rankings for the case studies
            OUT_DIR / "logs" / f"{name}_dev_ranking.npz",
            query_ids=np.array([inst["query_id"] for inst in dev]), ranked=dev_ranked[:, :20], gold=dev_gold,
            seen=np.array([inst["seen"] for inst in dev]),
        )
    print(f"[{name}] {VALID} LTR (best_iter={model.best_iteration}, {len(keep)} features): "
          f"{format_split_report(dev_ranked, dev, dev_gold, ks=(1, 10, 50))}", flush=True)

    # === 3. Refit on both simulated splits with the selected number of trees, then rank the test pools ===
    x_all = np.concatenate([feats[TRAIN][2], feats[VALID][2]])
    pool_all = np.concatenate([feats[TRAIN][1], feats[VALID][1]])
    y_all = np.concatenate([labels_for(data, TRAIN, feats[TRAIN][1]), labels_for(data, VALID, feats[VALID][1])])
    final = lgb.train(params | {"metric": "none"}, lgb_data(x_all, y_all, len(pool_all)),
                      num_boost_round=max(int(model.best_iteration * 1.1), 50))   # +10% trees for 2x data
    test_qids, test_pool, test_x, _ = feats[TEST]
    out = OUT_DIR / "submissions" / f"{name}.csv"
    write_submission(out, test_qids, rank_with(final, test_x[..., keep], test_pool), data.item_ids)
    validate_submission(out, data.test, data.item_ids)
    if not quiet:
        final.save_model(str(OUT_DIR / f"{name}_lgbm.txt"))
    return dev_metrics


if __name__ == "__main__":
    main()
