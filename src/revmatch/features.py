"""Features for every (instance, candidate product) pair, used by the LambdaMART fusion model."""
import re
import warnings
from dataclasses import dataclass

import numpy as np

from .bm25 import analyze
from .category import agreement
from .data import clean_text, review_positions, review_texts, source_id
from .dense import normalize_rows, query_embeddings
from .utils import OUT_DIR

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


# === Per-query transforms of a score ===
def per_query_relative(x):
    """Score minus the best score in the instance's pool, and its z-score within the pool (NaN-aware)."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                     # all-NaN rows are fine -> NaN
        rel = x - np.nanmax(x, axis=1, keepdims=True)
        z = (x - np.nanmean(x, axis=1, keepdims=True)) / (np.nanstd(x, axis=1, keepdims=True) + 1e-6)
    return rel, z


def rank_within(x):
    """Rank of each candidate within its pool (missing scores rank last)."""
    filled = np.where(np.isnan(x), -np.inf, x)
    return np.argsort(np.argsort(-filled, axis=1, kind="stable"), axis=1).astype(np.float32)   # double argsort -> rank


# === Dense features ===
class EmbeddingSource:
    """Pre-computed embeddings of one bi-encoder: catalog, joined reviews and single reviews.

    `{name}.npz` holds the train and test instances; `{name}_sim.npz` the joined reviews of the
    simulated queries (their single reviews are rows of the original instances).
    """

    def __init__(self, name):
        data = np.load(OUT_DIR / "embeddings" / f"{name}.npz")
        self.name = name
        self.catalog = data["catalog"]                                      # -> num_items, dim
        self.review = data["review"]                                        # -> num_instances * 5, dim
        self.num_reviews = len(self.review) // len(data["query_ids"])
        self.review_row_of = {qid: row * self.num_reviews for row, qid in enumerate(data["query_ids"])}   # first review row
        concat, query_ids = [data["concat"]], list(data["query_ids"])
        sim_path = OUT_DIR / "embeddings" / f"{name}_sim.npz"
        if sim_path.exists():
            sim = np.load(sim_path)
            concat.append(sim["concat"])
            query_ids += list(sim["query_ids"])
        self.concat = np.concatenate(concat)
        self.concat_row_of = {qid: row for row, qid in enumerate(query_ids)}

    def concat_emb(self, instances):
        return self.concat[[self.concat_row_of[inst["query_id"]] for inst in instances]]

    def review_rows(self, instances):
        """[n, r] rows of each instance's own reviews (r is the same for all instances of a split)."""
        return np.array([[self.review_row_of[source_id(inst)] + pos for pos in review_positions(inst)] for inst in instances])

    def query(self, instances, mode):
        review = self.review[self.review_rows(instances).ravel()]
        return query_embeddings(self.concat_emb(instances), review, mode)

    def pair_features(self, instances, pool):
        """Similarity of the candidate to the joined reviews, the mean review and each single review."""
        cand = self.catalog[pool]                                           # -> n, k, dim
        review = self.review[self.review_rows(instances)]                   # -> n, r, dim
        per_review = np.einsum("nrd,nkd->nkr", review, cand)                # -> n, k, r
        mean_q = normalize_rows(review.mean(axis=1))
        return {
            f"{self.name}_concat": np.einsum("nd,nkd->nk", self.concat_emb(instances), cand),
            f"{self.name}_mean": np.einsum("nd,nkd->nk", mean_q, cand),
            f"{self.name}_rev_max": per_review.max(axis=2),                 # best single review
            f"{self.name}_rev_min": per_review.min(axis=2),                 # worst single review
        }

    # --- Memory of seen products ---
    def memory_view(self, memory):
        """Normalised mean embedding of each product's memory reviews (zero without memory) and the
        padded [num_items, width] review rows (-1 = none)."""
        width = max((len(refs) for refs in memory.values()), default=1)
        rows = np.full((len(self.catalog), width), -1, dtype=np.int64)
        for item, refs in memory.items():
            rows[item, :len(refs)] = [self.review_row_of[qid] + pos for qid, pos in refs]
        centroid = np.zeros_like(self.catalog)
        for col in range(width):                                            # column-wise sum keeps RAM low
            valid = rows[:, col] >= 0
            centroid[valid] += self.review[rows[valid, col]]
        return MemoryView(normalize_rows(centroid), rows)

    def memory_features(self, instances, pool, view):
        """Similarity of the instance's reviews to the memory reviews of each candidate (NaN without memory)."""
        has = view.rows[pool, 0] >= 0                                       # -> n, k
        centroid = view.centroid[pool]                                      # -> n, k, dim
        review = self.review[self.review_rows(instances)]                   # -> n, r, dim
        mean_q = normalize_rows(review.mean(axis=1))
        best = np.full(pool.shape, -np.inf, dtype=np.float32)
        for col in range(view.rows.shape[1]):                               # one memory review at a time
            rows = view.rows[pool, col]
            sims = np.einsum("nrd,nkd->nkr", review, self.review[np.maximum(rows, 0)]).max(axis=2)
            best = np.where(rows >= 0, np.maximum(best, sims), best)        # max over query x memory review pairs
        feats = {
            f"{self.name}_mem_concat": np.einsum("nd,nkd->nk", self.concat_emb(instances), centroid),
            f"{self.name}_mem_mean": np.einsum("nd,nkd->nk", mean_q, centroid),
            f"{self.name}_mem_max": best,
        }
        return {key: np.where(has, value, np.nan).astype(np.float32) for key, value in feats.items()}   # NaN = missing for LightGBM

    def competition(self, competitor_instances, docs, temperature=0.05):
        return Competition.compute(self.query(competitor_instances, "hybrid"), docs, competitor_instances, temperature)


@dataclass
class MemoryView:
    """Memory of seen products for one split: centroid -> num_items, dim | rows -> num_items, width."""

    centroid: np.ndarray
    rows: np.ndarray

    @property
    def has_memory(self):
        return self.rows[:, 0] >= 0


class MemoryEncoderSource:
    """Review-to-review embeddings of the queries and memories of every split world (run_memory.py)."""

    def __init__(self, name):
        data = np.load(OUT_DIR / "embeddings" / f"{name}.npz")
        self.name = name
        self.arrays = {key: data[key] for key in data.files}

    def memory_matrix(self, split, num_items):
        """Memory embedding of every catalog item (zero without memory) + has-memory mask."""
        items, memory = self.arrays[f"{split}_items"], self.arrays[f"{split}_memory"]
        matrix = np.zeros((num_items, memory.shape[1]), np.float32)         # -> num_items, dim
        matrix[items] = memory
        has = np.zeros(num_items, bool)
        has[items] = True
        return matrix, has

    def queries(self, split, instances):
        row_of = {qid: row for row, qid in enumerate(self.arrays[f"{split}_query_ids"])}
        return self.arrays[f"{split}_queries"][[row_of[inst["query_id"]] for inst in instances]]


# === Lexical and category features ===
def lexical_features(instances, pool, catalog):
    """Store-name mention, title-token overlap and shared numbers between reviews and product."""
    n, k = pool.shape
    store_hit = np.zeros((n, k), np.float32)
    title_overlap = np.zeros((n, k), np.float32)
    number_overlap = np.zeros((n, k), np.float32)
    title_tokens = {}                                                       # cache: item -> title tokens
    for row, inst in enumerate(instances):
        text = " ".join(review_texts(inst)).lower()
        tokens = set(analyze(text))
        numbers = set(_NUMBER_RE.findall(text))
        for col, item in enumerate(pool[row]):
            meta = catalog[item]
            store = clean_text(meta["store"]).lower()
            store_hit[row, col] = float(len(store) >= 3 and store in text)  # skip very short store names
            if item not in title_tokens:
                title_tokens[item] = set(analyze(clean_text(meta["title"])))
            title = title_tokens[item]
            title_overlap[row, col] = len(title & tokens) / max(len(title), 1)
            meta_numbers = set(_NUMBER_RE.findall(clean_text(meta["title"]) + " " + clean_text(meta["features"])))
            number_overlap[row, col] = len(meta_numbers & numbers)          # sizes, model numbers, counts
    return {"store_hit": store_hit, "title_overlap": title_overlap, "number_overlap": number_overlap}


def category_features(instances, pool):
    """Category agreement of reviews and candidate (precomputed classifier outputs)."""
    data = np.load(OUT_DIR / "features" / "category.npz")
    row_of = {qid: row for row, qid in enumerate(data["query_ids"])}
    review_probs = data["review_probs"][[row_of[inst["query_id"]] for inst in instances]].astype(np.float32)
    agree = agreement(review_probs, data["product_probs"], pool)
    return {"cat_agree": agree, "cat_log_agree": np.log(agree + 1e-4)}


# === Competition between queries ===
@dataclass
class Competition:
    """How strongly a set of competing queries matches every document (a product or a product's memory).

    Every product is described by at most one query, so a document that other queries match strongly
    is less likely to be the answer for this one. `lme` is the log-mean-exp of sim / T over the
    competitors (dual-softmax normaliser, independent of their number); `top1`, `top2` and `best` give the
    hard version: the two highest similarities and which competitor holds the highest.
    """

    lme: np.ndarray
    top1: np.ndarray
    top2: np.ndarray
    best: np.ndarray
    row_of: dict
    temperature: float

    @classmethod
    def compute(cls, queries, docs, competitor_instances, temperature, chunk=2048):
        num_docs = len(docs)
        lme, top1, top2 = (np.zeros(num_docs, np.float32) for _ in range(3))
        best = np.zeros(num_docs, np.int64)
        cols = np.arange(chunk)
        for start in range(0, num_docs, chunk):
            sims = queries @ docs[start:start + chunk].T                    # -> num_queries, chunk
            stop, width = start + sims.shape[1], sims.shape[1]

            # --- soft: log-mean-exp over all competitors (stable via the peak) ---
            scaled = sims / temperature
            peak = scaled.max(axis=0)
            lme[start:stop] = peak + np.log(np.exp(scaled - peak).mean(axis=0))

            # --- hard: best competitor + runner-up ---
            best[start:stop] = sims.argmax(axis=0)
            top1[start:stop] = sims[best[start:stop], cols[:width]]
            sims[best[start:stop], cols[:width]] = -np.inf                  # hide best -> max = runner-up
            top2[start:stop] = sims.max(axis=0)
        row_of = {inst["query_id"]: row for row, inst in enumerate(competitor_instances)}
        return cls(lme, top1, top2, best, row_of, temperature)

    def features(self, prefix, instances, pool, sim):
        """sim: [n, k] similarity of each instance (same query vectors as the competitors) to its pool."""
        rows = np.array([self.row_of[inst["query_id"]] for inst in instances])[:, None]
        is_best = self.best[pool] == rows                                   # this query wins the document
        rival = np.where(is_best, self.top2[pool], self.top1[pool])         # strongest other query
        return {
            f"{prefix}_dual": sim / self.temperature - self.lme[pool],
            f"{prefix}_crowd": self.lme[pool],
            f"{prefix}_margin": sim - rival,
            f"{prefix}_is_best": is_best.astype(np.float32),
        }
