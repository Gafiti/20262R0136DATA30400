"""Lexical retrieval with BM25 as a sparse matrix product.

Documents are product metadata (title boosted by repetition), queries are the five reviews of an
instance. BM25 document weights use Lucene's formulation; the query side uses a configurable
term-frequency transform, because the five concatenated reviews repeat product-specific words.
"""
import re
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import Stemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from tqdm import tqdm

from .data import clean_text, review_texts

_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")
_STEMMER = Stemmer.Stemmer("english")
_STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)             # sklearn list (much longer than Lucene's)


def analyze(text, stem=True, stopwords=True):
    """Lowercase word tokens -> stopwords removed -> Snowball stems."""
    tokens = _TOKEN_RE.findall(text.lower())
    if stopwords:
        tokens = [t for t in tokens if t not in _STOP_WORDS]
    return _STEMMER.stemWords(tokens) if stem else tokens


@dataclass
class BM25Config:
    k1: float = 1.2
    b: float = 0.75
    title_boost: int = 2          # the title is repeated this many times in the document
    use_description: bool = True
    stem: bool = True
    stopwords: bool = True
    query_tf: str = "raw"         # raw | binary | log | sqrt transform of query term counts
    query_idf_power: float = 1.5  # weight query terms by (review-collection IDF) ** power
    query_mode: str = "concat"    # concat: one query of all reviews; per_review: fuse 5 queries


# best setting of the dev grid search (experiments/bm25_grid.py)
TUNED_CONFIG = BM25Config(k1=2.0, b=0.9)


def build_documents(catalog, config, extra=None):
    """Product documents; `extra` maps a catalog index to text appended to it (memory reviews)."""
    extra = extra or {}
    docs = []
    for idx, item in enumerate(catalog):
        parts = [clean_text(item["title"])] * config.title_boost
        parts += [clean_text(item["store"]), clean_text(item["features"])]
        if config.use_description:
            parts.append(clean_text(item["description"]))
        parts.append(extra.get(idx, ""))
        docs.append(" ".join(parts))
    return docs


class BM25Retriever:
    """BM25 over the catalog as one sparse term x document weight matrix.

    - scoring a batch of queries = one sparse matrix product
    - query terms weighted by their IDF over the review collection (generic review words count less)
    """

    def __init__(self, catalog, config=BM25Config(), extra=None):
        self.config = config
        self.vectorizer = CountVectorizer(
            analyzer=lambda text: analyze(text, config.stem, config.stopwords), dtype=np.float32
        )
        counts = self.vectorizer.fit_transform(build_documents(catalog, config, extra)).tocoo()

        # === Lucene BM25 document weights ===
        num_docs = counts.shape[0]
        doc_len = np.asarray(counts.sum(axis=1)).ravel()
        doc_freq = np.bincount(counts.col, minlength=counts.shape[1])
        idf = np.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5)).astype(np.float32)
        tf = counts.data
        norm = config.k1 * (1.0 - config.b + config.b * doc_len[counts.row] / doc_len.mean())   # length normalisation
        weights = tf * (config.k1 + 1.0) / (tf + norm) * idf[counts.col]
        # term x document matrix so that (query x term) @ (term x doc) gives scores
        self.weights = sp.csr_matrix((weights, (counts.col, counts.row)), shape=(counts.shape[1], num_docs))
        self.num_docs = num_docs
        self.query_idf = None

    def fit_query_idf(self, instances):
        """IDF of each term over review instances: down-weights generic review vocabulary."""
        q = self.vectorizer.transform([" ".join(review_texts(inst)) for inst in instances])
        doc_freq = np.bincount(q.indices, minlength=q.shape[1])
        self.query_idf = np.log((1.0 + len(instances)) / (1.0 + doc_freq)).astype(np.float32) + 1.0

    def _query_matrix(self, texts):
        q = self.vectorizer.transform(texts).tocsr()                        # -> num_queries, vocab (term counts)
        transform = self.config.query_tf
        if transform == "binary":
            q.data[:] = 1.0
        elif transform == "log":
            q.data = 1.0 + np.log(q.data)
        elif transform == "sqrt":
            q.data = np.sqrt(q.data)
        if self.config.query_idf_power and self.query_idf is not None:
            q.data *= self.query_idf[q.indices] ** self.config.query_idf_power
        return q

    def score_batch(self, instances):
        """Dense score matrix [len(instances), num_docs]."""
        if self.config.query_mode == "concat":
            q = self._query_matrix([" ".join(review_texts(inst)) for inst in instances])
            return (q @ self.weights).toarray()
        reviews = [text for inst in instances for text in review_texts(inst)]
        per_review = (self._query_matrix(reviews) @ self.weights).toarray()
        peak = per_review.max(axis=1, keepdims=True)
        per_review /= np.where(peak > 0, peak, 1.0)          # each review contributes equally
        return per_review.reshape(len(instances), -1, self.num_docs).sum(axis=1)

    def retrieve(self, instances, mask=None, k=200, batch_size=256, show_progress=True):
        """Return (item_idx, scores) of the top-k items per instance, restricted to `mask`."""
        all_idx = np.zeros((len(instances), k), dtype=np.int32)
        all_scores = np.zeros((len(instances), k), dtype=np.float32)
        starts = range(0, len(instances), batch_size)
        for start in tqdm(starts, disable=not show_progress, desc="bm25"):
            scores = self.score_batch(instances[start:start + batch_size])
            if mask is not None:
                scores[:, ~mask] = -np.inf
            # unordered top-k (argpartition) -> sort only those k
            top = np.argpartition(-scores, k, axis=1)[:, :k]
            top_scores = np.take_along_axis(scores, top, axis=1)
            order = np.argsort(-top_scores, axis=1, kind="stable")
            all_idx[start:start + len(top)] = np.take_along_axis(top, order, axis=1)
            all_scores[start:start + len(top)] = np.take_along_axis(top_scores, order, axis=1)
        return all_idx, all_scores
