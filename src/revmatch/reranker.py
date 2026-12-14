"""Cross-encoder reranker: reads the reviews and a candidate product jointly and outputs a score."""
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .utils import autocast, device

# Pretrained on MS MARCO passage ranking only (see docs/MODEL_PROVENANCE.md).
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L12-v2"


class CrossEncoder(torch.nn.Module):
    """Pretrained sequence-pair classifier with one output logit = relevance score."""

    def __init__(self, name_or_path=DEFAULT_RERANKER, max_length=512):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=1)
        self.max_length = max_length

    def tokenize(self, queries, docs):
        # longest_first trims the (longer) review side before the product side
        return self.tokenizer(
            queries, docs, padding=True, truncation="longest_first", max_length=self.max_length, return_tensors="pt"
        )

    def forward(self, batch):
        return self.model(**batch).logits.squeeze(-1)                     # -> batch_size

    @torch.no_grad()
    def score(self, queries, docs, batch_size=256, show_progress=True):
        """Score aligned (query, doc) pairs; pairs are length-sorted for efficient batching."""
        order = np.argsort([-(len(q) + len(d)) for q, d in zip(queries, docs)], kind="stable")
        out = np.zeros(len(queries), dtype=np.float32)
        self.eval()
        for start in tqdm(range(0, len(order), batch_size), disable=not show_progress, desc="rerank"):
            idx = order[start:start + batch_size]
            batch = self.tokenize([queries[i] for i in idx], [docs[i] for i in idx]).to(device())
            with autocast():
                out[idx] = self(batch).float().cpu().numpy()               # write back in original order
        return out

    def save(self, path):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


def rerank_pool(model, instances, pool, catalog_texts, query_fn, batch_size=256, show_progress=True):
    """Cross-encoder scores for every (instance, pooled candidate): returns [n, k] scores."""
    queries = [query_fn(inst) for inst in instances]
    q_list = [queries[row] for row in range(len(instances)) for _ in range(pool.shape[1])]   # flatten n x k pairs
    d_list = [catalog_texts[item] for row in pool for item in row]
    scores = model.score(q_list, d_list, batch_size=batch_size, show_progress=show_progress)
    return scores.reshape(pool.shape)


def sort_by_scores(pool, scores):
    """Reorder each pool by descending score -> ranked items, ranked scores."""
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(pool, order, 1), np.take_along_axis(scores, order, 1)
