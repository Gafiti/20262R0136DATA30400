"""Dense retrieval: transformer bi-encoders, embedding of reviews / products, masked top-k search."""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from .data import product_text, review_texts
from .utils import autocast, device


@dataclass(frozen=True)
class EncoderSpec:
    """How a pretrained checkpoint expects its inputs (pooling and prefixes)."""

    name: str
    pooling: str = "mean"
    query_prefix: str = ""
    doc_prefix: str = ""


# Only checkpoints whose documented training data contains no Amazon product data
# (see docs/MODEL_PROVENANCE.md).
ENCODERS = {
    "e5-base": EncoderSpec("intfloat/e5-base-v2", "mean", "query: ", "passage: "),
    "e5-large": EncoderSpec("intfloat/e5-large-v2", "mean", "query: ", "passage: "),
    "contriever": EncoderSpec("facebook/contriever-msmarco", "mean"),
    "tasb": EncoderSpec("sentence-transformers/msmarco-distilbert-base-tas-b", "cls"),
}


class BiEncoder(torch.nn.Module):
    """Shared transformer for reviews and products -> L2-normalised embeddings (cosine = dot product)."""

    def __init__(self, spec, path=None):
        super().__init__()
        self.spec = spec
        self.tokenizer = AutoTokenizer.from_pretrained(path or spec.name)   # path = fine-tuned checkpoint
        self.model = AutoModel.from_pretrained(path or spec.name)

    def forward(self, batch):
        hidden = self.model(**batch).last_hidden_state                      # -> batch_size, seq_len, dim
        if self.spec.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            # mean pooling over real tokens only (padding masked out)
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        return F.normalize(pooled, dim=-1)                                  # -> batch_size, dim

    def tokenize(self, texts, max_length):
        return self.tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")

    @torch.no_grad()
    def encode(self, texts, kind, max_length, batch_size=128, show_progress=True):
        """Embed texts (kind: 'query' or 'doc'), sorted by length for efficient padding."""
        prefix = self.spec.query_prefix if kind == "query" else self.spec.doc_prefix
        texts = [prefix + text for text in texts]
        order = np.argsort([-len(text) for text in texts], kind="stable")   # longest first -> little padding
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        self.eval()
        for start in tqdm(range(0, len(texts), batch_size), disable=not show_progress, desc=f"encode {kind}"):
            idx = order[start:start + batch_size]
            batch = self.tokenize([texts[i] for i in idx], max_length).to(device())
            with autocast():
                emb = self(batch)
            out[idx] = emb.float().cpu().numpy()                            # back to original order
        return out


# === Texts to embed ===
def catalog_texts(catalog):
    return [product_text(item) for item in catalog]


def instance_query_texts(instances):
    """One query per instance: the five reviews joined (truncated by the tokenizer)."""
    return [" ".join(review_texts(inst)) for inst in instances]


def instance_review_texts(instances):
    """Five queries per instance, flattened in instance order."""
    return [text for inst in instances for text in review_texts(inst)]


# === Search and query vectors ===
def search(query_emb, doc_emb, mask=None, k=300, batch_size=1024):
    """Exact inner-product search (GPU when available), restricted to items allowed by `mask`."""
    dtype = torch.float16 if device() == "cuda" else torch.float32
    docs = torch.from_numpy(doc_emb).to(device(), dtype)
    allowed = None if mask is None else torch.from_numpy(mask).to(device())
    all_idx, all_scores = [], []
    for start in range(0, len(query_emb), batch_size):
        q = torch.from_numpy(query_emb[start:start + batch_size]).to(device(), dtype)
        scores = (q @ docs.T).float()                                       # -> batch_size, num_docs
        if allowed is not None:
            scores[:, ~allowed] = -torch.inf
        top_scores, top_idx = scores.topk(min(k, scores.shape[1]), dim=1)
        all_idx.append(top_idx.cpu().numpy())
        all_scores.append(top_scores.cpu().numpy())
    return np.concatenate(all_idx).astype(np.int32), np.concatenate(all_scores)


def normalize_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)   # zero rows stay zero


def query_embeddings(concat_emb, review_emb, mode):
    """Combine the per-instance views into one query vector.

    concat: embedding of the joined reviews; mean: average of the five review embeddings;
    hybrid: average of both (each view captures different evidence).
    """
    mean_emb = normalize_rows(review_emb.reshape(len(concat_emb), -1, review_emb.shape[1]).mean(axis=1))
    if mode == "concat":
        return concat_emb
    if mode == "mean":
        return mean_emb
    if mode == "hybrid":
        return normalize_rows(concat_emb + mean_emb)
    raise ValueError(mode)


def embed_everything(encoder, data, doc_len=512, query_len=512, review_len=256, batch_size=128):
    """Embeddings of the catalog and of both query views for train and test instances."""
    instances = data.train + data.test
    return {
        "catalog": encoder.encode(catalog_texts(data.catalog), "doc", doc_len, batch_size),
        "concat": encoder.encode(instance_query_texts(instances), "query", query_len, batch_size),
        "review": encoder.encode(instance_review_texts(instances), "query", review_len, batch_size * 2),   # short texts -> bigger batches
        "query_ids": np.array([inst["query_id"] for inst in instances]),
    }
