"""Evaluation metrics (official metric: Recall@10)."""
import numpy as np


def recall_at_k(ranked_idx, gold_idx, k=10):
    """Share of queries whose gold product is in the top k."""
    ranked_idx = np.asarray(ranked_idx)[:, :k]
    return float(np.mean((ranked_idx == np.asarray(gold_idx)[:, None]).any(axis=1)))


def mrr(ranked_idx, gold_idx):
    """Mean reciprocal rank (0 when the gold product is not in the list)."""
    ranked_idx = np.asarray(ranked_idx)
    hits = ranked_idx == np.asarray(gold_idx)[:, None]
    ranks = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, np.inf)
    return float(np.mean(1.0 / ranks))


def report(ranked_idx, gold_idx, ks=(1, 10, 50, 100, 200)):
    width = np.asarray(ranked_idx).shape[1]
    out = {f"R@{k}": recall_at_k(ranked_idx, gold_idx, k) for k in ks if k <= width}   # skip k beyond list length
    out["MRR"] = mrr(ranked_idx, gold_idx)
    return out


def format_report(metrics):
    return "  ".join(f"{key}={value:.4f}" for key, value in metrics.items())


def format_split_report(ranked_idx, instances, gold_idx, ks=(1, 10, 50, 100)):
    """Report for all instances and, for simulated queries, separately for seen and unseen products."""
    lines = [format_report(report(ranked_idx, gold_idx, ks))]
    if instances and "seen" in instances[0]:                               # only simulated splits carry the flag
        seen = np.array([inst["seen"] for inst in instances])
        ranked_idx, gold_idx = np.asarray(ranked_idx), np.asarray(gold_idx)
        for label, rows in (("seen", seen), ("unseen", ~seen)):
            if rows.any():
                lines.append(f"{label}: {format_report(report(ranked_idx[rows], gold_idx[rows], ks))}")
    return "  |  ".join(lines)
