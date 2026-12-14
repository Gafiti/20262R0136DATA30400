"""Seeding, paths and candidate-file I/O shared by all pipeline stages."""
import os
import random
from pathlib import Path

import numpy as np

# === Paths and seed ===
SEED = 42                                                                   # fixed seed required by the project
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("REVMATCH_DATA", REPO_ROOT / "data"))        # provided files (override via env)
OUT_DIR = Path(os.environ.get("REVMATCH_OUT", REPO_ROOT / "outputs"))       # candidates, embeddings, submissions


# === Device helpers ===
def device():
    """CUDA when available (all real runs), CPU only for small local smoke tests."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def autocast():
    """bfloat16 mixed precision on the GPU, full precision on the CPU."""
    import contextlib

    import torch
    if torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def set_seed(seed=SEED):
    """Fix all random seeds required by the project guidelines."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return                                                              # numpy-only stages
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# === Candidate files: ranked lists per split ===
def candidates_path(name, split):
    return OUT_DIR / "candidates" / f"{name}_{split}.npz"


def save_candidates(name, split, query_ids, item_idx, scores):
    """Store a ranked candidate list (item_idx, scores -> num_queries, k)."""
    path = candidates_path(name, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        query_ids=np.asarray(query_ids),
        item_idx=np.asarray(item_idx, dtype=np.int32),                      # catalog indices, best first
        scores=np.asarray(scores, dtype=np.float32),
    )
    return path


def load_candidates(name, split):
    data = np.load(candidates_path(name, split))
    return data["query_ids"], data["item_idx"], data["scores"]
