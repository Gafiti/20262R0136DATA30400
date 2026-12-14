"""Loading the provided files, text normalisation, data splits and candidate pools."""
import html
import json
import os
import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .utils import DATA_DIR, SEED

# === Split sizes ===
NUM_DEV = 2000                          # held-out instances for model selection
NUM_LTR = 2000                          # held-out instances for training the LambdaMART fusion

# === Simulated test conditions ===
# About half of the test products are training products, described in the test set by other reviews:
#  - a simulated query keeps 3 of the 5 reviews
#  - for a "seen" product the other 2 reviews become its memory (like the training reviews on test)
NUM_QUERY_REVIEWS = 3
SEEN_FRACTION = 0.5                     # share of test products that are training products (Kaggle finding)
SIM_SUFFIX = "_sim"                     # dev_sim, ltr_sim

_VIDEO_RE = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


# === Text helpers ===
def clean_text(text):
    """Remove HTML line breaks, video placeholders and redundant whitespace."""
    text = html.unescape(text or "")
    text = _VIDEO_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def product_text(item, fields=("title", "store", "features", "description"), sep=" | "):
    """Cleaned metadata fields of a product joined into one text (empty fields skipped)."""
    parts = [clean_text(item.get(field)) for field in fields]
    return sep.join(part for part in parts if part)


def review_texts(instance):
    return [clean_text(review["text"]) for review in instance["reviews"]]


def query_text(instance, sep=" "):
    return sep.join(review_texts(instance))


def source_id(instance):
    """Query id of the original instance (a simulated query is built from a training instance)."""
    return instance.get("source_id", instance["query_id"])


def review_positions(instance):
    """Positions of the instance's reviews within its original instance."""
    return instance.get("review_index", list(range(len(instance["reviews"]))))


def _load_json(name, data_dir):
    with open(data_dir / name, encoding="utf-8") as f:
        return json.load(f)


@dataclass
class Dataset:
    """All provided files plus the fixed train / ltr / dev split of the training instances."""

    catalog: list
    train: list
    test: list
    taxonomy: list

    # === Loading ===
    @classmethod
    def load(cls, data_dir=DATA_DIR):
        taxonomy_lines = (data_dir / "category_taxonomy.txt").read_text(encoding="utf-8").splitlines()
        data = cls(
            catalog=_load_json("catalog.json", data_dir),
            train=_load_json("train_gold.json", data_dir),
            test=_load_json("test_queries.json", data_dir),
            taxonomy=[line.strip() for line in taxonomy_lines if line.strip()],
        )
        smoke = int(os.environ.get("REVMATCH_SMOKE", "0"))                 # REVMATCH_SMOKE=N -> tiny subset
        return data._shrink(smoke) if smoke else data

    def _shrink(self, num_train):
        """Tiny deterministic subset for local smoke tests of the pipeline (never used for results)."""
        train = self.train[:num_train]
        keep = {inst["item_id"] for inst in train} | {item["item_id"] for item in self.catalog[:1000]}
        return Dataset(
            catalog=[item for item in self.catalog if item["item_id"] in keep],
            train=train, test=self.test[:max(num_train // 4, 10)], taxonomy=self.taxonomy,
        )

    # === Splits ===
    @property
    def num_dev(self):
        return min(NUM_DEV, len(self.train) // 10)                          # smaller for smoke tests

    @property
    def num_ltr(self):
        return min(NUM_LTR, len(self.train) // 10)

    @cached_property
    def item_ids(self):
        return [item["item_id"] for item in self.catalog]

    @cached_property
    def item_index(self):
        return {item_id: idx for idx, item_id in enumerate(self.item_ids)}  # item_id -> catalog row

    @cached_property
    def split_order(self):
        """Deterministic permutation of the training instances (seed 42)."""
        return np.random.RandomState(SEED).permutation(len(self.train))

    def split(self, name):
        """Return the instances of a split.

        dev:   2,000 held-out instances for model selection.
        ltr:   2,000 instances reserved for training the final learning-to-rank fusion.
        fit:   the remaining 16,000 instances for training neural models.
        train: all 20,000 instances (fit + ltr + dev).
        test:  the 19,858 Kaggle test instances.
        <split>_sim: simulated test queries built from a held-out split (see `simulate`).
        """
        if name.endswith(SIM_SUFFIX):
            return self.simulate(self.split(name[:-len(SIM_SUFFIX)]))
        order = self.split_order
        if name == "test":
            return self.test
        if name == "train":
            return self.train
        dev_end, ltr_end = self.num_dev, self.num_dev + self.num_ltr
        if name == "dev":
            idx = order[:dev_end]
        elif name == "ltr":
            idx = order[dev_end:ltr_end]
        elif name == "fit":
            idx = order[ltr_end:]
        elif name == "fit+ltr":
            idx = order[dev_end:]
        else:
            raise ValueError(f"unknown split: {name}")
        return [self.train[i] for i in sorted(idx)]                         # keep file order inside a split

    def gold(self, instances):
        """Catalog index of each instance's correct product."""
        return np.array([self.item_index[inst["item_id"]] for inst in instances], dtype=np.int64)

    # === Simulated queries and the memory of seen products ===
    @cached_property
    def train_by_id(self):
        return {inst["query_id"]: inst for inst in self.train}

    @cached_property
    def review_order(self):
        """Fixed random order of the reviews of every training instance (seed 42).

        The first NUM_QUERY_REVIEWS reviews form the simulated query, the rest the simulated memory.
        """
        rng = np.random.RandomState(SEED)
        return {inst["query_id"]: rng.permutation(len(inst["reviews"])) for inst in self.train}

    @cached_property
    def seen_flags(self):
        """Fixed random choice (seed 43) of which training products count as seen in a simulation."""
        rng = np.random.RandomState(SEED + 1)                               # independent of the review order
        return {inst["query_id"]: bool(seen) for inst, seen in zip(self.train, rng.rand(len(self.train)) < SEEN_FRACTION)}

    def simulate(self, instances):
        """Simulated test queries: 3 of the 5 reviews, and a flag for whether the product counts as seen."""
        out = []
        for inst in instances:
            positions = sorted(self.review_order[inst["query_id"]][:NUM_QUERY_REVIEWS].tolist())
            out.append({
                "query_id": inst["query_id"] + "#sim",                      # own id -> own embeddings / features
                "source_id": inst["query_id"],
                "item_id": inst["item_id"],
                "category_path": inst["category_path"],
                "reviews": [inst["reviews"][pos] for pos in positions],
                "review_index": positions,                                  # rows of the original review embeddings
                "seen": self.seen_flags[inst["query_id"]],
            })
        return out

    def memory(self, split):
        """Training reviews of already-seen products, as available when answering `split`.

        Returns {catalog index: [(query id of a training instance, review position), ...]}.
        test:         every training instance with all five reviews.
        <split>_sim:  the training instances outside <split> with the 2 reviews that are not in their
                      simulated query, plus the 2 held-out reviews of each seen simulated query, so the
                      correct and the wrong products have memories of the same size.
        other splits: the training instances outside the split with all five reviews.
        """
        def add(inst, positions):
            memory.setdefault(self.item_index[inst["item_id"]], []).extend((inst["query_id"], int(p)) for p in positions)

        memory = {}
        if split == "test":
            for inst in self.train:
                add(inst, range(len(inst["reviews"])))
            return memory
        simulated = split.endswith(SIM_SUFFIX)
        own = {source_id(inst) for inst in self.split(split)}
        for inst in self.train:
            if inst["query_id"] in own:
                if simulated and self.seen_flags[inst["query_id"]]:         # unseen products get no memory
                    add(inst, self.review_order[inst["query_id"]][NUM_QUERY_REVIEWS:])
            elif simulated:
                add(inst, self.review_order[inst["query_id"]][NUM_QUERY_REVIEWS:])   # same size as a seen memory
            else:
                add(inst, range(len(inst["reviews"])))
        return memory

    def memory_texts(self, memory):
        """Joined memory reviews of every product that has a memory."""
        return {
            item: " ".join(clean_text(self.train_by_id[qid]["reviews"][pos]["text"]) for qid, pos in refs)
            for item, refs in memory.items()
        }

    def candidate_mask(self, split):
        """Boolean mask over the catalog without the training products of other splits.

        Only used for the unseen-product evaluation (model selection of the bi-encoder, and the
        exclusion ablation): about half of the test products are training products, so the final
        pipeline always searches the full catalog.
        """
        held_out = {source_id(inst) for inst in self.split(split)} if split != "test" else set()
        mask = np.ones(len(self.catalog), dtype=bool)
        for inst in self.train:
            if inst["query_id"] not in held_out:
                mask[self.item_index[inst["item_id"]]] = False
        return mask
