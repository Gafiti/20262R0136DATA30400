# Which Product Are These Reviews About?

DATA304 Big Data Analysis, final project (Fall 2026), student ID 2026952133.

Given five reviews of one product, the system returns the 10 most likely products from a catalog
of 50,000 items. Final Kaggle public Recall@10: **0.834** (0.836 when re-run from a fresh clone with `run_all.sh`).

## Approach

```
5 reviews ──┬─ BM25 (product text, + memory reviews) ───────────────┐
            ├─ fine-tuned bi-encoders (e5-base x2, e5-large) ──────┤  reciprocal-rank
            │    reviews -> product   |   reviews -> memory reviews│  fusion: top 100
            └─ review-to-review memory encoder ────────────────────┘       │
                                                                            v
          LambdaMART (LightGBM) over ~100 features per candidate:  BM25 scores, dense similarities,
          memory similarities, query competition (dual softmax, margin to the best rival query),
          cross-encoder scores (top 50), category agreement, lexical overlap  ->  top 10
```

Key observations behind the design:

- **About half of the test products are training products**, described in the test set by
  *different* reviews. The training reviews are therefore used as a *memory* of seen products
  (BM25 documents extended with them, dense similarity to them, a dedicated review-to-review encoder).
  An early version that excluded training products from the search scored exactly half of its dev
  score on Kaggle (0.40 vs 0.81), which revealed this.
- **Test conditions are simulated on held-out splits** (`dev_sim`, `ltr_sim`): a query keeps 3 of
  its 5 reviews; for half of the products the other 2 reviews become their memory. The fusion model is
  trained and validated only on these simulated splits, never on data the neural models were trained on.
- **Every product is described by at most one query**, so products that other queries match strongly
  are less likely to be the answer (dual-softmax "competition" features).

All pretrained checkpoints were checked for Amazon data in their training set
([docs/MODEL_PROVENANCE.md](docs/MODEL_PROVENANCE.md)). No external data and no LLM API were used.
All random seeds are fixed to 42.

## Repository layout

| Path | Content |
|---|---|
| `src/revmatch/` | library: data + splits + memory (`data.py`), BM25 (`bm25.py`), bi-encoders (`dense.py`), cross-encoder (`reranker.py`), category classifiers (`category.py`), LTR features (`features.py`), fusion, metrics, submission I/O |
| `scripts/` | pipeline stages: `run_bm25.py`, `train_biencoder.py`, `run_dense.py`, `train_memory_encoder.py`, `run_memory.py`, `run_category.py`, `train_reranker.py`, `run_reranker.py`, `run_ltr.py` |
| `experiments/bm25_grid.py` | BM25 ablation grid (report table) |
| `run_all.sh` | the whole pipeline from raw data to `2026952133_final.csv` |
| `docs/MODEL_PROVENANCE.md` | training data of every pretrained checkpoint |

## Reproduction

**1. Environment** (Python 3.12, one GPU with 24 GB, e.g. NVIDIA L4 or A10G):

```bash
git clone https://github.com/Gafiti/20262R0136DATA30400.git && cd 20262R0136DATA30400
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # torch 2.15 wheels for CUDA 13; use the PyTorch index for older drivers
```

**2. Data:** unzip the provided `project_release.zip` and put its files into `data/`
(`data/catalog.json`, `data/train_gold.json`, `data/test_queries.json`, `data/category_taxonomy.txt`).

**3a. Full run** (all models trained from the public checkpoints, ~9.5 h on one L4):

```bash
./run_all.sh
```

**3b. With the released models** (~2.2 h): download `data304_models.tar` (2.8 GB) from
[Google Drive](https://drive.google.com/file/d/1Ko7H_8cHjDkHKzZRGuvI1YDAuA22P1lI/view?usp=sharing) and unpack it in the repository root with `tar -xf data304_models.tar`; this
creates `models/biencoder_e5-base`, `models/biencoder_e5-base-r2`, `models/biencoder_e5-large`,
`models/memory_e5-base` and `models/reranker`. Then:

```bash
SKIP_TRAINING=1 ./run_all.sh
```

The submission is written to `2026952133_final.csv`; every stage also prints its dev metrics and
writes candidate lists to `outputs/candidates/`, embeddings to `outputs/embeddings/` and per-method
submissions to `outputs/submissions/`. `BASELINES=1 ./run_all.sh` additionally produces the zero-shot
dense and exclusion baselines of the results table.

## Results

Kaggle public Recall@10 and Recall@10 on the simulated dev split (`dev_sim`: 3-review queries,
2-review memories, so lower than test).

| Method | dev_sim | Kaggle |
|---|---|---|
| BM25, full catalog | 0.446 | 0.575 |
| BM25 + memory reviews | 0.489 | 0.644 |
| Dense retrieval, e5-base zero-shot | 0.438 | 0.520 |
| Bi-encoder fine-tuned, e5-large | 0.633 | 0.751 |
| LambdaMART fusion, training products excluded (wrong assumption) | – | 0.404 |
| LambdaMART fusion with memory | 0.700 | 0.829 |
| + query competition features | 0.711 | 0.834 |
| + review-to-review memory encoder (final) | 0.710 | 0.834 |
| final, re-run from a fresh clone (`SKIP_TRAINING=1 ./run_all.sh`) | 0.711 | 0.836 |

## Hardware and runtime

All GPU stages ran on an AWS SageMaker notebook instance (ml.g6.2xlarge: NVIDIA L4 24 GB, 8 vCPU,
32 GB RAM). Longest stages: e5-large fine-tuning ~2 h, cross-encoder fine-tuning ~1 h 50, cross-encoder
scoring ~1 h.
