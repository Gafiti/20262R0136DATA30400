#!/bin/bash
# ==========================================================
# Reproduce the final Kaggle submission end to end
# ==========================================================
#   ./run_all.sh                   full pipeline incl. all model training (~9.5 h on one NVIDIA L4)
#   SKIP_TRAINING=1 ./run_all.sh   use the released checkpoints in models/ (~2.2 h, see README)
#   BASELINES=1 ./run_all.sh       also produce the baseline rows of the results table
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
export TOKENIZERS_PARALLELISM=false

SOURCES=ft_e5-base-r2,ft_e5-base,ft_e5-large                                   # bi-encoders used as LTR features
CE_POOL=bm25_mem,ft_e5-base-r2,ft_e5-base-r2_mem,ft_e5-base,ft_e5-base_mem,ft_e5-large,ft_e5-large_mem   # pool scored by the cross-encoder
POOL=$CE_POOL,memory_e5-base                                                   # LTR pool: + memory encoder candidates
train() { [ "${SKIP_TRAINING:-0}" = "1" ] || "$@"; }                         # training stages skipped with SKIP_TRAINING=1

# === 1. BM25 candidates (product documents, and documents + memory reviews) ===
echo "== 1/9 BM25"
$PY scripts/run_bm25.py

# === 2. Bi-encoder round 1: e5-base, BM25 hard negatives ===
echo "== 2/9 bi-encoder e5-base"
train $PY scripts/train_biencoder.py --encoder e5-base --symmetric --batch-size 128 --lr 3e-5
$PY scripts/run_dense.py --encoder e5-base --checkpoint models/biencoder_e5-base --name ft_e5-base --doc-len 384

# === 3. Bi-encoder round 2: hard negatives mined with round 1 ===
echo "== 3/9 bi-encoder e5-base round 2"
train $PY scripts/train_biencoder.py --encoder e5-base --symmetric --batch-size 128 --lr 3e-5 --epochs 4 \
    --neg-source ft_e5-base --out models/biencoder_e5-base-r2
$PY scripts/run_dense.py --encoder e5-base --checkpoint models/biencoder_e5-base-r2 --name ft_e5-base-r2 --doc-len 384

# === 4. Bi-encoder e5-large ===
echo "== 4/9 bi-encoder e5-large"
train $PY scripts/train_biencoder.py --encoder e5-large --symmetric --batch-size 64 --lr 2e-5 --epochs 3 \
    --out models/biencoder_e5-large
$PY scripts/run_dense.py --encoder e5-large --checkpoint models/biencoder_e5-large --name ft_e5-large --doc-len 384 --batch-size 64

# === 5. Review-to-review encoder for the memory of seen products ===
echo "== 5/9 memory encoder"
train $PY scripts/train_memory_encoder.py --epochs 3
$PY scripts/run_memory.py

# === 6. Category classifiers ===
echo "== 6/9 category classifiers"
$PY scripts/run_category.py

# === 7. Cross-encoder: listwise fine-tuning + scores for the top 50 of each fused pool ===
echo "== 7/9 cross-encoder"
train $PY scripts/train_reranker.py
$PY scripts/run_reranker.py --sources "$CE_POOL" --k 50 --name reranker_c

# === 8. LambdaMART fusion -> submission ===
echo "== 8/9 LambdaMART fusion"
$PY scripts/run_ltr.py --name final --ce reranker_c --sources "$SOURCES" --memory-encoders memory_e5-base --pool "$POOL"
cp outputs/submissions/final.csv 2026952133_final.csv

# === 9. Optional baselines for the results table ===
if [ "${BASELINES:-0}" = "1" ]; then
  echo "== 9/9 baselines"
  $PY scripts/run_dense.py --encoder e5-base                                 # zero-shot dense retrieval
  $PY scripts/run_bm25.py --exclude-train                                    # exclusion ablation
fi
echo "done: 2026952133_final.csv"
