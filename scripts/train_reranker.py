"""Fine-tune the cross-encoder reranker with a listwise learning-to-rank objective.

For every training instance a group of 1 positive + (G-1) hard negatives is drawn from the fused
first-stage candidate pool; the loss is softmax cross-entropy over the group (ListNet-style
top-1 listwise loss), i.e. the model learns to put the gold product above its strongest rivals.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revmatch.data import Dataset, product_text, review_texts  # noqa: E402
from revmatch.fusion import rrf_pool  # noqa: E402
from revmatch.metrics import format_report, report  # noqa: E402
from revmatch.reranker import DEFAULT_RERANKER, CrossEncoder, rerank_pool, sort_by_scores  # noqa: E402
from revmatch.utils import REPO_ROOT, SEED, autocast, device, set_seed  # noqa: E402


def joined_reviews(instance):
    return " ".join(review_texts(instance))


def main():
    # === Settings ===
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=DEFAULT_RERANKER)
    parser.add_argument("--sources", default="bm25,ft_e5-base", help="comma-separated candidate files")
    parser.add_argument("--train-split", default="fit")
    parser.add_argument("--neg-depth", type=int, default=50)
    parser.add_argument("--group", type=int, default=16)
    parser.add_argument("--batch-queries", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--eval-k", type=int, default=100)
    parser.add_argument("--max-train", type=int, default=0, help="debug: limit training instances")
    parser.add_argument("--out", default=str(REPO_ROOT / "models" / "reranker"))
    args = parser.parse_args()
    set_seed()
    rng = random.Random(SEED)
    sources = args.sources.split(",")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # === 1. Training groups: gold + hard negatives from the fused first-stage pool ===
    data = Dataset.load()
    catalog = [product_text(item) for item in data.catalog]
    train = data.split(args.train_split)
    if args.max_train:
        train = train[:args.max_train]
    gold = data.gold(train)
    _, pool = rrf_pool(sources, args.train_split, k=args.neg_depth)
    pool = pool[:len(train)]
    negatives = [[int(i) for i in row if i != g] for row, g in zip(pool, gold)]
    reviews = [review_texts(inst) for inst in train]

    dev = data.split("dev")
    _, dev_pool = rrf_pool(sources, "dev", k=args.eval_k)
    dev_gold = data.gold(dev)
    print(f"dev pool recall@{args.eval_k}: {report(dev_pool, dev_gold, ks=(10, args.eval_k))}", flush=True)

    # === 2. Model, optimizer, schedule ===
    model = CrossEncoder(args.base, args.max_length).to(device())
    model.model.gradient_checkpointing_enable()
    steps_per_epoch = len(train) // args.batch_queries
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps_per_epoch * args.epochs), steps_per_epoch * args.epochs)   # 10% warmup

    # === 3. Training loop with dev reranking, keep the best epoch ===
    history, best = [], -1.0
    for epoch in range(args.epochs):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        start, running = time.time(), 0.0
        for step in range(steps_per_epoch):
            # --- one group per query: gold first, then G-1 sampled negatives ---
            queries, docs = [], []
            for i in order[step * args.batch_queries:(step + 1) * args.batch_queries]:
                shuffled = list(reviews[i])
                rng.shuffle(shuffled)            # truncation then keeps a different subset each time
                query = " ".join(shuffled)
                group = [int(gold[i])] + rng.sample(negatives[i], args.group - 1)
                queries += [query] * args.group
                docs += [catalog[item] for item in group]

            # --- listwise loss: softmax over each group, target = position 0 ---
            with autocast():
                logits = model(model.tokenize(queries, docs).to(device())).float()
            logits = logits.view(-1, args.group)                            # -> batch_queries, group
            loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=device()))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.item()
            if (step + 1) % 100 == 0:
                print(f"epoch {epoch + 1} step {step + 1}/{steps_per_epoch} loss {running / 100:.4f} ({time.time() - start:.0f}s)", flush=True)
                running = 0.0

        # --- dev reranking + checkpoint ---
        scores = rerank_pool(model, dev, dev_pool, catalog, joined_reviews, show_progress=False)
        ranked, _ = sort_by_scores(dev_pool, scores)
        metrics = report(ranked, dev_gold, ks=(1, 10, 50))
        print(f"epoch {epoch + 1} dev rerank: {format_report(metrics)}", flush=True)
        history.append({"epoch": epoch + 1, "train_seconds": round(time.time() - start), **metrics})
        if metrics["R@10"] > best:
            best = metrics["R@10"]
            model.save(out_dir)
    (out_dir / "train_log.json").write_text(json.dumps({"args": vars(args), "history": history}, indent=2))
    print(f"saved best reranker (dev R@10={best:.4f}) to {out_dir}")


if __name__ == "__main__":
    main()
