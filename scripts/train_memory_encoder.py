"""Fine-tune a review-to-review encoder that recognises two review sets of the same product.

About half of the test products are training products, so the training reviews act as a memory of
seen products. The product-matching bi-encoder never learned to compare reviews with reviews; this
model does:
- every training instance is split into two disjoint review subsets (2-3 reviews each) -> positive pair
- negatives: the other subsets in the batch + one subset of a confusable product (hard negative)
- symmetric InfoNCE, both sides encoded as queries
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revmatch.data import Dataset, review_texts  # noqa: E402
from revmatch.dense import ENCODERS, BiEncoder, instance_query_texts, search  # noqa: E402
from revmatch.metrics import format_report, report  # noqa: E402
from revmatch.utils import REPO_ROOT, SEED, autocast, device, load_candidates, set_seed  # noqa: E402


def split_reviews(reviews, rng):
    """Random disjoint halves of a review set -> (2-3 reviews, the rest)."""
    reviews = list(reviews)
    rng.shuffle(reviews)
    size = rng.choice([2, 3])
    return " ".join(reviews[:size]), " ".join(reviews[size:])


@torch.no_grad()
def evaluate(encoder, data, args):
    """dev_sim seen queries: Recall of the product whose memory reviews match best."""
    dev = [inst for inst in data.split("dev_sim") if inst["seen"]]
    texts = data.memory_texts(data.memory("dev_sim"))
    items = sorted(texts)
    memory = encoder.encode([texts[item] for item in items], "query", args.max_len, show_progress=False)
    queries = encoder.encode(instance_query_texts(dev), "query", args.max_len, show_progress=False)
    idx, _ = search(queries, memory, k=100)
    ranked = np.array(items)[idx]                                           # memory row -> catalog index
    return report(ranked, data.gold(dev), ks=(1, 10, 50, 100))


def main():
    # === Settings ===
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="e5-base", choices=sorted(ENCODERS))
    parser.add_argument("--init", default=str(REPO_ROOT / "models" / "biencoder_e5-base-r2"), help="start checkpoint")
    parser.add_argument("--train-split", default="fit")
    parser.add_argument("--neg-source", default="ft_e5-base-r2", help="candidate file used to find confusable products")
    parser.add_argument("--neg-depth", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--out", default=str(REPO_ROOT / "models" / "memory_e5-base"))
    args = parser.parse_args()
    set_seed()
    rng = random.Random(SEED)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # === 1. Training instances + confusable instances (their products rank high for this one) ===
    data = Dataset.load()
    instances = data.split(args.train_split)
    reviews = [review_texts(inst) for inst in instances]
    row_of_item = {int(item): row for row, item in enumerate(data.gold(instances))}
    cand_qids, cand_idx, _ = load_candidates(args.neg_source, args.train_split)
    assert list(cand_qids) == [inst["query_id"] for inst in instances]
    confusable = [
        [row_of_item[i] for i in cand_idx[row, :args.neg_depth].tolist() if i in row_of_item and row_of_item[i] != row]
        for row in range(len(instances))
    ]
    print(f"instances with a confusable training product: {sum(map(bool, confusable))}/{len(instances)}", flush=True)

    # === 2. Model, optimizer, schedule ===
    encoder = BiEncoder(ENCODERS[args.encoder], args.init).to(device())
    encoder.model.gradient_checkpointing_enable()
    prefix = encoder.spec.query_prefix                                      # both sides are review sets
    steps_per_epoch = len(instances) // args.batch_size
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps_per_epoch * args.epochs), steps_per_epoch * args.epochs)

    print(f"epoch 0 dev_sim seen memory search: {format_report(evaluate(encoder, data, args))}", flush=True)

    # === 3. Training loop with dev evaluation, keep the best epoch ===
    history, best = [], -1.0
    for epoch in range(args.epochs):
        encoder.train()
        order = list(range(len(instances)))
        rng.shuffle(order)
        start, running = time.time(), 0.0
        for step in range(steps_per_epoch):
            # --- positive pairs (two halves of one instance) + one confusable half per instance ---
            batch = order[step * args.batch_size:(step + 1) * args.batch_size]
            halves = [split_reviews(reviews[i], rng) for i in batch]
            negatives = [rng.choice(confusable[i]) if confusable[i] else rng.randrange(len(instances)) for i in batch]
            left = [prefix + a for a, _ in halves]
            right = [prefix + b for _, b in halves] + [prefix + split_reviews(reviews[j], rng)[1] for j in negatives]
            right_rows = batch + negatives

            # --- symmetric InfoNCE, duplicates of the same instance masked ---
            with autocast():
                q = encoder(encoder.tokenize(left, args.max_len).to(device())).float()
                d = encoder(encoder.tokenize(right, args.max_len).to(device())).float()
            logits = q @ d.T / args.tau                                     # -> batch_size, 2 * batch_size
            target = torch.arange(len(batch), device=device())
            same = torch.tensor(right_rows, device=device())[None, :] == torch.tensor(batch, device=device())[:, None]
            same[target, target] = False
            logits = logits.masked_fill(same, -1e4)
            loss = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits[:, :len(batch)].T, target))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.item()
            if (step + 1) % 50 == 0:
                print(f"epoch {epoch + 1} step {step + 1}/{steps_per_epoch} | loss {running / 50:.4f} | {time.time() - start:.0f}s", flush=True)
                running = 0.0

        # --- dev evaluation + checkpoint ---
        metrics = evaluate(encoder, data, args)
        print(f"epoch {epoch + 1} dev_sim seen memory search: {format_report(metrics)}", flush=True)
        history.append({"epoch": epoch + 1, "train_seconds": round(time.time() - start), **metrics})
        if metrics["R@10"] > best:
            best = metrics["R@10"]
            encoder.model.save_pretrained(out_dir)
            encoder.tokenizer.save_pretrained(out_dir)
    (out_dir / "train_log.json").write_text(json.dumps({"args": vars(args), "history": history}, indent=2))
    print(f"\nBest dev_sim seen R@10: {best:.4f} | saved to {out_dir}")


if __name__ == "__main__":
    main()
