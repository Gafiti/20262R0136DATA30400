"""Fine-tune a bi-encoder on (five reviews -> product) pairs with a contrastive InfoNCE loss.

Negatives: all other products in the batch plus BM25 hard negatives. Augmentation: every epoch
each instance is shown with a random subset and order of its reviews, so the model learns to
match even when only part of the evidence is available.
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

from revmatch.data import Dataset, review_texts  # noqa: E402
from revmatch.dense import ENCODERS, BiEncoder, catalog_texts, instance_query_texts, search  # noqa: E402
from revmatch.metrics import format_report, report  # noqa: E402
from revmatch.utils import REPO_ROOT, SEED, autocast, device, load_candidates, set_seed  # noqa: E402


def sample_query(reviews, rng, full_prob):
    """All reviews (shuffled) with probability `full_prob`, otherwise a random subset of 2-4."""
    reviews = list(reviews)
    rng.shuffle(reviews)
    if rng.random() >= full_prob:
        reviews = reviews[:rng.randint(2, 4)]
    return " ".join(reviews)


def contrastive_loss(q, d, doc_items, gold, tau, symmetric):
    """InfoNCE over [positives | hard negatives]; documents equal to a query's gold item are masked."""
    logits = q @ d.T / tau                                                  # -> batch_size, batch_size * (1 + hard_negs)
    batch = q.shape[0]
    target = torch.arange(batch, device=q.device)                           # positive of query i = document i
    same_item = doc_items[None, :] == gold[:, None]                         # duplicates of the gold elsewhere
    same_item[target, target] = False
    logits = logits.masked_fill(same_item, -1e4)                            # never treat the gold as a negative
    loss = F.cross_entropy(logits, target)
    if symmetric:
        loss = 0.5 * (loss + F.cross_entropy(logits[:, :batch].T, target))   # + product -> reviews direction
    return loss


@torch.no_grad()
def evaluate(encoder, data, catalog, args):
    """Dev Recall over unseen products only (model selection)."""
    dev = data.split("dev")
    doc_emb = encoder.encode(catalog, "doc", args.doc_len, show_progress=False)
    q_emb = encoder.encode(instance_query_texts(dev), "query", args.query_len, show_progress=False)
    idx, _ = search(q_emb, doc_emb, data.candidate_mask("dev"), k=100)
    return report(idx, data.gold(dev), ks=(1, 10, 50, 100))


def main():
    # === Settings ===
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="e5-base", choices=sorted(ENCODERS))
    parser.add_argument("--train-split", default="fit")
    parser.add_argument("--neg-source", default="bm25", help="candidate file used for hard negatives")
    parser.add_argument("--neg-depth", type=int, default=50)
    parser.add_argument("--hard-negs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--full-prob", type=float, default=0.5)
    parser.add_argument("--symmetric", action="store_true")
    parser.add_argument("--query-len", type=int, default=512)
    parser.add_argument("--doc-len", type=int, default=384)
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()
    set_seed()
    rng = random.Random(SEED)
    out_dir = Path(args.out or REPO_ROOT / "models" / f"biencoder_{args.encoder}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # === 1. Training pairs + hard negatives ===
    data = Dataset.load()
    catalog = catalog_texts(data.catalog)
    instances = data.split(args.train_split)
    gold = data.gold(instances)
    reviews = [review_texts(inst) for inst in instances]
    cand_qids, cand_idx, _ = load_candidates(args.neg_source, args.train_split)
    assert list(cand_qids) == [inst["query_id"] for inst in instances]
    negatives = [[i for i in row[:args.neg_depth] if i != g] for row, g in zip(cand_idx, gold)]   # top retrieved minus gold

    # === 2. Model, optimizer, schedule ===
    encoder = BiEncoder(ENCODERS[args.encoder]).to(device())
    encoder.model.gradient_checkpointing_enable()                           # long inputs -> save GPU memory
    steps_per_epoch = len(instances) // args.batch_size
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps_per_epoch * args.epochs), steps_per_epoch * args.epochs)   # 10% warmup
    q_prefix, d_prefix = encoder.spec.query_prefix, encoder.spec.doc_prefix

    # === 3. Training loop with dev evaluation, keep the best epoch ===
    history, best = [], -1.0
    for epoch in range(args.epochs):
        encoder.train()
        order = list(range(len(instances)))
        rng.shuffle(order)
        start, running = time.time(), 0.0
        for step in range(steps_per_epoch):
            # --- build the batch: queries, gold products, hard negatives ---
            batch = order[step * args.batch_size:(step + 1) * args.batch_size]
            queries = [q_prefix + sample_query(reviews[i], rng, args.full_prob) for i in batch]
            doc_items = [int(gold[i]) for i in batch]
            doc_items += [neg for i in batch for neg in rng.sample(negatives[i], args.hard_negs)]
            docs = [d_prefix + catalog[i] for i in doc_items]

            # --- forward + loss + update ---
            with autocast():
                q = encoder(encoder.tokenize(queries, args.query_len).to(device()))
                d = encoder(encoder.tokenize(docs, args.doc_len).to(device()))
            loss = contrastive_loss(
                q.float(), d.float(),
                torch.tensor(doc_items, device=device()), torch.tensor(gold[batch], device=device()),
                args.tau, args.symmetric,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.item()
            if (step + 1) % 50 == 0:
                print(f"epoch {epoch + 1} step {step + 1}/{steps_per_epoch} loss {running / 50:.4f} "
                      f"({time.time() - start:.0f}s)", flush=True)
                running = 0.0

        # --- dev evaluation + checkpoint ---
        entry = {"epoch": epoch + 1, "train_seconds": round(time.time() - start)}
        if not args.no_eval:
            entry.update(evaluate(encoder, data, catalog, args))
            print(f"epoch {epoch + 1} dev: {format_report({k: v for k, v in entry.items() if k.startswith(('R@', 'MRR'))})}", flush=True)
        history.append(entry)
        score = entry.get("R@10", epoch)                                    # without eval: keep the last epoch
        if score > best:
            best = score
            encoder.model.save_pretrained(out_dir)
            encoder.tokenizer.save_pretrained(out_dir)
    (out_dir / "train_log.json").write_text(json.dumps({"args": vars(args), "history": history}, indent=2))
    print(f"saved best checkpoint (dev R@10={best:.4f}) to {out_dir}")


if __name__ == "__main__":
    main()
