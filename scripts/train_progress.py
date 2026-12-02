"""Train the progress estimator Phi (1536 -> 256 -> 1, App. D.5) on collected shards.

python scripts/train_progress.py --data data/robotwin2 data/libero10 --out checkpoints/progress.pt
The reference view of each episode is its first frame after reset. Tasks are
split task-disjointly for validation.
"""

import argparse
import glob
import random

import torch
import torch.nn.functional as F

from passcritic.data import task_disjoint_split
from passcritic.progress import ProgressEstimator


def load_examples(paths):
    xs, ys, tasks = [], [], []
    for shard in paths:
        groups = torch.load(shard, weights_only=False)
        if not groups:
            continue
        reference = groups[0]["pooled"].float()
        for g in groups:
            feats = ProgressEstimator.features(g["pooled"].float(), reference, g["stage_embs"].float())
            xs.append(feats)
            ys.append(torch.tensor(g["stage_labels"], dtype=torch.float32))
            tasks += [g["task"]] * feats.shape[0]
    return torch.cat(xs), torch.cat(ys), tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    shards = sorted(p for d in args.data for p in glob.glob(f"{d}/*.pt"))
    x, y, tasks = load_examples(shards)
    train_tasks, _ = task_disjoint_split(sorted(set(tasks)), args.val_fraction, args.seed)
    is_train = torch.tensor([t in train_tasks for t in tasks])
    model = ProgressEstimator()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    idx = is_train.nonzero().squeeze(1).tolist()
    best = (float("inf"), None)
    for epoch in range(args.epochs):
        model.train()
        random.Random(args.seed + epoch).shuffle(idx)
        for i in range(0, len(idx), args.batch_size):
            b = idx[i:i + args.batch_size]
            loss = F.binary_cross_entropy_with_logits(model(x[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(x[~is_train])
            val = F.binary_cross_entropy_with_logits(logits, y[~is_train]).item()
            acc = ((logits > 0).float() == y[~is_train]).float().mean().item()
        print(f"epoch {epoch}: val_bce={val:.4f} val_stage_acc={acc:.4f}")
        if val < best[0]:
            best = (val, {k: v.clone() for k, v in model.state_dict().items()})
    torch.save({"state_dict": best[1], "train_tasks": sorted(train_tasks)}, args.out)


if __name__ == "__main__":
    main()
