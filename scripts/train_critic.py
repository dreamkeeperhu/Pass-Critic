"""Train Pass-Critic on task-disjoint counterfactual groups (App. D.4).

python scripts/train_critic.py --data data/robotwin2 --out checkpoints/critic.pt
Reports the offline hard-slice top-1 (groups with at most 50% success-reaching
candidates and at least one) on held-out tasks, with a Wilson interval.
"""

import argparse
import glob
import math
import random

import numpy as np
import torch

from passcritic.critic import LossWeights, PassCritic, critic_loss, save_critic
from passcritic.data import group_labels, group_to_inputs, task_disjoint_split
from passcritic.features import ActionNormalizer
from passcritic.semantics import Verdict


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


@torch.no_grad()
def evaluate(model, groups, norm, device):
    model.eval()
    losses, hits, n_hard = [], 0, 0
    for g in groups:
        out = model(group_to_inputs(g, norm).to(device))
        losses.append(critic_loss(out, group_labels(g).to(device))["total"].item())
        success = g["labels"]["rank"]
        if 0 < success.sum() <= 0.5 * len(success):
            post = out.posterior
            prog = [k for k, v in enumerate(post.hard) if v is Verdict.PROGRESSING]
            pick = max(prog, key=lambda k: float(out.rank[k])) if prog else int(out.rank.argmax())
            hits += int(success[pick] > 0)
            n_hard += 1
    return float(np.mean(losses)), hits, n_hard


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--groups-per-step", type=int, default=16)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--gripper-channels", type=int, nargs="*", default=[],
                    help="e.g. 6 13 for RoboTwin 2.0, 6 for LIBERO / CALVIN / ManiSkill3")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    groups = [g for d in args.data for p in sorted(glob.glob(f"{d}/*.pt")) for g in torch.load(p, weights_only=False)]
    tasks = sorted({g["task"] for g in groups})
    train_tasks, val_tasks = task_disjoint_split(tasks, args.val_fraction, args.seed)
    train = [g for g in groups if g["task"] in train_tasks]
    val = [g for g in groups if g["task"] in val_tasks]
    actions = np.concatenate([g["actions"] for g in train])
    norm = ActionNormalizer.fit(actions, tuple(args.gripper_channels))
    print(f"{len(train)} train groups ({len(train_tasks)} tasks), {len(val)} val groups ({len(val_tasks)} tasks)")

    model = PassCritic().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    weights = LossWeights()
    best = (float("inf"), None)
    for epoch in range(args.epochs):
        model.train()
        random.Random(args.seed + epoch).shuffle(train)
        for i in range(0, len(train), args.groups_per_step):
            batch = train[i:i + args.groups_per_step]
            loss = sum(critic_loss(model(group_to_inputs(g, norm).to(args.device)),
                                   group_labels(g).to(args.device), weights)["total"] for g in batch) / len(batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        val_loss, hits, n_hard = evaluate(model, val, norm, args.device)
        lo, hi = wilson(hits, n_hard)
        print(f"epoch {epoch}: val_loss={val_loss:.4f} hard_top1={hits}/{n_hard} [{lo:.3f}, {hi:.3f}]")
        if val_loss < best[0]:
            best = (val_loss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    save_critic(model, args.out, normalizer=norm.to_dict(), train_tasks=sorted(train_tasks),
                val_tasks=sorted(val_tasks))


if __name__ == "__main__":
    main()
