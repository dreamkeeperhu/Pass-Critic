"""Collect offline counterfactual candidate groups on training tasks.

python scripts/collect_data.py --config configs/robotwin2.yaml --tasks-file splits/robotwin2_train.txt \
    --episodes 50 --out data/robotwin2
Each episode is written as one shard (torch.save of a list of groups).
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from passcritic.build import build_benchmark, build_estimator, build_policy, build_vision, load_config
from passcritic.dag import load_dags
from passcritic.data import CollectConfig, StageLibrary, collect_episode
from passcritic.features import ActionNormalizer
from passcritic.memory import MemoryConfig, OfflineStore
from passcritic.policy import CandidateSampler
from passcritic.progress import FrontierTracker


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tasks-file", default=None, help="one training task per line (disjoint from evaluation)")
    ap.add_argument("--episodes", type=int, default=50, help="episodes per task")
    ap.add_argument("--seed-offset", type=int, default=100_000, help="keeps collection seeds apart from test seeds")
    ap.add_argument("--use-estimator", action="store_true", help="critic inputs from the predicted frontier")
    ap.add_argument("--out", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    env = build_benchmark(cfg)
    vision, policy = build_vision(cfg), build_policy(cfg, env)
    dags = load_dags(cfg["dags"])
    sampler = CandidateSampler(policy, cfg.get("num_candidates", 8), cfg.get("num_families", 4),
                               cfg.get("family_correlation", 0.5), cfg.get("seed", 0))
    tasks = Path(args.tasks_file).read_text().split() if args.tasks_file else list(env.tasks())
    norm = ActionNormalizer(np.zeros(env.action_dim, np.float32), np.ones(env.action_dim, np.float32),
                            tuple(env.gripper_channels))
    estimator = build_estimator(cfg) if args.use_estimator else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ccfg = CollectConfig(**cfg.get("collect", {}))

    for task in tasks:
        key = env.dag_key(task) if hasattr(env, "dag_key") else task
        dag = dags[key]
        library = StageLibrary()
        store = OfflineStore(MemoryConfig(enabled=True))  # every task starts with an empty store
        for ep in range(args.episodes):
            seed = args.seed_offset + ep
            tracker = FrontierTracker(dag, estimator, vision) if estimator is not None else None
            groups = collect_episode(env, dag, task, seed, sampler=sampler, vision=vision, norm=norm,
                                     library=library, store=store, cfg=ccfg, episode=ep, tracker=tracker)
            torch.save(groups, out / f"{task.replace(':', '_')}_{ep:04d}.pt")
            print(f"{task} episode {ep}: {len(groups)} groups")


if __name__ == "__main__":
    main()
