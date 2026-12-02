"""Evaluate one controller arm with paired seeds.

Paired selector protocol (e.g. RoboTwin Rep10, 10 tasks x 20 seeds):
  python scripts/evaluate.py --config configs/robotwin2.yaml --episodes 20 --out results/rt_passcritic.jsonl
Sequential memory protocol (100 episodes per task, memory resets at task boundaries):
  python scripts/evaluate.py --config configs/robotwin2.yaml --episodes 100 --seed-offset 1000 \
      memory.enabled=true --out results/rt_memory_on.jsonl
Any config entry can be overridden with dotted keys, e.g. controller.mode=scalar_gated.
CALVIN runs the official chain protocol and reports chain length per chain.
"""

import argparse
import json
from pathlib import Path

from passcritic.build import build_benchmark, build_controller, load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--episodes", type=int, default=20, help="episodes per task (chains for CALVIN)")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    env = build_benchmark(cfg)
    controller, dags = build_controller(cfg, env)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arm = {"mode": controller.cfg.mode, "recovery": controller.cfg.recovery, "memory": cfg.get("memory", {})}

    with out.open("w", encoding="utf-8") as f:
        if env.name == "calvin":
            for chain in range(args.seed_offset, args.seed_offset + args.episodes):
                length = 0
                for j in range(env.chain_length):
                    task = f"{chain}:{j}"
                    key = env.dag_key(task)
                    if controller.memory.cfg.enabled and key not in controller.memory.active:
                        controller.memory.reset_task(key)
                    res = controller.run_episode(env, dags[key], task, seed=chain, episode=chain, memory_key=key)
                    if not res.success:
                        break
                    length += 1
                f.write(json.dumps({"arm": arm, "chain": chain, "length": length}) + "\n")
                f.flush()
                print(f"chain {chain}: length {length}")
            return

        for task in args.tasks or env.tasks():
            controller.memory.reset_task(task)  # every task starts with an empty store
            for ep in range(args.episodes):
                seed = args.seed_offset + ep
                res = controller.run_episode(env, dags[task], task, seed=seed, episode=ep)
                kinds = [d.get("kind") for d in res.decisions]
                f.write(json.dumps({
                    "arm": arm, "task": task, "seed": seed, "success": res.success,
                    "decisions": len(kinds), "accepted": kinds.count("accept"),
                    "recovery_rounds": sum(d.get("rounds", 0) for d in res.decisions),
                    "trace": res.decisions,
                }) + "\n")
                f.flush()
                print(f"{task} seed {seed}: {'success' if res.success else 'fail'}")


if __name__ == "__main__":
    main()
