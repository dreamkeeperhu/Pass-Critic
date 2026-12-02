"""Extract task DAGs with Qwen3-4B-Instruct-2507 (two-pass protocol, App. C.3).

python scripts/extract_dags.py --config configs/robotwin2.yaml --out dags/robotwin2.json \
    [--reference dags/reference/robotwin2.json]
"""

import argparse
import json

from passcritic.build import build_benchmark, load_config
from passcritic.dag import HFGenerator, dag_agreement, extract_dag, load_dags, save_dags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--reference", default=None, help="reference DAGs for the agreement check")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config(args.config)
    env = build_benchmark(cfg)
    generate = HFGenerator(args.model, device=args.device)
    dags, traces = {}, {}
    keys = {}
    for task in env.tasks():
        key = env.dag_key(task) if hasattr(env, "dag_key") else task
        keys.setdefault(key, task)
    for key, task in keys.items():
        dag, trace = extract_dag(generate, task=key, instruction=env.instruction(task), bimanual=env.bimanual)
        dags[key], traces[key] = dag, trace
        print(f"{key}: {len(dag.stages)} stages via {trace['source']}")
    save_dags(dags, args.out)
    with open(args.out.replace(".json", ".trace.json"), "w", encoding="utf-8") as f:
        json.dump(traces, f, indent=2)

    if args.reference:
        ref = load_dags(args.reference)
        rows = [dag_agreement(dags[k], ref[k]) for k in dags if k in ref]
        n = len(rows)
        print(json.dumps({
            "tasks": n,
            "stage_set": sum(r["stage_set"] for r in rows) / n,
            "ordering": sum(r["ordering"] for r in rows) / n,
            "exact_task_rate": sum(r["exact"] for r in rows) / n,
        }, indent=2))


if __name__ == "__main__":
    main()
