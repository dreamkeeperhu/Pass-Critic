"""Compare two evaluation files with the paired statistics of the paper.

python scripts/analyze.py results/rt_greedy.jsonl results/rt_passcritic.jsonl
Episodes are paired by (task, seed); CALVIN files are paired by chain.
"""

import argparse
import json

import numpy as np

from passcritic.stats import mcnemar_exact, paired_bootstrap_ci, sign_flip_test, wilcoxon_signed_rank


def load(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if rows and "chain" in rows[0]:
        return {("chain", r["chain"]): r["length"] for r in rows}, True
    return {(r["task"], r["seed"]): bool(r["success"]) for r in rows}, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("method")
    args = ap.parse_args()
    a, chains = load(args.baseline)
    b, _ = load(args.method)
    keys = sorted(set(a) & set(b))
    xa = np.array([a[k] for k in keys], float)
    xb = np.array([b[k] for k in keys], float)

    if chains:
        print(json.dumps({
            "chains": len(keys), "baseline_avg_len": xa.mean(), "method_avg_len": xb.mean(),
            "len5_baseline": float((xa == 5).mean()), "len5_method": float((xb == 5).mean()),
            "sign_flip_p": sign_flip_test(xa, xb),
        }, indent=2))
        return

    tasks = [k[0] for k in keys]
    diff, lo, hi = paired_bootstrap_ci(xa, xb)
    _, tlo, thi = paired_bootstrap_ci(xa, xb, clusters=tasks)
    per_task = sorted(set(tasks))
    ta = [xa[[t == u for t in tasks]].mean() for u in per_task]
    tb = [xb[[t == u for t in tasks]].mean() for u in per_task]
    print(json.dumps({
        "episodes": len(keys),
        "baseline_sr": 100 * xa.mean(), "method_sr": 100 * xb.mean(),
        "delta_pp": diff, "ci95": [lo, hi], "task_bootstrap_ci95": [tlo, thi],
        "mcnemar": mcnemar_exact(xa.astype(bool), xb.astype(bool)),
        "tasks_improved": int(sum(y > x for x, y in zip(ta, tb))), "tasks": len(per_task),
        "wilcoxon_p": wilcoxon_signed_rank(ta, tb) if len(per_task) > 1 else None,
    }, indent=2))


if __name__ == "__main__":
    main()
