"""Calibrate the acceptance threshold tau with the harm-score procedure (Algorithm S1).

python scripts/calibrate.py --critic checkpoints/critic.pt --data data/robotwin2_calib \
    --alpha 0.10 --p-min 0.5 --r-max 0.5 --out checkpoints/thresholds.json
Calibration episodes must be disjoint from the evaluation split and are scored
with memory off. The same procedure on rank-score margins gives the threshold
of the scalar anchor-gated baseline (written next to the output).
"""

import argparse
import glob

import torch

from passcritic.calibration import OverrideRecord, Thresholds, calibrate
from passcritic.critic import load_critic
from passcritic.data import group_to_inputs
from passcritic.decision import admitted_set
from passcritic.features import ActionNormalizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--critic", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--p-min", type=float, default=0.5)
    ap.add_argument("--r-max", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, meta = load_critic(args.critic, args.device)
    norm = ActionNormalizer.from_dict(meta["normalizer"])
    screen = Thresholds(tau=0.0, p_min=args.p_min, r_max=args.r_max)
    fourway, scalar = [], []
    for shard in sorted(p for d in args.data for p in glob.glob(f"{d}/*.pt")):
        for g in torch.load(shard, weights_only=False):
            episode = f"{g['task']}#{g['episode']}"
            g = {**g, "memory": g["memory"] * 0.0}  # memory off
            with torch.no_grad():
                out = model(group_to_inputs(g, norm).to(args.device))
            out_cpu = type(out)(*(x.cpu() for x in (out.phase_logits, out.feasibility_logit, out.rank, out.risk_logit)))
            risk = g["labels"]["risk"]
            fourway.append(OverrideRecord(episode, 0.0, False))  # sentinel: every episode is counted
            scalar.append(OverrideRecord(episode, 0.0, False))
            admitted = admitted_set(out_cpu, screen)
            if admitted:
                k = max(admitted, key=lambda i: float(out_cpu.rank[i]))
                margin = float(out_cpu.rank[k] - out_cpu.rank[0])
                if margin > 0:
                    fourway.append(OverrideRecord(episode, margin, bool(risk[k] > 0)))
            k = 1 + int(out_cpu.rank[1:].argmax())
            margin = float(out_cpu.rank[k] - out_cpu.rank[0])
            if margin > 0:
                scalar.append(OverrideRecord(episode, margin, bool(risk[k] > 0)))

    th = calibrate(fourway, alpha=args.alpha, p_min=args.p_min, r_max=args.r_max)
    th_scalar = calibrate(scalar, alpha=args.alpha, p_min=0.0, r_max=1.0)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(th.to_json())
    with open(args.out.replace(".json", "_scalar.json"), "w", encoding="utf-8") as f:
        f.write(th_scalar.to_json())
    print(f"n={th.n} alpha={th.alpha} tau={th.tau} (scalar tau={th_scalar.tau})")


if __name__ == "__main__":
    main()
