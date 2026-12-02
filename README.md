# Pass-Critic

Official code for the AAAI 2027 paper **Pass-Critic: A Phase-Semantic Critic with Online-to-Offline Memory for Deployed Vision-Language-Action Policies**.

Pass-Critic is a test-time controller for a frozen VLA policy (π0.5). At every decision it samples one anchor and K−1 challenger action chunks. It then grounds each candidate in the inferred task progress and assigns one of four verdicts: **Progressing**, **Premature**, **Redundant**, or **Infeasible**. A challenger replaces the default chunk only if it is Progressing and passes a calibrated acceptance test. Otherwise the dominant failure verdict selects a bounded recovery. **Dual Memory** turns these judgments into cross-episode experience. It never changes the policy prompt or weights.

```
observation ─► progress estimator Φ ─► frontier z_t ─► progress-conditioned prompt
                                                   │
          frozen π0.5 ─► anchor + K−1 challengers (seed families) ◄── generation bias
                                                   │
         Pass-Critic (416-D features) ─► verdicts, rank, risk ◄── retrieval alignment
                                                   │
   admission + calibrated acceptance ─► execute │ else verdict-routed recovery (≤ B rounds)
                                                   │
       self-assessed frontier delta ─► online buffer ─► offline store (per task) ─► Dual Memory
```

## Code map

| Paper | Module |
|---|---|
| Task DAG, frontier (Eq. 1), two-pass LLM extraction (App. C.3) | `passcritic/dag.py` |
| Progress estimator Φ, 1536→256→1 on CLIP ViT-B/32 (App. D.5) | `passcritic/progress.py` |
| Progress-conditioned prompt, recovery instructions (App. C.2) | `passcritic/prompting.py` |
| Anchor, challengers, seed families (App. C.4) | `passcritic/policy.py` |
| Four-way verdicts (Eq. 2), set-level failure verdict | `passcritic/semantics.py` |
| 416-D candidate representation (Table S5) | `passcritic/features.py` |
| Shared-trunk critic and its losses (Eq. 3, App. D.4) | `passcritic/critic.py` |
| Harm-score calibration of τ (Algorithm S1, Proposition 1) | `passcritic/calibration.py` |
| Decision operator with bounded recovery (Eq. 4) | `passcritic/decision.py` |
| Online buffer, offline store, phase-aligned retrieval (Eq. 5), two pathways | `passcritic/memory.py` |
| Closed-loop controller and all evaluation arms | `passcritic/controller.py` |
| Offline counterfactual labels and synthetic perturbations | `passcritic/data.py` |
| Paired bootstrap, exact McNemar, sign-flip, Wilcoxon | `passcritic/stats.py` |
| RoboTwin 2.0, LIBERO-10, CALVIN ABC→D, ManiSkill3 adapters | `passcritic/envs/` |

## Installation

```bash
git clone https://github.com/dreamkeeperhu/Pass-Critic.git
cd Pass-Critic
pip install -e ".[dev]"
```

The policy runs through [OpenPI](https://github.com/Physical-Intelligence/openpi), so install it in the same environment. Each benchmark needs its official package:

- [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- [CALVIN](https://github.com/mees/calvin)
- [ManiSkill3](https://github.com/haosulab/ManiSkill)

Set the paths and the OpenPI config name of your π0.5 checkpoint in `configs/<benchmark>.yaml`.

Check that everything runs on a CPU-only synthetic task:

```bash
pytest -q
```

## Pipeline

All commands take a config, and any config entry can be overridden with dotted keys. For example, `controller.mode=scalar_gated memory.enabled=true`.

**1. Task DAGs.** Qwen3-4B-Instruct-2507 builds each DAG from the task instruction alone. You can optionally check the result against reference graphs.

```bash
python scripts/extract_dags.py --config configs/robotwin2.yaml --out dags/robotwin2.json \
    --reference dags/reference/robotwin2.json
```

**2. Counterfactual data on training tasks.** The training tasks must be disjoint from the evaluation tasks. At every decision the simulator state is saved, and each candidate is executed and then continued with the anchor policy. This yields the rank and risk targets. Stage-predicate transitions yield the phase and feasibility targets. Stage-shifted chunks taken from successful rollouts provide hard Premature and Redundant examples.

```bash
python scripts/collect_data.py --config configs/robotwin2.yaml --tasks-file splits/robotwin2_train.txt \
    --episodes 50 --out data/robotwin2
```

**3. Progress estimator and critic.** Both are validated on held-out tasks.

```bash
python scripts/train_progress.py --data data/robotwin2 data/libero10 --out checkpoints/progress.pt
python scripts/train_critic.py --data data/robotwin2 --gripper-channels 6 13 --out checkpoints/critic_robotwin2.pt
```

**4. Calibration of the acceptance threshold.** Use held-out calibration episodes with memory off and α = 0.10. The same procedure on rank-score margins gives the threshold of the scalar gated baseline.

```bash
python scripts/calibrate.py --critic checkpoints/critic_robotwin2.pt --data data/robotwin2_calib \
    --alpha 0.10 --out checkpoints/thresholds_robotwin2.json
```

**5. Evaluation and paired statistics.** Every arm shares candidates, seeds, and official checkers.

```bash
# paired selector study: 10 tasks x 20 seeds
python scripts/evaluate.py --config configs/robotwin2.yaml --episodes 20 controller.mode=greedy --out results/greedy.jsonl
python scripts/evaluate.py --config configs/robotwin2.yaml --episodes 20 --out results/passcritic.jsonl
python scripts/analyze.py results/greedy.jsonl results/passcritic.jsonl

# sequential memory study: 100 episodes per task, memory resets at task boundaries
python scripts/evaluate.py --config configs/robotwin2.yaml --episodes 100 --seed-offset 1000 --out results/mem_off.jsonl
python scripts/evaluate.py --config configs/robotwin2.yaml --episodes 100 --seed-offset 1000 memory.enabled=true --out results/mem_on.jsonl
```

### Arms

| Arm | Overrides |
|---|---|
| greedy decode (K = 1) | `controller.mode=greedy` |
| constant-anchor loop control | `controller.mode=constant_anchor` |
| Random-of-K | `controller.mode=random` |
| scalar, ungated / anchor-gated | `controller.mode=scalar_ungated` / `scalar_gated` |
| four-way, ungated / anchor-gated | `controller.mode=fourway_ungated` / `fourway_gated` |
| Pass-Critic (critic only) | `controller.mode=passcritic` |
| blind resampling instead of verdict routing | `controller.recovery=blind` |
| Pass-Critic + Dual Memory | `memory.enabled=true` |
| shuffled judgments | `memory.enabled=true memory.shuffle_judgments=true` |
| retrieval-alignment pathway only | `memory.enabled=true memory.generation_pathway=false` |
| generation-bias pathway only | `memory.enabled=true memory.retrieval_pathway=false` |

The four factorial cells (scalar or four-way output, ungated or anchor-gated) use the same critic. They differ only in which outputs the controller reads. `passcritic.stats.interaction_effect` computes the paired interaction.

## Deployment contract

During evaluation the controller never resets, forks, or probes the environment. It does not read privileged state, and it never sees the success signal. Only the evaluation harness calls `success()`. `get_state`, `set_state`, and `stage_labels` are used only for offline data collection. The memory outcome is the frontier change reported by the progress estimator, not any reward from the environment.

## Citation

```bibtex
@inproceedings{passcritic2027,
  title     = {Pass-Critic: A Phase-Semantic Critic with Online-to-Offline Memory for Deployed Vision-Language-Action Policies},
  author    = {Jianheng Hu and Yunpeng Zhang and Dongfang Xu and Dalong Du and Shuai Shen and Yang Li},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT
