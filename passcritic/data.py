"""Offline counterfactual data for Pass-Critic and the progress estimator (App. D.1).

Training-time only: the simulator state is saved at each decision and every
candidate is executed and continued with the anchor policy, which gives

  rank      counterfactual success of the candidate path,
  risk      the candidate path fails where the anchor path succeeds,
  phase /   from predicate transitions: a chunk that completes a frontier stage
  feasible  is (frontier, feasible). Otherwise its target stage is attributed by
            the nearest stage-tagged chunk from successful rollouts of the task,
            and its phase is that stage's relation to the frontier (a frontier
            target without a transition is Infeasible).

Synthetic perturbations insert chunks recorded at other stages of successful
rollouts, which yields past (Redundant) and future (Premature) examples with
realistic low-level statistics. Memory features are built sequentially per
task, and a fraction of groups is stored with zeroed memory so that the critic
also serves the memory-off setting.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .dag import TaskDAG
from .envs.base import Benchmark
from .features import ActionNormalizer, DecisionInputs, action_raw_features, graph_state_vector
from .memory import MemoryRecord, OfflineStore, OnlineBuffer, action_summary
from .policy import Candidate, CandidateSampler
from .progress import ProgressState, stage_text, state_from_probs
from .prompting import progress_prompt
from .semantics import Phase


@dataclass
class CollectConfig:
    max_decisions: int = 64
    continuation_decisions: int = 64
    explore_prob: float = 0.2  # execute a random challenger instead of the anchor on the main path
    perturbations: int = 2  # synthetic stage-shifted chunks added per group
    memory_dropout: float = 0.5
    seed: int = 0


@dataclass
class StageLibrary:
    """Chunks from successful rollouts tagged with the stage they completed."""

    summaries: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    stages: list[str] = field(default_factory=list)

    def add(self, actions: np.ndarray, summary: np.ndarray, stage: str) -> None:
        self.actions.append(actions)
        self.summaries.append(summary)
        self.stages.append(stage)

    def attribute(self, summary: np.ndarray) -> str | None:
        if not self.summaries:
            return None
        mat = np.stack(self.summaries)
        sims = mat @ summary / (np.linalg.norm(mat, axis=1) * np.linalg.norm(summary) + 1e-8)
        return self.stages[int(np.argmax(sims))]

    def sample_other_stage(self, rng: random.Random, exclude: set[str]) -> tuple[np.ndarray, str] | None:
        pool = [i for i, s in enumerate(self.stages) if s not in exclude]
        if not pool:
            return None
        i = rng.choice(pool)
        return self.actions[i], self.stages[i]


def privileged_state(env: Benchmark, dag: TaskDAG, task: str) -> ProgressState:
    labels = env.stage_labels(task)
    return state_from_probs(dag, {sid: float(labels.get(sid, False)) for sid in dag.ids})


def anchor_continuation(env: Benchmark, dag: TaskDAG, task: str, sampler: CandidateSampler, obs,
                        max_decisions: int) -> bool:
    """Continue with the anchor policy from the current simulator state."""

    for _ in range(max_decisions):
        if env.done():
            break
        prompt = progress_prompt(dag, privileged_state(env, dag, task))
        obs = env.step_chunk(sampler.policy.infer(obs.policy_input, prompt, noise=None))
    return bool(env.success())


def collect_episode(env: Benchmark, dag: TaskDAG, task: str, seed: int, *, sampler: CandidateSampler, vision,
                    norm: ActionNormalizer, library: StageLibrary, store: OfflineStore, cfg: CollectConfig,
                    episode: int, tracker=None) -> list[dict[str, Any]]:
    """Collect labelled candidate groups along one rollout of ``task``.

    Labels use privileged stage predicates. The critic input uses the frontier
    predicted by ``tracker`` when one is given, as at deployment.
    """

    rng = random.Random(cfg.seed * 1_000_003 + seed)
    obs = env.reset(task, seed)
    task_emb = vision.encode_text([dag.instruction])[0]
    stage_embs = vision.encode_text([stage_text(dag.instruction, s.description) for s in dag.stages]).half()
    pooled, tokens = vision.encode_views(obs.views)
    if tracker is not None:
        tracker.reset(obs.views, current=pooled)
    buffer, groups, trajectory = OnlineBuffer(), [], []

    for t in range(cfg.max_decisions):
        if env.done():
            break
        before = privileged_state(env, dag, task)
        seen = tracker.update(obs.views, current=pooled) if tracker is not None else before
        prompt = progress_prompt(dag, seen)
        cset = sampler.sample(obs.policy_input, prompt, episode_seed=seed, decision=t)
        num_policy = len(cset.candidates)
        synthetic: dict[int, str] = {}
        for j in range(cfg.perturbations):  # stage-shifted chunks from successful rollouts
            picked = library.sample_other_stage(rng, exclude=set(before.frontier))
            if picked is not None:
                synthetic[num_policy + j] = picked[1]
                cset.candidates.append(Candidate(num_policy + j, picked[0], -2, -1, 0))

        snapshot = env.get_state()
        successes, gained_all = [], []
        for cand in cset.candidates:
            branch = env.set_state(snapshot)
            branch = env.step_chunk(cand.actions)
            after = privileged_state(env, dag, task)
            gained_all.append([s for s in after.completed if s not in before.completed and s in before.frontier])
            successes.append(anchor_continuation(env, dag, task, sampler, branch, cfg.continuation_decisions))

        summaries = [action_summary(c.actions, norm) for c in cset.candidates]
        labels = {"rank": [], "risk": [], "phase": [], "feasible": []}
        for k, (cand, success, gained) in enumerate(zip(cset.candidates, successes, gained_all)):
            if gained:
                phase, feasible = Phase.FRONTIER, 1.0
            else:
                target = synthetic.get(k) or library.attribute(summaries[k])
                phase = Phase(dag.relation(target, before.completed)) if target in dag.ids else Phase.FRONTIER
                feasible = 0.0
            labels["rank"].append(float(success))
            labels["risk"].append(float(successes[0] and not success))
            labels["phase"].append(int(phase))
            labels["feasible"].append(feasible)

        if rng.random() < cfg.memory_dropout:
            memory = np.zeros((len(cset.candidates), 24), np.float32)
        else:
            memory = np.stack([store.alignment_features(store.retrieve(task, seen.frontier, s), c.family)
                               for s, c in zip(summaries, cset.candidates)])
        active_text = dag.stages[dag.index(seen.stage)].description if seen.stage else "task complete"
        groups.append({
            "task": task, "episode": episode, "seed": seed, "t": t,
            "actions": cset.actions().astype(np.float32),
            "graph": graph_state_vector(dag, seen, decision_fraction=t / cfg.max_decisions),
            "task_emb": task_emb.half(), "stage_emb": vision.encode_text([active_text])[0].half(),
            "view_tokens": tokens.half(), "pooled": pooled.half(), "memory": memory,
            "stage_labels": [float(s in before.completed) for s in dag.ids],
            "stage_embs": stage_embs,  # [S, 512] task-stage texts for the progress estimator
            "labels": {k: np.asarray(v, np.float32) for k, v in labels.items()},
            "families": [c.family for c in cset.candidates],
        })

        # Advance the main path: anchor, or occasionally a policy challenger for coverage.
        k = rng.randrange(1, num_policy) if rng.random() < cfg.explore_prob else 0
        env.set_state(snapshot)
        obs = env.step_chunk(cset.candidates[k].actions)
        pooled, tokens = vision.encode_views(obs.views)
        after = privileged_state(env, dag, task)
        trajectory.append((cset.candidates[k].actions, summaries[k], before, after))
        delta = (len(after.completed) - len(before.completed)) / len(dag.stages)
        buffer.write(MemoryRecord(task, episode, t, seen.stage or "done", cset.candidates[k].family, 0,
                                  summaries[k].tolist(), "progressing" if delta > 0 else "infeasible",
                                  [0.0] * 4, 0.0, 0.0, float(delta)))

    if env.success():  # successful rollouts populate the stage library
        for actions, summary, before, after in trajectory:
            for s in after.completed:
                if s not in before.completed:
                    library.add(actions, summary, s)
    store.consolidate(buffer)
    return groups


# ------------------------------------------------------------------ dataset
def group_to_inputs(group: dict[str, Any], norm: ActionNormalizer) -> DecisionInputs:
    return DecisionInputs(
        action_raw=torch.from_numpy(action_raw_features(group["actions"], norm)),
        graph=torch.as_tensor(group["graph"], dtype=torch.float32),
        task_emb=group["task_emb"].float(),
        stage_emb=group["stage_emb"].float(),
        view_tokens=group["view_tokens"].float(),
        memory=torch.as_tensor(group["memory"], dtype=torch.float32),
    )


def group_labels(group: dict[str, Any]):
    from .critic import CriticLabels

    y = group["labels"]
    return CriticLabels(*(torch.as_tensor(y[k]) for k in ("rank", "phase", "feasible", "risk")))


def task_disjoint_split(tasks: list[str], val_fraction: float, seed: int = 0) -> tuple[set[str], set[str]]:
    order = sorted(tasks)
    random.Random(seed).shuffle(order)
    n_val = max(1, int(round(len(order) * val_fraction)))
    return set(order[n_val:]), set(order[:n_val])
