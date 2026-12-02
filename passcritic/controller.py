"""Closed-loop test-time controller (App. A).

Per decision: estimate the frontier, form the anchor and K-1 challengers under
the progress-conditioned prompt, score them with Pass-Critic, execute the
accepted challenger or the anchor, or run up to B verdict-routed recovery
rounds. After execution the frontier change is self-assessed and written to
online memory, which is consolidated into the offline store at episode end.

``mode`` selects the controller arm, so that every comparison in the paper
shares candidates, seeds, and checkers:
  greedy            policy default decode only (K = 1)
  constant_anchor   full loop with the selector pinned to the anchor
  random            uniform choice among the K candidates
  scalar_ungated    argmax of the rank score over all K candidates
  scalar_gated      best challenger by rank score, accepted only above the scalar threshold
  fourway_ungated   best Progressing candidate by rank score, no anchor margin
  fourway_gated     semantic admission + calibrated acceptance, no recovery
  passcritic        fourway_gated + bounded recovery (``recovery`` = routed | blind)
Memory is configured separately through ``MemoryConfig``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .calibration import Thresholds
from .critic import CriticOutput, PassCritic
from .dag import TaskDAG
from .decision import Decision, decide
from .envs.base import Benchmark
from .features import ActionNormalizer, DecisionInputs, action_raw_features, graph_state_vector
from .memory import MemoryConfig, MemoryRecord, OfflineStore, OnlineBuffer, action_summary, self_assessed_outcome
from .policy import CandidateSampler, CandidateSet
from .progress import FrontierTracker, ProgressState
from .prompting import progress_prompt
from .semantics import Verdict

MODES = ("greedy", "constant_anchor", "random", "scalar_ungated", "scalar_gated",
         "fourway_ungated", "fourway_gated", "passcritic")


@dataclass
class ControllerConfig:
    mode: str = "passcritic"
    recovery: str = "routed"  # routed | blind
    max_recovery_rounds: int = 2  # B
    max_decisions: int = 64
    use_progress_prompt: bool = True


@dataclass
class EpisodeResult:
    task: str
    seed: int
    success: bool
    decisions: list[dict[str, Any]] = field(default_factory=list)


class Controller:
    def __init__(self, cfg: ControllerConfig, *, critic: PassCritic | None, thresholds: Thresholds | None,
                 sampler: CandidateSampler, tracker_factory, vision, normalizer: ActionNormalizer,
                 memory: OfflineStore | None = None, scalar_tau: float = 0.0):
        if cfg.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.cfg, self.critic, self.th = cfg, critic, thresholds
        self.sampler, self.tracker_factory, self.vision = sampler, tracker_factory, vision
        self.norm, self.scalar_tau = normalizer, scalar_tau
        self.memory = memory or OfflineStore(MemoryConfig(enabled=False))
        self.buffer = OnlineBuffer()

    # ------------------------------------------------------------- episode
    def run_episode(self, env: Benchmark, dag: TaskDAG, task: str, seed: int, episode: int = 0,
                    memory_key: str | None = None) -> EpisodeResult:
        """Run one episode. ``memory_key`` names the per-task store (defaults to ``task``)."""

        obs = env.reset(task, seed)
        key = memory_key or task
        tracker: FrontierTracker = self.tracker_factory(dag)
        pooled, tokens = self.vision.encode_views(obs.views)
        state = tracker.reset(obs.views, current=pooled)
        task_emb = self.vision.encode_text([dag.instruction])[0]
        result = EpisodeResult(task, seed, False)
        rng = np.random.default_rng(seed)

        for t in range(self.cfg.max_decisions):
            if env.done():
                break
            prompt = progress_prompt(dag, state) if self.cfg.use_progress_prompt else dag.instruction
            chosen, log = self._decide(obs, dag, key, state, prompt, tokens, task_emb, seed, t, rng)
            completed_before = state.completed
            obs = env.step_chunk(chosen["actions"])
            pooled, tokens = self.vision.encode_views(obs.views)
            state = tracker.update(obs.views, current=pooled)
            outcome = self_assessed_outcome(completed_before, state.completed, len(dag.stages))
            log.update(outcome=outcome, frontier_after=list(state.frontier))
            result.decisions.append(log)
            if self.memory.cfg.enabled and chosen.get("output") is not None:
                self.buffer.write(self._record(key, episode, t, chosen, log, outcome))

        result.success = bool(env.success())  # harness-side only
        if self.memory.cfg.enabled:
            self.memory.consolidate(self.buffer)
        self.buffer.clear()
        return result

    # ------------------------------------------------------------ decision
    def _decide(self, obs, dag, task, state: ProgressState, prompt, tokens, task_emb, seed, t, rng):
        mode = self.cfg.mode
        log: dict[str, Any] = {"t": t, "stage": state.stage, "frontier": list(state.frontier)}
        if mode == "greedy":
            actions = self.sampler.policy.infer(obs.policy_input, prompt, noise=None)
            return {"actions": actions, "output": None}, {**log, "kind": "anchor", "index": 0}

        weights = self.memory.family_weights(task, state.frontier, self.sampler.num_families)
        cset = self.sampler.sample(obs.policy_input, prompt, episode_seed=seed, decision=t, family_weights=weights)
        if mode == "constant_anchor":
            return self._pick(cset, 0, None), {**log, "kind": "anchor", "index": 0}
        if mode == "random":
            k = int(rng.integers(len(cset.candidates)))
            return self._pick(cset, k, None), {**log, "kind": "random", "index": k}

        b = 0
        early = self.memory.early_recovery(task, state.frontier)
        while True:
            out, summaries = self._score(cset, dag, state, b, t, tokens, task_emb, task)
            d = self._select(out, b, early)
            if d.kind != "recover":
                break
            verdict = d.recovery_verdict if self.cfg.recovery == "routed" else None
            prompt_b = progress_prompt(dag, state, recovery=verdict) if self.cfg.use_progress_prompt else dag.instruction
            fresh = self.sampler.challengers(obs.policy_input, prompt_b, episode_seed=seed, decision=t,
                                             recovery_round=b + 1, family_weights=weights)
            cset = CandidateSet([cset.anchor, *fresh], prompt_b)
            log.setdefault("recovery", []).append(verdict.value if verdict else "blind")
            b += 1
        log.update(kind=d.kind, index=d.index, margin=d.margin, admitted=d.admitted, rounds=b,
                   verdicts=[v.value for v in d.verdicts])
        chosen = self._pick(cset, d.index, out)
        chosen["summary"] = summaries[d.index]
        return chosen, log

    def _select(self, out: CriticOutput, b: int, early: bool) -> Decision:
        mode, th = self.cfg.mode, self.th
        post = out.posterior
        if mode == "scalar_ungated":
            return Decision("accept", int(out.rank.argmax()), verdicts=post.hard)
        if mode == "scalar_gated":
            k = 1 + int(out.rank[1:].argmax())
            margin = float(out.rank[k] - out.rank[0])
            return Decision("accept" if margin > self.scalar_tau else "anchor", k if margin > self.scalar_tau else 0,
                            margin=margin, verdicts=post.hard)
        if mode == "fourway_ungated":
            prog = [k for k, v in enumerate(post.hard) if v is Verdict.PROGRESSING]
            k = max(prog, key=lambda i: float(out.rank[i])) if prog else 0
            return Decision("accept", k, prog, verdicts=post.hard)
        max_rounds = self.cfg.max_recovery_rounds if mode == "passcritic" else 0
        return decide(out, th, recovery_round=b, max_rounds=max_rounds, early_recovery=early)

    def _score(self, cset: CandidateSet, dag, state, b, t, tokens, task_emb, task):
        actions = cset.actions()
        summaries = [action_summary(c.actions, self.norm) for c in cset.candidates]
        retrievals = [self.memory.retrieve(task, state.frontier, s) for s in summaries]
        memory = np.stack([self.memory.alignment_features(r, c.family) for r, c in zip(retrievals, cset.candidates)])
        stage = dag.stages[dag.index(state.stage)].description if state.stage else "task complete"
        inputs = DecisionInputs(
            action_raw=torch.from_numpy(action_raw_features(actions, self.norm)),
            graph=torch.from_numpy(graph_state_vector(dag, state, recovery_round=b,
                                                      max_rounds=self.cfg.max_recovery_rounds,
                                                      decision_fraction=t / self.cfg.max_decisions)),
            task_emb=task_emb,
            stage_emb=self.vision.encode_text([stage])[0],
            view_tokens=tokens,
            memory=torch.from_numpy(memory),
        )
        out = self.critic.score(inputs)
        return CriticOutput(*(x.cpu() for x in (out.phase_logits, out.feasibility_logit, out.rank, out.risk_logit))), summaries

    @staticmethod
    def _pick(cset: CandidateSet, k: int, out: CriticOutput | None) -> dict[str, Any]:
        c = cset.candidates[k]
        return {"actions": c.actions, "candidate": c, "output": out, "index": k}

    def _record(self, task, episode, t, chosen, log, outcome) -> MemoryRecord:
        out: CriticOutput = chosen["output"]
        k = chosen["index"]
        post = out.posterior
        return MemoryRecord(
            task=task, episode=episode, decision=t, stage=log["stage"] or "done",
            family=chosen["candidate"].family, recovery_round=chosen["candidate"].recovery_round,
            action_summary=[float(x) for x in chosen["summary"]], verdict=post.hard[k].value,
            verdict_probs=[float(x) for x in post.verdict[k]], rank=float(out.rank[k]),
            risk=float(out.risk[k]), outcome=outcome)
