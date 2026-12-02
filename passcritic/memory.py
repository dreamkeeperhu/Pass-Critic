"""Dual Memory: online episodic buffer, offline experiential store, and
phase-aligned retrieval (Sec. 3.3, App. E).

One record is written per decision. At episode end the buffer is consolidated
into a per-task store (deduplicated by stage and family, weighted by outcome,
kept in a bounded active window with an archive). Later episodes of the same
task retrieve the top-4 records at the current frontier stage by cosine
similarity of action summaries (Eq. 5). Retrieved records act through exactly
two pathways: retrieval-alignment features for the critic, and generation bias
over seed families (which can also trigger recovery earlier). Neither pathway
touches the policy prompt or weights. Every task starts with an empty store.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np

from .features import MEMORY_DIM, ActionNormalizer
from .semantics import Verdict

TOP_K = 4


@dataclass
class MemoryConfig:
    enabled: bool = True
    retrieval_pathway: bool = True  # alignment features enter the critic input
    generation_pathway: bool = True  # family reweighting and earlier recovery
    shuffle_judgments: bool = False  # control: break stage-verdict-outcome associations
    top_k: int = TOP_K
    active_window: int = 256  # records per task kept for retrieval
    family_temperature: float = 4.0
    family_floor: float = 0.25  # share of the uniform mixture kept for exploration
    failure_count: int = 2  # recorded failures at a stage before earlier recovery
    seed: int = 0


@dataclass
class MemoryRecord:
    task: str
    episode: int
    decision: int
    stage: str
    family: int  # seed family of the executed candidate (-1 = anchor)
    recovery_round: int
    action_summary: list[float]
    verdict: str
    verdict_probs: list[float]
    rank: float
    risk: float
    outcome: float  # self-assessed frontier delta after execution
    count: int = 1
    weight: float = 1.0

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def action_summary(actions: np.ndarray, norm: ActionNormalizer) -> np.ndarray:
    """Compact pre-action statistics phi(a): per-channel mean and endpoint change."""

    a = (actions - norm.mean) / norm.std
    return np.concatenate([a.mean(0), a[-1] - a[0]]).astype(np.float32)


def self_assessed_outcome(completed_before: Sequence[str], completed_after: Sequence[str], num_stages: int) -> float:
    """Progress-frontier delta judged from the stage predicates, never from env success."""

    return float(np.clip((len(set(completed_after)) - len(set(completed_before))) / max(1, num_stages), -1.0, 1.0))


def outcome_weight(outcome: float, count: int) -> float:
    """Weight of a consolidated record: positive outcomes and repeated evidence count more."""

    return float((1.0 + math.tanh(4.0 * outcome)) * (1.0 + math.log(count)))


class OnlineBuffer:
    """Per-episode record of recent decisions and frontier changes."""

    def __init__(self) -> None:
        self.records: list[MemoryRecord] = []

    def write(self, record: MemoryRecord) -> None:
        self.records.append(record)

    def clear(self) -> None:
        self.records = []


@dataclass
class Retrieval:
    records: list[MemoryRecord]
    similarity: list[float]
    pool_size: int


class OfflineStore:
    """Per-task experiential store that survives episode boundaries."""

    def __init__(self, cfg: MemoryConfig) -> None:
        self.cfg = cfg
        self.active: dict[str, list[MemoryRecord]] = {}
        self.archive: dict[str, list[MemoryRecord]] = {}
        self._rng = np.random.default_rng(cfg.seed)

    # ----------------------------------------------------------- lifecycle
    def reset_task(self, task: str) -> None:
        self.active[task], self.archive[task] = [], []

    def consolidate(self, buffer: OnlineBuffer) -> int:
        """Merge an episode buffer: one entry per (stage, family), outcome-weighted."""

        groups: dict[tuple[str, str, int], list[MemoryRecord]] = {}
        for r in buffer.records:
            groups.setdefault((r.task, r.stage, r.family), []).append(r)
        added = 0
        for (task, _, _), recs in groups.items():
            outcomes = np.array([r.outcome for r in recs])
            w = np.exp(2.0 * outcomes)
            rep = max(recs, key=lambda r: (r.outcome, r.decision))  # best-performing exemplar
            merged = MemoryRecord(**{**asdict(rep),
                                     "action_summary": list(np.average([r.action_summary for r in recs], axis=0, weights=w)),
                                     "outcome": float(outcomes.mean()), "count": len(recs)})
            merged.weight = outcome_weight(merged.outcome, merged.count)
            store = self.active.setdefault(task, [])
            store.append(merged)
            added += 1
            overflow = len(store) - self.cfg.active_window
            if overflow > 0:
                self.archive.setdefault(task, []).extend(store[:overflow])
                del store[:overflow]
        if self.cfg.shuffle_judgments:
            self._shuffle()
        buffer.clear()
        return added

    def _shuffle(self) -> None:
        """Shuffled-judgment control: permute stage, verdict, and outcome across records."""

        for recs in self.active.values():
            if len(recs) < 2:
                continue
            perm = self._rng.permutation(len(recs))
            fields = [(r.stage, r.verdict, r.verdict_probs, r.outcome, r.weight) for r in recs]
            for r, j in zip(recs, perm):
                r.stage, r.verdict, r.verdict_probs, r.outcome, r.weight = fields[j]

    # ----------------------------------------------------------- retrieval
    def stage_pool(self, task: str, frontier: Sequence[str]) -> list[MemoryRecord]:
        return [r for r in self.active.get(task, []) if r.stage in frontier]

    def retrieve(self, task: str, frontier: Sequence[str], summary: np.ndarray) -> Retrieval:
        """R_t = top-4 over M(z_t) of cos(phi(a), phi(a_m)) (Eq. 5)."""

        pool = self.stage_pool(task, frontier)
        if not pool:
            return Retrieval([], [], 0)
        mat = np.asarray([r.action_summary for r in pool], dtype=np.float32)
        sims = mat @ summary / (np.linalg.norm(mat, axis=1) * np.linalg.norm(summary) + 1e-8)
        order = np.argsort(-sims, kind="stable")[: self.cfg.top_k]
        return Retrieval([pool[i] for i in order], [float(sims[i]) for i in order], len(pool))

    # ----------------------------------------------------------- pathway (i)
    def alignment_features(self, retrieval: Retrieval, family: int) -> np.ndarray:
        """24-D retrieval-alignment block for one candidate (zeros without records)."""

        f = np.zeros(MEMORY_DIM, np.float32)
        if not self.cfg.enabled or not self.cfg.retrieval_pathway or not retrieval.records:
            return f
        recs, sims = retrieval.records, np.asarray(retrieval.similarity, np.float32)
        for i, (r, s) in enumerate(zip(recs, sims)):  # 4 slots x 4
            f[4 * i: 4 * i + 4] = (s, r.outcome, float(r.verdict == Verdict.PROGRESSING.value), math.tanh(r.weight / 4))
        outcomes = np.array([r.outcome for r in recs])
        weights = np.clip(sims, 0.0, None) + 1e-6
        f[16:24] = (
            float(np.average(outcomes, weights=weights)),
            float(sims.max()),
            float(sims.mean()),
            float((outcomes > 0).mean()),
            float(np.mean([r.family == family for r in recs])),
            len(recs) / self.cfg.top_k,
            math.log1p(retrieval.pool_size) / 5.0,
            1.0,
        )
        return f

    # ---------------------------------------------------------- pathway (ii)
    def family_weights(self, task: str, frontier: Sequence[str], num_families: int) -> np.ndarray | None:
        """Generation bias: reweight seed families by recorded outcomes at this stage."""

        if not self.cfg.enabled or not self.cfg.generation_pathway:
            return None
        pool = [r for r in self.stage_pool(task, frontier) if r.family >= 0]
        if not pool:
            return None
        score = np.zeros(num_families)
        for fam in range(num_families):
            recs = [r for r in pool if r.family == fam]
            if recs:  # shrink toward 0 with a pseudo-count of 1
                score[fam] = sum(r.outcome * r.count for r in recs) / (1 + sum(r.count for r in recs))
        probs = np.exp(self.cfg.family_temperature * score)
        probs /= probs.sum()
        return self.cfg.family_floor / num_families + (1 - self.cfg.family_floor) * probs

    def early_recovery(self, task: str, frontier: Sequence[str]) -> bool:
        """True at stages where repeated executions did not advance the frontier."""

        if not self.cfg.enabled or not self.cfg.generation_pathway:
            return False
        pool = self.stage_pool(task, frontier)
        failures = sum(r.count for r in pool if r.outcome <= 0)
        return failures >= self.cfg.failure_count and failures > sum(r.count for r in pool) / 2

    # ------------------------------------------------------------------ io
    def dump(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            for task, recs in self.active.items():
                for r in recs:
                    handle.write(r.to_json() + "\n")
