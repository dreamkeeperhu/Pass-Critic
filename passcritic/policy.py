"""Frozen VLA policy wrapper and candidate sampling (Sec. 3.1, App. C.4).

At each decision the sampler forms the anchor (the default decode that the
original policy would execute) and M = K-1 challengers drawn from
independently seeded flow noise. Challenger seeds are grouped into families.
Each family owns a fixed base noise, so a family is a reproducible region of
the noise space whose usefulness at a stage can be remembered. Dual Memory
reweights the family mixture (generation bias); the default is uniform.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

import numpy as np


class Policy(Protocol):
    """Any frozen chunked policy that accepts an explicit initial flow noise."""

    action_horizon: int
    noise_shape: tuple[int, int]

    def infer(self, observation: Mapping[str, Any], prompt: str, noise: np.ndarray | None = None) -> np.ndarray:
        """Return an action chunk [H, d_a]. ``noise=None`` is the policy's default decode."""


class OpenPIPolicy:
    """pi0.5 through the official OpenPI runtime (https://github.com/Physical-Intelligence/openpi)."""

    def __init__(self, config_name: str, checkpoint_dir: str, action_dim: int, model_action_dim: int = 32,
                 action_horizon: int = 50, default_seed: int = 0):
        from openpi.policies import policy_config
        from openpi.training import config as openpi_config

        cfg = openpi_config.get_config(config_name)
        self._policy = policy_config.create_trained_policy(cfg, checkpoint_dir)
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.noise_shape = (action_horizon, model_action_dim)
        # A fixed noise makes the "default decode" reproducible across arms.
        self._default_noise = np.random.default_rng(default_seed).standard_normal(self.noise_shape).astype(np.float32)

    def infer(self, observation: Mapping[str, Any], prompt: str, noise: np.ndarray | None = None) -> np.ndarray:
        obs = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in observation.items()}
        obs["prompt"] = prompt
        noise = self._default_noise if noise is None else noise
        out = self._policy.infer(obs, noise=np.asarray(noise, dtype=np.float32))
        return np.asarray(out["actions"], dtype=np.float32)[: self.action_horizon, : self.action_dim]


@dataclass(frozen=True)
class Candidate:
    index: int  # 0 is the anchor
    actions: np.ndarray  # [H, d_a]
    family: int  # -1 for the anchor
    seed: int
    recovery_round: int = 0


@dataclass
class CandidateSet:
    candidates: list[Candidate]
    prompt: str

    @property
    def anchor(self) -> Candidate:
        return self.candidates[0]

    def actions(self) -> np.ndarray:
        return np.stack([c.actions for c in self.candidates])


@dataclass
class CandidateSampler:
    """One anchor plus M = K-1 challengers from seed families."""

    policy: Policy
    num_candidates: int = 8
    num_families: int = 4
    family_correlation: float = 0.5
    base_seed: int = 0
    _family_noise: dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def num_challengers(self) -> int:
        return self.num_candidates - 1

    def family_noise(self, family: int) -> np.ndarray:
        if family not in self._family_noise:
            rng = np.random.default_rng(_seed("family", self.base_seed, family))
            self._family_noise[family] = rng.standard_normal(self.policy.noise_shape).astype(np.float32)
        return self._family_noise[family]

    def allocate(self, weights: Sequence[float] | None) -> list[int]:
        """Assign each challenger slot to a family (largest-remainder rounding)."""

        m, f = self.num_challengers, self.num_families
        w = np.ones(f) if weights is None else np.clip(np.asarray(weights, dtype=float), 0.0, None)
        w = np.ones(f) if w.sum() <= 0 else w / w.sum()
        counts = np.floor(w * m).astype(int)
        for i in np.argsort(-(w * m - counts), kind="stable")[: m - counts.sum()]:
            counts[i] += 1
        return [fam for fam in range(f) for _ in range(counts[fam])]

    def challengers(self, observation: Mapping[str, Any], prompt: str, *, episode_seed: int, decision: int,
                    recovery_round: int = 0, family_weights: Sequence[float] | None = None,
                    start_index: int = 1) -> list[Candidate]:
        rho = self.family_correlation
        out = []
        for slot, family in enumerate(self.allocate(family_weights)):
            seed = _seed("challenger", self.base_seed, episode_seed, decision, recovery_round, slot)
            fresh = np.random.default_rng(seed).standard_normal(self.policy.noise_shape).astype(np.float32)
            noise = rho * self.family_noise(family) + np.sqrt(1.0 - rho**2) * fresh
            actions = self.policy.infer(observation, prompt, noise=noise)
            out.append(Candidate(start_index + slot, actions, family, seed, recovery_round))
        return out

    def sample(self, observation: Mapping[str, Any], prompt: str, *, episode_seed: int, decision: int,
               family_weights: Sequence[float] | None = None) -> CandidateSet:
        anchor = Candidate(0, self.policy.infer(observation, prompt, noise=None), -1, -1, 0)
        challengers = self.challengers(observation, prompt, episode_seed=episode_seed, decision=decision,
                                       family_weights=family_weights)
        return CandidateSet([anchor, *challengers], prompt)


def _seed(*parts: Any) -> int:
    digest = hashlib.sha256("/".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:4], "little")
