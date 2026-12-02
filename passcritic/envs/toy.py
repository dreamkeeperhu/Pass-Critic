"""A dependency-free multi-stage task for tests and for checking the full pipeline.

The task has a chain of stages. An action chunk targets the stage whose
channel has the largest mean. Executing a frontier-targeting chunk advances
the task unless the stage is temporarily blocked (an Infeasible transition).
Targeting a completed stage does nothing (Redundant); targeting a later stage
can undo progress (Premature). ``ToyPolicy`` and ``ToyVision`` replace
pi0.5 and CLIP so that the controller, memory, and training code can run on CPU.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ..dag import Stage, TaskDAG
from ..features import NUM_PATCHES
from ..progress import CLIP_DIM, CLIP_TOKEN_DIM
from .base import Observation


class ToyStages:
    name = "toy"
    bimanual = False

    def __init__(self, num_stages: int = 4, horizon: int = 8, max_decisions: int = 12, block_prob: float = 0.3):
        self.n, self.horizon, self.max_decisions, self.block_prob = num_stages, horizon, max_decisions, block_prob
        self.action_dim = num_stages + 1
        self.gripper_channels = (num_stages,)
        self._rng = np.random.default_rng(0)
        self.progress, self.steps, self.blocked = 0, 0, False

    def tasks(self) -> Sequence[str]:
        return ("toy_chain",)

    def instruction(self, task: str) -> str:
        return "complete the toy chain"

    def dag(self, task: str = "toy_chain") -> TaskDAG:
        stages = tuple(Stage(f"stage_{i}", f"do step {i}") for i in range(self.n))
        edges = tuple((f"stage_{i}", f"stage_{i + 1}") for i in range(self.n - 1))
        return TaskDAG(stages, edges, task, self.instruction(task))

    def reset(self, task: str, seed: int) -> Observation:
        self._rng = np.random.default_rng(seed)
        self.progress, self.steps = 0, 0
        self.blocked = bool(self._rng.random() < self.block_prob)
        return self._obs()

    def step_chunk(self, actions: np.ndarray) -> Observation:
        target = int(np.argmax(actions[:, : self.n].mean(0)))
        if target == self.progress and not self.blocked:
            self.progress += 1
        elif target > self.progress and self.progress > 0 and self._rng.random() < 0.5:
            self.progress -= 1  # premature action disturbs the scene
        self.blocked = bool(self._rng.random() < self.block_prob) if self.progress < self.n else False
        self.steps += 1
        return self._obs()

    def done(self) -> bool:
        return self.progress >= self.n or self.steps >= self.max_decisions

    def success(self) -> bool:
        return self.progress >= self.n

    def get_state(self) -> Any:
        return (self.progress, self.steps, self.blocked, self._rng.bit_generator.state)

    def set_state(self, state: Any) -> Observation:
        self.progress, self.steps, self.blocked, rng_state = state
        self._rng.bit_generator.state = rng_state
        return self._obs()

    def stage_labels(self, task: str) -> dict[str, bool]:
        return {f"stage_{i}": i < self.progress for i in range(self.n)}

    def _obs(self) -> Observation:
        img = np.zeros((32, 32, 3), np.uint8)
        img[:, : 8 * self.progress] = 255
        img[0, 0, 1] = 255 if self.blocked else 0
        return Observation([img], {"progress": self.progress, "blocked": self.blocked})


class ToyPolicy:
    """Noisy chunks that usually target the current stage; noise sets the target."""

    def __init__(self, num_stages: int = 4, horizon: int = 8):
        self.n, self.action_horizon = num_stages, horizon
        self.noise_shape = (horizon, num_stages + 1)

    def infer(self, observation: Mapping[str, Any], prompt: str, noise: np.ndarray | None = None) -> np.ndarray:
        p = min(int(observation["progress"]), self.n - 1)
        base = np.zeros(self.noise_shape, np.float32)
        base[:, p] = 1.0
        if noise is None:
            noise = np.random.default_rng(p).standard_normal(self.noise_shape).astype(np.float32)
        return base + 0.9 * noise


class ToyVision:
    """Deterministic random-projection encoder with the CLIP interface (pooled, tokens, text)."""

    def __init__(self, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.proj = torch.randn(32 * 32 * 3, CLIP_DIM, generator=g) / 50
        self.tok = torch.randn(3, CLIP_TOKEN_DIM, generator=g)

    def encode_views(self, views: Sequence[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.stack([torch.from_numpy(v.astype(np.float32).reshape(-1) / 255.0) for v in views])
        pooled = torch.nn.functional.normalize(x @ self.proj + 1e-3, dim=-1)
        patches = torch.from_numpy(np.stack([v.reshape(4, 8, 4, 8, 3).mean((1, 3)).reshape(-1, 3)[:NUM_PATCHES]
                                             for v in views]).astype(np.float32) / 255.0)
        tokens = torch.zeros(len(views), NUM_PATCHES, CLIP_TOKEN_DIM)
        tokens[:, : patches.shape[1]] = patches @ self.tok
        return pooled, tokens

    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        out = []
        for t in texts:
            seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:4], "little")
            v = torch.randn(CLIP_DIM, generator=torch.Generator().manual_seed(seed))
            out.append(v / v.norm())
        return torch.stack(out)
