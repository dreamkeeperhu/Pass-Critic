"""Benchmark interface used by the controller and the evaluation harness.

The controller only reads ``Observation`` (RGB views and the policy input).
``success()`` is reserved for the evaluation harness, and ``get_state`` /
``set_state`` / ``stage_labels`` are used only for offline counterfactual data
collection, never at test time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import numpy as np


@dataclass
class Observation:
    views: list[np.ndarray]  # RGB views (HWC uint8) seen by the progress estimator and the critic
    policy_input: Mapping[str, Any]  # benchmark-specific dict consumed by the frozen policy


class Benchmark(Protocol):
    name: str
    action_dim: int
    gripper_channels: tuple[int, ...]
    bimanual: bool

    def tasks(self) -> Sequence[str]: ...

    def instruction(self, task: str) -> str: ...

    def reset(self, task: str, seed: int) -> Observation: ...

    def step_chunk(self, actions: np.ndarray) -> Observation:
        """Execute a chunk open-loop until the next decision point."""

    def done(self) -> bool:
        """Episode over (official success or step budget exhausted)."""

    def success(self) -> bool:
        """Official success checker. Evaluation harness only."""

    # Offline data collection only -------------------------------------------
    def get_state(self) -> Any: ...

    def set_state(self, state: Any) -> Observation: ...

    def stage_labels(self, task: str) -> dict[str, bool]:
        """Privileged per-stage completion from simulator state (training labels only)."""


def make_benchmark(name: str, **kwargs) -> Benchmark:
    if name == "robotwin2":
        from .robotwin2 import RoboTwin2
        return RoboTwin2(**kwargs)
    if name == "libero10":
        from .libero import Libero10
        return Libero10(**kwargs)
    if name == "calvin":
        from .calvin import CalvinABCD
        return CalvinABCD(**kwargs)
    if name == "maniskill3":
        from .maniskill3 import ManiSkill3
        return ManiSkill3(**kwargs)
    if name == "toy":
        from .toy import ToyStages
        return ToyStages(**kwargs)
    raise ValueError(f"unknown benchmark {name}")
