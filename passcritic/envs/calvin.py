"""CALVIN ABC->D adapter (https://github.com/mees/calvin), official chain protocol.

A chain is five language-conditioned subtasks on scene D. Each subtask is run
as its own controller episode with task key ``"<chain>:<j>"``; the simulator is
reset only at the first subtask of a chain, and success is checked with the
official task oracle (``get_task_info_for_set``) within 360 steps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .base import Observation

EP_LEN = 360


class CalvinABCD:
    name = "calvin"
    action_dim = 7
    gripper_channels = (6,)
    bimanual = False
    chain_length = 5

    def __init__(self, dataset_path: str, num_chains: int = 1000, execute_steps: int = 5):
        import hydra
        from omegaconf import OmegaConf
        import calvin_agent
        from calvin_agent.evaluation.multistep_sequences import get_sequences
        from calvin_env.envs.play_table_env import get_env

        conf = Path(calvin_agent.__file__).absolute().parents[2] / "conf"
        self.oracle = hydra.utils.instantiate(OmegaConf.load(conf / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
        self.annotations = OmegaConf.load(conf / "annotations/new_playtable_validation.yaml")
        self.sequences = get_sequences(num_chains)
        self.env = get_env(Path(dataset_path) / "validation", show_gui=False)
        self.execute_steps = execute_steps
        self.steps, self._success, self._raw, self._start_info, self._subtask = 0, False, None, None, None

    def tasks(self) -> Sequence[str]:
        return tuple(f"{c}:{j}" for c in range(len(self.sequences)) for j in range(self.chain_length))

    def subtask(self, task: str) -> str:
        chain, j = map(int, task.split(":"))
        return self.sequences[chain][1][j]

    def dag_key(self, task: str) -> str:
        return self.subtask(task)

    def instruction(self, task: str) -> str:
        return str(self.annotations[self.subtask(task)][0])

    def reset(self, task: str, seed: int) -> Observation:
        from calvin_agent.evaluation.utils import get_env_state_for_initial_condition

        chain, j = map(int, task.split(":"))
        if j == 0:
            robot_obs, scene_obs = get_env_state_for_initial_condition(self.sequences[chain][0])
            self.env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
        self._raw = self.env.get_obs()
        self._start_info = self.env.get_info()
        self._subtask, self.steps, self._success = self.subtask(task), 0, False
        return self._obs()

    def step_chunk(self, actions: np.ndarray) -> Observation:
        for row in actions[: self.execute_steps]:
            act = np.asarray(row[:7], dtype=np.float64).copy()
            act[-1] = 1.0 if act[-1] > 0 else -1.0
            self._raw, _, _, info = self.env.step(act)
            self.steps += 1
            if self.oracle.get_task_info_for_set(self._start_info, info, {self._subtask}):
                self._success = True
            if self._success or self.steps >= EP_LEN:
                break
        return self._obs()

    def done(self) -> bool:
        return self._success or self.steps >= EP_LEN

    def success(self) -> bool:
        return self._success

    def get_state(self) -> Any:
        return (self.env.get_state_obs(), self.steps, self._success)

    def set_state(self, state: Any) -> Observation:
        sim, self.steps, self._success = state
        self.env.reset(robot_obs=sim["robot_obs"], scene_obs=sim["scene_obs"])
        self._raw = self.env.get_obs()
        return self._obs()

    def stage_labels(self, task: str) -> dict[str, bool]:
        return {self._subtask: self._success}

    def _obs(self) -> Observation:
        static = np.asarray(self._raw["rgb_obs"]["rgb_static"])
        gripper = np.asarray(self._raw["rgb_obs"]["rgb_gripper"])
        return Observation([static, gripper], {"observation/image": static, "observation/wrist_image": gripper,
                                               "observation/state": np.asarray(self._raw["robot_obs"], np.float32)})
