"""LIBERO-10 adapter (https://github.com/Lifelong-Robot-Learning/LIBERO).

Mirrors the OpenPI LIBERO example: official init states, 10 settle steps,
image flips, and the 8-D state (eef position, axis-angle, gripper qpos).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .base import Observation

DUMMY_ACTION = [0.0] * 6 + [-1.0]


def _quat2axisangle(q: np.ndarray) -> np.ndarray:
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(1.0 - w * w, 0.0))
    return np.zeros(3) if math.isclose(den, 0.0) else q[:3] * 2.0 * math.acos(w) / den


class Libero10:
    name = "libero10"
    action_dim = 7
    gripper_channels = (6,)
    bimanual = False

    def __init__(self, suite: str = "libero_10", resolution: int = 256, execute_steps: int = 5,
                 max_steps: int = 520, settle_steps: int = 10):
        from libero.libero import benchmark

        self.suite = benchmark.get_benchmark_dict()[suite]()
        self.resolution, self.execute_steps, self.max_steps, self.settle_steps = resolution, execute_steps, max_steps, settle_steps
        self.env, self.steps, self._done, self._success = None, 0, False, False

    def tasks(self) -> Sequence[str]:
        return tuple(self.suite.get_task(i).name for i in range(self.suite.n_tasks))

    def _task_id(self, task: str) -> int:
        return self.tasks().index(task)

    def instruction(self, task: str) -> str:
        return self.suite.get_task(self._task_id(task)).language

    def reset(self, task: str, seed: int) -> Observation:
        """``seed`` indexes the official initial states of the task (20 episodes per task)."""

        import os
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        tid = self._task_id(task)
        info = self.suite.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), info.problem_folder, info.bddl_file)
        if self.env is not None:
            self.env.close()
        self.env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=self.resolution, camera_widths=self.resolution)
        self.env.seed(seed)
        self.env.reset()
        init_states = self.suite.get_task_init_states(tid)
        obs = self.env.set_init_state(init_states[seed % len(init_states)])
        for _ in range(self.settle_steps):
            obs, _, _, _ = self.env.step(DUMMY_ACTION)
        self.steps, self._done, self._success = 0, False, False
        self._raw = obs
        return self._obs()

    def step_chunk(self, actions: np.ndarray) -> Observation:
        for row in actions[: self.execute_steps]:
            self._raw, _, done, _ = self.env.step(np.asarray(row[:7], dtype=np.float64).tolist())
            self.steps += 1
            if done:
                self._success = True
            if done or self.steps >= self.max_steps:
                self._done = True
                break
        return self._obs()

    def done(self) -> bool:
        return self._done

    def success(self) -> bool:
        return self._success

    def get_state(self) -> Any:
        return (self.env.get_sim_state(), self.steps, self._done, self._success)

    def set_state(self, state: Any) -> Observation:
        sim, self.steps, self._done, self._success = state
        self._raw = self.env.regenerate_obs_from_state(sim)
        return self._obs()

    def stage_labels(self, task: str) -> dict[str, bool]:
        # Goal predicates of the BDDL problem, evaluated on the simulator (training only).
        env = self.env.env
        return {"_".join(map(str, s)): bool(env._eval_predicate(s)) for s in env.parsed_problem["goal_state"]}

    def _obs(self) -> Observation:
        agent = np.ascontiguousarray(self._raw["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(self._raw["robot0_eye_in_hand_image"][::-1, ::-1])
        state = np.concatenate([self._raw["robot0_eef_pos"], _quat2axisangle(self._raw["robot0_eef_quat"]),
                                self._raw["robot0_gripper_qpos"]]).astype(np.float32)
        return Observation([agent, wrist], {"observation/image": agent, "observation/wrist_image": wrist,
                                            "observation/state": state})
