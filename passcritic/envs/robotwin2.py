"""RoboTwin 2.0 adapter (https://github.com/RoboTwin-Platform/RoboTwin).

Follows the official ``script/eval_policy.py`` loop: ``setup_demo`` with the
evaluation seed, ``get_obs`` for observations, ``take_action`` per step, and
``eval_success`` / ``check_success`` for the official checker. Run from the
RoboTwin repository root (or pass ``root``) so that ``envs.<task>`` imports.
"""

from __future__ import annotations

import importlib
import os
import sys
from typing import Any, Sequence

import numpy as np
import yaml

from .base import Observation

# The ten representative bimanual tasks (Rep10) used in the paper.
REP10 = (
    "place_object_basket", "stack_blocks_two", "open_laptop", "turn_switch", "handover_block",
    "place_can_basket", "put_object_cabinet", "lift_pot", "press_stapler", "dump_bin_bigbin",
)
CAMERAS = ("head_camera", "left_camera", "right_camera")


class RoboTwin2:
    name = "robotwin2"
    action_dim = 14
    gripper_channels = (6, 13)
    bimanual = True

    def __init__(self, root: str = ".", task_config: str = "demo_clean", tasks: Sequence[str] = REP10,
                 chunk_steps: int = 50, instruction_type: str = "unseen"):
        self.root = os.path.abspath(root)
        if self.root not in sys.path:
            sys.path.insert(0, self.root)
        with open(os.path.join(self.root, "task_config", f"{task_config}.yml"), "r", encoding="utf-8") as f:
            self.args = yaml.safe_load(f)
        self._tasks, self.chunk_steps, self.instruction_type = tuple(tasks), chunk_steps, instruction_type
        self.env, self.task, self._instruction = None, None, {}

    def tasks(self) -> Sequence[str]:
        return self._tasks

    def instruction(self, task: str) -> str:
        if task not in self._instruction:
            from description.utils.generate_episode_instructions import generate_episode_descriptions

            desc = generate_episode_descriptions(task, [{}], 1)
            self._instruction[task] = desc[0][self.instruction_type][0]
        return self._instruction[task]

    def reset(self, task: str, seed: int) -> Observation:
        if self.env is not None:
            self.env.close_env()
        module = importlib.import_module(f"envs.{task}")
        self.env, self.task = getattr(module, task)(), task
        args = dict(self.args, task_name=task, eval_mode=True)
        self.env.setup_demo(now_ep_num=seed, seed=seed, is_test=True, **args)
        self.env.set_instruction(instruction=self.instruction(task))
        return self._obs()

    def step_chunk(self, actions: np.ndarray) -> Observation:
        for row in actions[: self.chunk_steps]:
            self.env.take_action(np.asarray(row, dtype=np.float64))
            if self.env.eval_success or self.env.take_action_cnt >= self.env.step_lim:
                break
        return self._obs()

    def done(self) -> bool:
        return bool(self.env.eval_success or self.env.take_action_cnt >= self.env.step_lim)

    def success(self) -> bool:
        return bool(self.env.eval_success or self.env.check_success())

    def get_state(self) -> Any:
        return self.env.get_state() if hasattr(self.env, "get_state") else None

    def set_state(self, state: Any) -> Observation:
        self.env.set_state(state)
        return self._obs()

    def stage_labels(self, task: str) -> dict[str, bool]:
        # Training-only labels; each task module may expose stage predicates.
        return dict(getattr(self.env, "stage_predicates", lambda: {})())

    def _obs(self) -> Observation:
        raw = self.env.get_obs()
        views = [np.asarray(raw["observation"][cam]["rgb"]) for cam in CAMERAS]
        policy_input = {
            "state": np.asarray(raw["joint_action"]["vector"], dtype=np.float32),
            "images": {
                "cam_high": views[0].transpose(2, 0, 1),
                "cam_left_wrist": views[1].transpose(2, 0, 1),
                "cam_right_wrist": views[2].transpose(2, 0, 1),
            },
        }
        return Observation(views, policy_input)
