"""ManiSkill3 PutOnPlateInScene25Main adapter (https://github.com/haosulab/ManiSkill).

The SFT and RL-finetuned pi0.5 bases follow the RLinf setup; success is the
environment's official ``info["success"]``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .base import Observation


def _np(x: Any) -> np.ndarray:
    x = x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)
    return x[0] if x.ndim > 0 and x.shape[0] == 1 else x


class ManiSkill3:
    name = "maniskill3"
    action_dim = 7
    gripper_channels = (6,)
    bimanual = False

    def __init__(self, env_id: str = "PutOnPlateInScene25Main-v3", control_mode: str = "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos",
                 camera: str = "3rd_view_camera", execute_steps: int = 5, max_steps: int = 80):
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401  (registers environments)

        self.env = gym.make(env_id, obs_mode="rgb+segmentation", control_mode=control_mode, num_envs=1)
        self.env_id, self.camera, self.execute_steps, self.max_steps = env_id, camera, execute_steps, max_steps
        self.steps, self._success, self._raw = 0, False, None

    def tasks(self) -> Sequence[str]:
        return (self.env_id,)

    def instruction(self, task: str) -> str:
        return self.env.unwrapped.get_language_instruction()[0]

    def reset(self, task: str, seed: int) -> Observation:
        self._raw, _ = self.env.reset(seed=seed)
        self.steps, self._success = 0, False
        return self._obs()

    def step_chunk(self, actions: np.ndarray) -> Observation:
        for row in actions[: self.execute_steps]:
            self._raw, _, terminated, truncated, info = self.env.step(np.asarray(row[:7], np.float32)[None])
            self.steps += 1
            self._success = self._success or bool(_np(info["success"]))
            if self._success or bool(_np(truncated)) or self.steps >= self.max_steps:
                break
        return self._obs()

    def done(self) -> bool:
        return self._success or self.steps >= self.max_steps

    def success(self) -> bool:
        return self._success

    def get_state(self) -> Any:
        return (self.env.unwrapped.get_state_dict(), self.steps, self._success)

    def set_state(self, state: Any) -> Observation:
        sim, self.steps, self._success = state
        self.env.unwrapped.set_state_dict(sim)
        self._raw = self.env.unwrapped.get_obs()
        return self._obs()

    def stage_labels(self, task: str) -> dict[str, bool]:
        info = self.env.unwrapped.evaluate()
        return {k: bool(_np(v)) for k, v in info.items() if k.startswith("is_") or k == "success"}

    def _obs(self) -> Observation:
        rgb = _np(self._raw["sensor_data"][self.camera]["rgb"]).astype(np.uint8)
        state = _np(self._raw["agent"]["qpos"]).astype(np.float32)
        return Observation([rgb], {"observation/image": rgb, "observation/state": state})
