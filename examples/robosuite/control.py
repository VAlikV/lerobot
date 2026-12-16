"""Shared conversion from policy targets to robosuite controller commands."""

from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .contract import State
from .environment import images


class Control:
    def __init__(self, env: Any, obs: dict, *, continuous: bool = False):
        self.continuous = continuous
        self.env = env
        self.state = State(obs["robot0_gripper_qpos"])
        robot = env.robots[0]
        self.previous = self.encode(obs)
        body = Rotation.from_quat(obs["robot0_eef_quat"])
        site = Rotation.from_matrix(env.sim.data.site_xmat[robot.eef_site_id].reshape(3, 3))
        self.body_to_site = body.inv() * site

    def encode(self, obs: dict) -> np.ndarray:
        fingers = obs["robot0_gripper_qpos"] if self.continuous else None
        return self.state.encode(obs["robot0_eef_pos"], obs["robot0_eef_quat"], fingers)

    def frame(self, obs: dict) -> dict[str, torch.Tensor]:
        state = self.encode(obs)
        # Feed the executed command back through the checkpoint's action normalizer.
        return {
            "observation.state": torch.from_numpy(state).unsqueeze(0),
            "action": torch.from_numpy(self.previous).unsqueeze(0),
            **images(self.env),
        }

    def command(self, target: np.ndarray) -> np.ndarray:
        target = np.asarray(target, dtype=np.float32)
        if target.shape != self.previous.shape or not np.isfinite(target).all():
            raise ValueError(f"Expected a finite target of shape {self.previous.shape}")
        # Feedback stays in dataset units. OSC consumes a world position and a site rotvec.
        self.previous = target.copy()
        if self.continuous:
            grip = self.previous[-1] = np.clip(target[-1], 0, 1)
        else:
            if target[-1]:
                self.state.grip = int(np.sign(target[-1]))
            self.previous[-1] = self.state.grip
            grip = -self.state.grip
        site = Rotation.from_euler("xyz", target[3:6]) * self.body_to_site
        return np.r_[target[:3], site.as_rotvec(), grip]
