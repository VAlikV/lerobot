"""Recover commanded world poses from recorded delta OSC actions."""

import numpy as np
from scipy.spatial.transform import Rotation

# Square MH uses 20 Hz control and 2 ms Panda physics steps. Each step
# changes the normalized actuator setpoint by 0.01 across a span of 2.
FRACTION_STEP = 25 * 0.01 / 2


class AbsoluteTargets:
    """One instance per demonstration. OSC holds the last goal for zero rotation delta."""

    def __init__(self, meta: dict, *, continuous: bool = False):
        self.continuous = continuous
        self.open_fraction = 0.5  # Panda initializes normalized actuator commands at zero.
        cfg = meta["env_meta"]["env_kwargs"]["controller_configs"]
        self.lower = np.asarray(cfg["input_min"])
        self.upper = np.asarray(cfg["input_max"])
        self.offset = np.asarray(cfg["output_min"])
        self.scale = (np.asarray(cfg["output_max"]) - self.offset) / (self.upper - self.lower)
        self.orientation: Rotation | None = None
        self.rpy: np.ndarray | None = None

    def __call__(self, row: dict, observation: np.ndarray) -> np.ndarray:
        action = np.asarray(row["action"], dtype=np.float64)
        obs = np.asarray(row["observation.state"], dtype=np.float64)
        delta = self.offset + (np.clip(action[:6], self.lower, self.upper) - self.lower) * self.scale
        xyz = obs[:3] + delta[:3]
        # World-frame left multiplication also holds for the EEF body, since the
        # rotation from the body to the OSC grip site is constant.
        if self.orientation is None or np.any(delta[3:]):
            self.orientation = Rotation.from_rotvec(delta[3:]) * Rotation.from_quat(obs[3:7])
        reference = observation[3:6] if self.rpy is None else self.rpy
        angles = self.orientation.as_euler("xyz")
        self.rpy = angles + 2 * np.pi * np.round((reference - angles) / (2 * np.pi))
        arm = np.r_[xyz, self.rpy]
        if self.continuous:
            self.open_fraction = np.clip(self.open_fraction - FRACTION_STEP * np.sign(action[-1]), 0, 1)
            grip = self.open_fraction
        else:
            grip = -np.sign(action[-1]) if action[-1] else observation[-1]
        target = np.append(arm, grip).astype(np.float32)
        if not np.isfinite(target).all():
            raise ValueError("Non-finite absolute target")
        return target
