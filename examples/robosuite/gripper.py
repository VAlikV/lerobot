"""Panda actuator control for absolute opening targets at the native finger speed."""

import numpy as np
from robosuite.models.grippers.panda_gripper import PandaGripper


class FractionPandaGripper(PandaGripper):
    def format_action(self, action: np.ndarray) -> np.ndarray:
        goal = 2 * np.clip(action[0], 0, 1) - 1
        current = self.current_action[0]
        opening = current + np.clip(goal - current, -self.speed, self.speed)
        self.current_action = np.array([opening, -opening])
        return self.current_action
