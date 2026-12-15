"""Save the scene and observed poses from one Square evaluation episode."""

import time
from pathlib import Path
from typing import Any

import numpy as np


class EpisodeRecording:
    def __init__(self, path: Path, sim: Any):
        self.path = path
        self.sim = sim
        self.qpos = []
        self.sim_time = []
        self.wall_time = []
        self.capture()

    def capture(self) -> None:
        self.qpos.append(self.sim.data.qpos.copy())
        self.sim_time.append(self.sim.data.time)
        self.wall_time.append(time.perf_counter())

    def save(self, metadata: dict) -> None:
        import mujoco

        from .contract import write_json

        self.path.mkdir()
        # The compiled model includes meshes and textures, so playback needs no asset paths.
        mujoco.mj_saveModel(self.sim.model._model, str(self.path / "model.mjb"), None)
        (self.path / "model.xml").write_text(self.sim.model.get_xml(), encoding="utf-8")
        np.savez(
            self.path / "trace.npz",
            qpos=np.stack(self.qpos),
            sim_time=np.asarray(self.sim_time) - self.sim_time[0],
            wall_time=np.asarray(self.wall_time) - self.wall_time[0],
        )
        write_json(self.path / "episode.json", {**metadata, "mujoco_version": mujoco.__version__})
