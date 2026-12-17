"""Square MH schema shared by dataset conversion, replay and policy inference."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from lerobot.datasets.lerobot_dataset import LeRobotDataset

SOURCE = "kevin-ys-zhang/robomimic_square_mh"
REVISION = "5f5bc57155bb01d3479aa75a46f6e572afe8f92e"
FPS = 20
JOINTS = "robomimic.robot0_joint_pos"
CAMERAS = ("observation.images.agentview", "observation.images.robot0_eye_in_hand")
LEGACY_NAMES = [f"{name}.pos" for name in ("x", "y", "z", "roll", "pitch", "yaw", "gripper")]
NAMES = [*LEGACY_NAMES[:-1], "gripper.open_fraction"]
REPO_ID = "local/square_mh_open_fraction"


def manifest(root: Path) -> dict:
    data = json.loads((root / "meta/robomimic.json").read_text())
    meta = data["env_meta"]
    kwargs = meta["env_kwargs"]
    if (
        meta["env_name"] != "NutAssemblySquare"
        or kwargs["robots"] != ["Panda"]
        or kwargs["control_freq"] != FPS
        or data["image_size"] != 84
        or tuple("observation.images." + name for name in data["cameras"]) != CAMERAS
        or kwargs["controller_configs"]["type"] != "OSC_POSE"
        or not kwargs["controller_configs"]["control_delta"]
    ):
        raise ValueError("Expected Square MH with Panda, delta OSC_POSE and two 84px cameras at 20 Hz")
    return data


def open_source(
    root: Path | None, episodes: list[int] | None, *, download_videos: bool = True
) -> LeRobotDataset:
    ds = LeRobotDataset(
        SOURCE,
        root=root,
        episodes=episodes,
        revision=REVISION,
        download_videos=download_videos,
        video_backend="pyav",
        return_uint8=True,
    )
    expected = [
        f"robot0_{name}_{i}"
        for name, n in (("eef_pos", 3), ("eef_quat", 4), ("gripper_qpos", 2))
        for i in range(n)
    ]
    if (
        ds.fps != FPS
        or ds.features["observation.state"]["names"] != expected
        or tuple(ds.meta.camera_keys) != CAMERAS
        or ds.features[JOINTS]["shape"] != (7,)
        or ds.features["action"]["shape"] != (7,)
    ):
        raise ValueError("Unexpected source schema")
    return ds


def indices(ds: LeRobotDataset, episode: int) -> range:
    entry = ds.meta.episodes[episode]
    start = entry["dataset_from_index"]
    if ds.absolute_to_relative_idx is not None:
        start = ds.absolute_to_relative_idx[start]
    return range(start, start + entry["length"])


class State:
    """One per episode. Store the command in effect before the current frame."""

    def __init__(self, fingers: np.ndarray):
        self.grip = 1 if fingers[0] - fingers[1] > 0.055 else -1
        self.rpy = np.array([np.pi, 0.0, 0.0])

    def observe_command(self, action: np.ndarray) -> None:
        # Panda uses positive for close. KUKA observation uses positive for open.
        if action[-1]:
            self.grip = -int(np.sign(float(action[-1])))

    def encode(self, xyz: np.ndarray, quat: np.ndarray, fingers: np.ndarray | None = None) -> np.ndarray:
        angles = Rotation.from_quat(quat).as_euler("xyz")
        self.rpy = angles + 2 * np.pi * np.round((self.rpy - angles) / (2 * np.pi))
        grip = self.grip if fingers is None else np.clip((fingers[0] - fingers[1]) / 0.08, 0, 1)
        result = np.r_[xyz, self.rpy, grip].astype(np.float32)
        if result.shape != (len(NAMES),) or not np.isfinite(result).all():
            raise ValueError("Invalid measured state")
        return result


def source_state(state: State, row: dict, *, continuous: bool = False) -> np.ndarray:
    obs = np.asarray(row["observation.state"])
    result = state.encode(obs[:3], obs[3:7], obs[-2:] if continuous else None)
    state.observe_command(np.asarray(row["action"]))
    return result


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
