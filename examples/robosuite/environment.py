"""Robosuite 1.4 Square initialization and camera conventions."""

import hashlib
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .contract import CAMERAS, FPS, JOINTS


def make_env(meta: dict, steps: int, render: bool, *, vision: bool, continuous: bool = False) -> Any:
    import robosuite

    if robosuite.__version__ != meta["render_robosuite_version"]:
        raise ValueError(f"Expected robosuite {meta['render_robosuite_version']}")
    kwargs = deepcopy(meta["env_meta"]["env_kwargs"])
    kwargs["controller_configs"]["control_delta"] = False
    if continuous:
        from robosuite.models.grippers import GRIPPER_MAPPING

        from .gripper import FractionPandaGripper

        GRIPPER_MAPPING["FractionPandaGripper"] = FractionPandaGripper
        kwargs["gripper_types"] = "FractionPandaGripper"
    kwargs.update(
        has_renderer=render,
        has_offscreen_renderer=vision or render,
        use_camera_obs=False,
        render_camera="agentview",
        horizon=steps,
        ignore_done=False,
    )
    return robosuite.make(meta["env_meta"]["env_name"], **kwargs)


def restore_frame(env: Any, row: dict) -> None:
    """Place the Panda and active nut at their recorded poses without stepping physics."""
    robot = env.robots[0]
    data = env.sim.data
    data.qpos[robot._ref_joint_pos_indexes] = row[JOINTS]
    data.qvel[robot._ref_joint_vel_indexes] = row["robomimic.robot0_joint_vel"]
    data.qpos[robot._ref_gripper_joint_pos_indexes] = row["observation.state"][-2:]
    data.qvel[robot._ref_gripper_joint_vel_indexes] = row["robomimic.robot0_gripper_qvel"]
    obj = np.asarray(row["robomimic.object"])
    data.set_joint_qpos(env.nuts[env.nut_id].joints[0], obj[[0, 1, 2, 6, 3, 4, 5]])
    env.sim.forward()


def reset_demo(env: Any, first: dict, meta: dict, episode: int, hdf5: Path | None) -> dict:
    env.reset()
    if hdf5:
        import h5py

        with hdf5.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != meta["source_sha256"]:
                raise ValueError("HDF5 checksum differs from Square MH manifest")
        with h5py.File(hdf5) as file:
            demo = file["data"][meta["episode_to_demo"][episode]]
            env.reset_from_xml_string(env.edit_model_xml(demo.attrs["model_file"]))
            env.sim.reset()
            env.sim.set_state_from_flattened(demo["states"][0])
        env.sim.forward()
    else:
        restore_frame(env, first)
    obs = env._get_observations(force_update=True)
    actual = np.r_[obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]]
    expected = np.asarray(first["observation.state"])
    if np.dot(actual[3:7], expected[3:7]) < 0:
        actual[3:7] *= -1
    if (
        not np.allclose(actual, expected, atol=1e-5)
        or not np.allclose(env.robots[0]._joint_positions, first[JOINTS], atol=1e-5)
        or not np.allclose(obs["SquareNut_pos"], first["robomimic.object"][:3], atol=1e-5)
    ):
        raise ValueError("Reset does not match first LeRobot frame")
    return obs


def render_rgb(env: Any) -> dict[str, np.ndarray]:
    """Render the policy cameras as upright CHW RGB uint8."""
    frames = {}
    for key in CAMERAS:
        rgb = env.sim.render(camera_name=key.split(".")[-1], width=84, height=84)
        frames[key] = rgb[::-1].transpose(2, 0, 1).copy()
    return frames


def images(env: Any) -> dict[str, torch.Tensor]:
    return {key: torch.from_numpy(rgb).float().div_(255).unsqueeze(0) for key, rgb in render_rgb(env).items()}


def render_tick(env: Any, start: float) -> None:
    env.render()
    time.sleep(max(0, 1 / FPS - (time.perf_counter() - start)))
