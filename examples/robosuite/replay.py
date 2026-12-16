"""Replay recorded OSC commands or their reconstructed absolute targets."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from lerobot.utils.random_utils import set_seed

from .absolute import AbsoluteTargets
from .contract import (
    JOINTS,
    State,
    indices,
    manifest,
    open_source,
    source_state,
    write_json,
)
from .control import Control
from .environment import make_env, render_tick, reset_demo


def joint_metrics(reference: np.ndarray, actual: np.ndarray) -> dict:
    desired = np.diff(reference, axis=0)
    moving = np.abs(desired) > 1e-3
    same = np.sign(desired) == np.sign(np.diff(actual, axis=0))
    return {
        "rmse_rad": np.sqrt(np.mean((reference[1:] - actual[1:]) ** 2, axis=0)).tolist(),
        "direction_match": [
            float(s[m].mean()) if m.any() else None for s, m in zip(same.T, moving.T, strict=True)
        ],
    }


def replay(args: argparse.Namespace) -> dict:
    ds = open_source(args.source_root, [args.episode])
    meta = manifest(ds.root)
    rows = indices(ds, args.episode)
    if args.max_steps:
        rows = rows[: args.max_steps + 1]
    if len(rows) < 2:
        raise ValueError("Need two consecutive frames")
    data = ds.hf_dataset.with_format("numpy")
    first = data[rows.start]
    set_seed(args.seed)
    env = make_env(meta, len(rows) - 1, args.render, vision=False, continuous=True)
    try:
        obs = reset_demo(env, first, meta, args.episode, args.source_hdf5)
        control = Control(env, obs, continuous=True)
        targets = AbsoluteTargets(meta, continuous=True)
        reference_state = State(first["observation.state"][-2:])
        actual = [env.robots[0]._joint_positions.copy()]
        desired = [first[JOINTS]]
        errors = []
        commands = []
        success = False
        previous = first
        for i in rows[1:]:
            start = time.perf_counter()
            row = data[i]
            target = targets(previous, source_state(reference_state, previous, continuous=True))
            command = control.command(target)
            commands.append(int(np.sign(previous["action"][-1])))
            previous = row
            obs, _, done, _ = env.step(command)
            actual.append(env.robots[0]._joint_positions.copy())
            desired.append(row[JOINTS])
            expected = row["observation.state"]
            angle = (
                Rotation.from_quat(obs["robot0_eef_quat"]) * Rotation.from_quat(expected[3:7]).inv()
            ).magnitude()
            fingers = obs["robot0_gripper_qpos"]
            aperture = fingers[0] - fingers[1]
            errors.append(
                [
                    np.linalg.norm(obs["robot0_eef_pos"] - expected[:3]),
                    angle,
                    aperture - (expected[7] - expected[8]),
                    aperture,
                ]
            )
            success |= bool(env._check_success())
            if args.render:
                render_tick(env, start)
            if done:
                break
        xyz, angle, grip, width = np.asarray(errors).T
        return {
            "mode": "cartesian",
            "action_space": "absolute",
            "episode": args.episode,
            "seed": args.seed,
            "reset": "hdf5" if args.source_hdf5 else "approximate",
            "steps": len(commands),
            "success": success,
            **joint_metrics(np.asarray(desired), np.asarray(actual)),
            "xyz_rmse_m": float(np.sqrt(np.mean(xyz**2))),
            "rotation_rmse_rad": float(np.sqrt(np.mean(angle**2))),
            "aperture_rmse_m": float(np.sqrt(np.mean(grip**2))),
            "aperture_range_m": [float(width.min()), float(width.max())],
            "open_steps": commands.count(-1),
            "close_steps": commands.count(1),
            "switches": int(np.count_nonzero(np.diff(commands))),
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--source-hdf5", type=Path)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episode < 0 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Invalid episode or step count")
    result = replay(args)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
