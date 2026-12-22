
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
    if len(reference) < 2:
        return {
            "rmse_rad": [float("nan")] * reference.shape[1],
            "direction_match": [None] * reference.shape[1],
        }

    desired = np.diff(reference, axis=0)
    moving = np.abs(desired) > 1e-3
    same = np.sign(desired) == np.sign(np.diff(actual, axis=0))

    return {
        "rmse_rad": np.sqrt(
            np.mean((reference[1:] - actual[1:]) ** 2, axis=0)
        ).tolist(),
        "direction_match": [
            float(s[m].mean()) if m.any() else None
            for s, m in zip(same.T, moving.T, strict=True)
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

    horizon = len(rows) + args.hold
    env = make_env(
        meta,
        horizon,
        args.render,
        vision=False,
        continuous=True,
    )

    try:
        obs = reset_demo(
            env, first, meta, args.episode, args.source_hdf5
        )

        # Fix the OSC nullspace reference to the demonstration's
        # initial joint configuration instead of the randomized reset.
        env.robots[0].controller.update_initial_joints(first[JOINTS])

        control = Control(env, obs, continuous=True)
        targets = AbsoluteTargets(meta, continuous=True)

        reference_state = State(first["observation.state"][-2:])

        actual = [env.robots[0]._joint_positions.copy()]
        desired = [first[JOINTS]]

        errors = []
        commands = []

        success = False
        previous = first
        target = None

        # Execute every recorded action, then hold the final target.
        for t in range(horizon):
            start = time.perf_counter()

            if t < len(rows):
                previous = data[rows[t]]
                target = targets(
                    previous,
                    source_state(
                        reference_state,
                        previous,
                        continuous=True,
                    ),
                )
                commands.append(
                    int(np.sign(previous["action"][-1]))
                )

            obs, _, done, _ = env.step(control.command(target))
            success |= bool(env._check_success())

            # Compare the resulting state with the next demo frame.
            if t + 1 < len(rows):
                row = data[rows[t + 1]]

                actual.append(
                    env.robots[0]._joint_positions.copy()
                )
                desired.append(row[JOINTS])

                expected = row["observation.state"]

                angle = (
                    Rotation.from_quat(obs["robot0_eef_quat"])
                    * Rotation.from_quat(expected[3:7]).inv()
                ).magnitude()

                fingers = obs["robot0_gripper_qpos"]
                aperture = fingers[0] - fingers[1]

                errors.append([
                    np.linalg.norm(
                        obs["robot0_eef_pos"] - expected[:3]
                    ),
                    angle,
                    aperture - (expected[7] - expected[8]),
                    aperture,
                ])

            if args.render:
                render_tick(env, start)

            if done or (success and t + 1 >= len(rows)):
                break

        joint_result = joint_metrics(
            np.asarray(desired),
            np.asarray(actual),
        )

        if errors:
            xyz, angle, grip, width = np.asarray(errors).T

            xyz_rmse = float(np.sqrt(np.mean(xyz ** 2)))
            rotation_rmse = float(np.sqrt(np.mean(angle ** 2)))
            aperture_rmse = float(np.sqrt(np.mean(grip ** 2)))
            aperture_range = [
                float(width.min()),
                float(width.max()),
            ]
        else:
            xyz_rmse = float("nan")
            rotation_rmse = float("nan")
            aperture_rmse = float("nan")
            aperture_range = [float("nan"), float("nan")]

        return {
            "mode": "cartesian",
            "action_space": "absolute",
            "episode": args.episode,
            "seed": args.seed,
            "reset": "hdf5" if args.source_hdf5 else "approximate",
            "steps": len(commands),
            "success": success,
            **joint_result,
            "xyz_rmse_m": xyz_rmse,
            "rotation_rmse_rad": rotation_rmse,
            "aperture_rmse_m": aperture_rmse,
            "aperture_range_m": aperture_range,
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
    parser.add_argument("--hold", type=int, default=20)

    args = parser.parse_args()

    if (
        args.episode < 0
        or (args.max_steps is not None and args.max_steps < 1)
        or args.hold < 0
    ):
        parser.error("Invalid episode, step count or hold duration")

    result = replay(args)

    if args.output:
        write_json(args.output, result)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
