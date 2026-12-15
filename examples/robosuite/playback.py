"""View a recorded Square episode locally without running policy or physics steps."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="Episode directory created by evaluate --record-dir")
    parser.add_argument("--camera", default="agentview", help="Model camera name or 'free'")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--clock", choices=("sim", "wall"), default="sim")
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")

    import mujoco
    import mujoco.viewer

    meta = json.loads((args.episode / "episode.json").read_text())
    if meta["mujoco_version"] != mujoco.__version__:
        parser.error(f"Install mujoco=={meta['mujoco_version']} to load the recorded binary model")
    model = mujoco.MjModel.from_binary_path(str(args.episode / "model.mjb"))
    data = mujoco.MjData(model)
    with np.load(args.episode / "trace.npz") as trace:
        qpos, timestamps = trace["qpos"], trace[f"{args.clock}_time"]
    if (
        qpos.shape != (meta["steps"] + 1, model.nq)
        or timestamps.shape != (len(qpos),)
        or not np.isfinite(qpos).all()
        or not np.isfinite(timestamps).all()
        or np.any(np.diff(timestamps) < 0)
    ):
        parser.error("Invalid episode trace")
    camera_id = -1
    if args.camera != "free":
        camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
        if camera_id < 0:
            parser.error(f"Unknown camera: {args.camera}")
    data.qpos[:] = qpos[0]
    mujoco.mj_forward(model, data)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        if camera_id >= 0:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = camera_id
        started = time.monotonic()
        for pose, timestamp in zip(qpos, timestamps, strict=True):
            remaining = started + timestamp / args.speed - time.monotonic()
            while remaining > 0 and viewer.is_running():
                time.sleep(min(remaining, 0.05))
                remaining = started + timestamp / args.speed - time.monotonic()
            if not viewer.is_running():
                return
            with viewer.lock():
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
            viewer.sync()
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
