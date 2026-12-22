"""Evaluate a saved SFP and its processors on Square MH."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.streaming_flow_matching.modeling_streaming_flow_matching import (
    StreamingFlowMatchingPolicy,
)
from lerobot.utils.random_utils import set_seed

from .contract import CAMERAS, FPS, LEGACY_NAMES, NAMES, REPO_ID, manifest, write_json
from .control import Control
from .environment import make_env, render_tick
from .recording import EpisodeRecording


def validate(cfg: Any, ds: LeRobotDatasetMetadata) -> None:
    names = ds.features["action"]["names"]
    if (
        names not in (NAMES, LEGACY_NAMES)
        or ds.fps != FPS
        or cfg.state_feature_names != names
        or cfg.imitation != "action"
        or cfg.action_feature_names != names
        or not getattr(cfg, "action_reset_from_state", False)
        or any(
            ds.features[k]["names"] != fields or tuple(ds.features[k]["shape"]) != (len(fields),)
            for k, fields in (("observation.state", names), ("action", names))
        )
        or tuple(cfg.image_features) != CAMERAS
        or tuple(ds.camera_keys) != CAMERAS
        or any(
            tuple(cfg.image_features[k].shape) != (3, 84, 84) or tuple(ds.features[k]["shape"]) != (3, 84, 84)
            for k in CAMERAS
        )
    ):
        raise ValueError(
            "Checkpoint and dataset must match the mode, feature order, camera shapes and 20 Hz contract"
        )


# Height of the nut center above the tabletop, in meters.
LIFT_HEIGHT_M = 0.05


def measure_stages(env: Any) -> tuple[float, bool]:
    nut = env.nuts[env.nut_id]
    gripper = env.robots[0].gripper
    distance = env._gripper_to_target(gripper, nut.important_sites["handle"], "site", return_distance=True)
    height = env.sim.data.body_xpos[env.obj_body_id[nut.name], 2] - env.table_offset[2]
    lifted = height >= LIFT_HEIGHT_M and env._check_grasp(gripper, nut.contact_geoms)
    return float(distance), bool(lifted)


@torch.inference_mode()
def run_episode(
    env: Any,
    control: Control,
    policy: StreamingFlowMatchingPolicy,
    pre: Any,
    post: Any,
    steps: int,
    render: bool,
    obs: dict,
    recording: EpisodeRecording | None = None,
) -> dict:
    policy.reset()
    pre.reset()
    post.reset()
    min_distance, lifted = measure_stages(env)
    for step in range(1, steps + 1):
        start = time.perf_counter()
        action = post(policy.select_action(pre(control.frame(obs))))
        command = control.command(action.squeeze(0).cpu().numpy())
        obs, _, done, _ = env.step(command)
        if recording is not None:
            recording.capture()
        distance, currently_lifted = measure_stages(env)
        min_distance = min(min_distance, distance)
        lifted = lifted or currently_lifted
        success = bool(env._check_success())
        if render:
            render_tick(env, start)
        if success or done or step == steps:
            return {
                "steps": step,
                "min_gripper_handle_distance_m": min_distance,
                "lifted": lifted,
                "success": success,
            }
    raise ValueError("Expected a positive step count")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-action-steps", type=int)
    parser.add_argument("--integration-steps-per-action", type=int)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--record-dir", type=Path, help="New directory for episode scene and pose traces")
    args = parser.parse_args()
    if min(args.episodes, args.max_steps) < 1:
        parser.error("Expected positive episode and step counts")
    meta = manifest(args.dataset_root)
    if (meta.get("mode"), meta.get("action_space"), meta.get("imitation")) != (
        "cartesian",
        "absolute",
        "action",
    ):
        parser.error("Expected the Square absolute Cartesian dataset")
    ds = LeRobotDatasetMetadata(REPO_ID, root=args.dataset_root)
    policy = StreamingFlowMatchingPolicy.from_pretrained(
        args.model, cli_overrides=[f"--device={args.device}"]
    )
    if args.n_action_steps is not None:
        policy.config.n_action_steps = args.n_action_steps
    if args.integration_steps_per_action is not None:
        policy.config.integration_steps_per_action = args.integration_steps_per_action
    if args.n_action_steps is not None or args.integration_steps_per_action is not None:
        policy.config.__post_init__()
    validate(policy.config, ds)
    policy.to(args.device).eval()
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=args.model,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    if args.record_dir is not None:
        try:
            args.record_dir.mkdir(parents=True)
        except FileExistsError:
            parser.error("--record-dir must be a new directory")
    set_seed(args.seed)
    continuous = ds.features["action"]["names"] == NAMES
    env = make_env(meta, args.max_steps, args.render, vision=True, continuous=continuous)
    results = []
    try:
        for i in range(args.episodes):
            seed = args.seed + i
            set_seed(seed)
            obs = env.reset()
            control = Control(env, obs, continuous=continuous)
            recording = None
            if args.record_dir is not None:
                recording = EpisodeRecording(args.record_dir / f"episode_{i:04d}", env.sim)
            result = run_episode(env, control, policy, pre, post, args.max_steps, args.render, obs, recording)
            episode = {"seed": seed, **result}
            if recording is not None:
                recording.save({**episode, "fps": FPS, "model": args.model})
                episode["recording"] = str(recording.path)
            results.append(episode)
            print(json.dumps(results[-1]), flush=True)
    finally:
        env.close()
    report = {
        "mode": "cartesian",
        "action_space": "absolute",
        "model": args.model,
        "n_action_steps": policy.config.n_action_steps,
        "integration_steps_per_action": policy.config.integration_steps_per_action,
        "mean_min_gripper_handle_distance_m": sum(r["min_gripper_handle_distance_m"] for r in results)
        / len(results),
        "lift_rate": sum(r["lifted"] for r in results) / len(results),
        "success_rate": sum(r["success"] for r in results) / len(results),
        "episodes": results,
    }
    print(f"Mean minimum gripper-handle distance {report['mean_min_gripper_handle_distance_m']:.4f} m")
    print(f"Lift rate {report['lift_rate']:.1%}")
    print(f"Success rate {report['success_rate']:.1%}")
    if args.output:
        write_json(args.output, report)


if __name__ == "__main__":
    main()
