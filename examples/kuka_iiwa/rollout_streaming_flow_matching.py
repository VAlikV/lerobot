"""Execute SFP on KUKA with one integrated action per control tick."""

import argparse
import json
import logging
import math
import time
from pathlib import Path

import draccus
import torch

from lerobot.common.control_utils import follower_smooth_move_to
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.streaming_flow_matching.modeling_streaming_flow_matching import (
    StreamingFlowMatchingPolicy,
)
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.processor import RobotProcessorPipeline
from lerobot.processor.converters import robot_action_to_transition, transition_to_robot_action
from lerobot.robots.kuka_iiwa.robot_kinematic_processor import KukaJointBoundsAndSafety
from lerobot.utils.robot_utils import precise_sleep
from record_config import RecordingConfig
from lerobot.robots.kuka_iiwa import KukaIiwa


def make_safety_pipeline(joint_offset_deg: float = 2.0) -> RobotProcessorPipeline:
    return RobotProcessorPipeline(
        steps=[KukaJointBoundsAndSafety(joint_offset_deg=joint_offset_deg)],
        to_transition=robot_action_to_transition,
        to_output=transition_to_robot_action,
    )


def predict_robot_action(policy, preprocessor, postprocessor, frame, features, safety):
    # Predict one action and check that all its values are finite.
    action = postprocessor(policy.select_action(preprocessor(frame)))
    
    if not torch.isfinite(action).all():
        raise ValueError("SFP produced a non-finite robot action")

    command = make_robot_action(action, features)
    return safety(command)


def validate_kuka_contract(policy, metadata) -> None:
    cfg = policy.config
    if cfg.state_feature_names != metadata.features["observation.state"]["names"]:
        raise ValueError("Dataset state feature order differs from checkpoint")
    if cfg.action_feature_names != metadata.features["action"]["names"]:
        raise ValueError("Dataset action feature order differs from checkpoint")
    expected = [f"joint_{i}.pos" for i in range(1, 8)] + ["gripper.pos"]
    if cfg.action_feature_names != expected:
        raise ValueError("This rollout requires seven absolute joints in degrees and gripper.pos")
    if list(cfg.image_features) != list(metadata.camera_keys):
        raise ValueError("Dataset camera order differs from checkpoint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--n-action-steps", type=int, default=None, help="1 = fresh feedback every tick")
    parser.add_argument("--integration-steps-per-action", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Replay dataset; do not connect hardware")
    args = parser.parse_args()

    with args.config.open() as f:
        recording = draccus.decode(RecordingConfig, json.load(f))
    max_steps = recording.rollout.max_steps_per_episode
    if recording.rollout.max_episodes < 1 or max_steps < 1:
        parser.error("rollout.max_episodes and rollout.max_steps_per_episode must be positive")

    # Load the dataset metadata and configure the pretrained policy.
    metadata = LeRobotDatasetMetadata(args.dataset)
    policy = StreamingFlowMatchingPolicy.from_pretrained(
        args.model, cli_overrides=[f"--device={recording.rollout.device}"]
    )
    if args.n_action_steps is not None:
        policy.config.n_action_steps = args.n_action_steps
    if args.integration_steps_per_action is not None:
        policy.config.integration_steps_per_action = args.integration_steps_per_action
    policy.config.__post_init__()
    device = policy.config.device
    validate_kuka_contract(policy, metadata)
    policy.to(device).eval()

    # Set up policy processors and pipelines
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=args.model,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    safety = make_safety_pipeline()

    # Dry run mode
    if args.dry_run:
        dataset = LeRobotDataset(args.dataset)
        last_episode = None

        for i in range(min(len(dataset), max_steps)):
            sample = dataset[i]
            episode = int(sample["episode_index"])
            if episode != last_episode:
                policy.reset()
                pre.reset()
                post.reset()
                last_episode = episode

            frame = {key: sample[key].unsqueeze(0) for key in policy.config.input_features}
            command = predict_robot_action(policy, pre, post, frame, metadata.features, safety)
            if i % 30 == 0:
                print(f"frame={i} command={command}")
        return

    if recording.robot.use_task_space or not recording.robot.use_direct_joint_control:
        raise ValueError("SFP KUKA rollout requires direct absolute joint control")
    if recording.fps != metadata.fps:
        raise ValueError("Recording/control FPS must match the training dataset")
    if set(recording.robot.cameras) != {
        key.removeprefix("observation.images.") for key in policy.config.image_features
    }:
        raise ValueError("Robot cameras differ from checkpoint")

    safety = make_safety_pipeline(recording.pipeline.joint_offset_deg)
    follower = KukaIiwa(recording.robot)
    if list(follower.action_features) != policy.config.action_feature_names:
        raise ValueError("Robot action order differs from checkpoint")
    if [
        k for k, value in follower.observation_features.items() if value is float
    ] != policy.config.state_feature_names:
        raise ValueError("Robot state order differs from checkpoint")

    names = list(follower.action_features)
    pose = recording.dataset.reset_pose
    if len(pose) != len(names) or not all(math.isfinite(value) for value in pose):
        raise ValueError("dataset.reset_pose must contain eight finite values in robot action order")
    reset_target = dict(zip(names, pose, strict=True))

    period = 1 / metadata.fps
    try:
        follower.connect()
        for episode in range(recording.rollout.max_episodes):
            # Move to the reset pose
            if reset_target is not None:
                observation = follower.get_observation()
                current = {name: observation[name] for name in follower.action_features}
                follower_smooth_move_to(follower, current, reset_target, duration_s=3.0)

            policy.reset()
            pre.reset()
            post.reset()
            safety.reset()

            for _ in range(max_steps):
                start = time.perf_counter()

                frame = build_inference_frame(
                    observation=follower.get_observation(), ds_features=metadata.features, device=device
                )

                command = predict_robot_action(policy, pre, post, frame, metadata.features, safety)
                follower.send_action(command)

                elapsed = time.perf_counter() - start
                if elapsed > period:
                    logging.warning("SFP control tick %.1f ms exceeds %.1f ms", elapsed * 1000, period * 1000)
                precise_sleep(max(0, period - elapsed))

            print(f"Episode {episode + 1} finished")

    except KeyboardInterrupt:
        print("Stopping SFP rollout")

    finally:
        if follower.is_connected:
            follower.disconnect()


if __name__ == "__main__":
    main()
