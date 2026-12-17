"""Prepare a two-camera action-imitation Square MH dataset for lerobot-train."""

import argparse
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.random_utils import set_seed

from .absolute import AbsoluteTargets
from .contract import (
    CAMERAS,
    FPS,
    NAMES,
    REPO_ID,
    REVISION,
    SOURCE,
    State,
    indices,
    manifest,
    open_source,
    source_state,
    write_json,
)
from .environment import make_env, render_rgb, restore_frame


def features() -> dict:
    return {
        "observation.state": {"dtype": "float32", "shape": (len(NAMES),), "names": NAMES},
        "action": {"dtype": "float32", "shape": (len(NAMES),), "names": NAMES},
        **{
            key: {"dtype": "image", "shape": (3, 84, 84), "names": ["channels", "height", "width"]}
            for key in CAMERAS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--episodes", nargs="+", type=int)
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error("Choose a new output directory")
    if args.episodes and (min(args.episodes) < 0 or len(set(args.episodes)) != len(args.episodes)):
        parser.error("Expected distinct nonnegative episode indices")
    ds = open_source(args.source_root, args.episodes, download_videos=False)
    meta = manifest(ds.root)
    episodes = sorted(args.episodes) if args.episodes else list(range(ds.num_episodes))
    if ds.root.resolve() in args.output_root.resolve().parents:
        parser.error("Output must be outside the source dataset")
    out = LeRobotDataset.create(
        REPO_ID,
        fps=FPS,
        features=features(),
        root=args.output_root,
        robot_type="panda",
        use_videos=False,
    )
    env = None
    try:
        set_seed(0)
        env = make_env(meta, 1, False, vision=True, continuous=True)
        for episode in episodes:
            rows = indices(ds, episode)
            set_seed(episode)
            env.reset()
            state = State(ds.get_raw_item(rows.start)["observation.state"][-2:])
            targets = AbsoluteTargets(meta, continuous=True)
            for i in rows:
                row = ds.get_raw_item(i)
                restore_frame(env, row)
                observation = source_state(state, row, continuous=True)
                task = ds.meta.tasks.index[int(row["task_index"])]
                out.add_frame(
                    {
                        "observation.state": observation,
                        "action": targets(row, observation),
                        "task": task,
                        **render_rgb(env),
                    }
                )
            out.save_episode()
            print(f"Saved episode {episode}, {out.num_frames} frames total", flush=True)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            out.finalize()
    meta.update(
        mode="cartesian",
        action_space="absolute",
        imitation="action",
        gripper_representation="open_fraction",
        source_repo=SOURCE,
        source_revision=REVISION if not args.source_root else str(ds.root.resolve()),
        source_episodes=episodes,
        camera_source="robosuite_low_dim_frame_restore",
    )
    write_json(out.root / "meta/robomimic.json", meta)


if __name__ == "__main__":
    main()
