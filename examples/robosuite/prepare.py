"""Prepare a two-camera action-imitation Square MH dataset for lerobot-train."""

import argparse
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import decode_video_frames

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
    ds = open_source(args.source_root, args.episodes)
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
    try:
        for episode in episodes:
            rows = indices(ds, episode)
            # Decode each stream once per episode, avoiding a seek per training frame.
            images = {}
            for key in CAMERAS:
                offset = ds.meta.episodes[episode][f"videos/{key}/from_timestamp"]
                images[key] = decode_video_frames(
                    ds.root / ds.meta.get_video_file_path(episode, key),
                    [offset + i / FPS for i in range(len(rows))],
                    tolerance_s=0.001,
                    backend="pyav",
                    return_uint8=True,
                )
            state = State(ds.get_raw_item(rows.start)["observation.state"][-2:])
            targets = AbsoluteTargets(meta, continuous=True)
            for t, i in enumerate(rows):
                row = ds.get_raw_item(i)
                observation = source_state(state, row, continuous=True)
                task = ds.meta.tasks.index[int(row["task_index"])]
                out.add_frame(
                    {
                        "observation.state": observation,
                        "action": targets(row, observation),
                        "task": task,
                        **{key: images[key][t].numpy() for key in CAMERAS},
                    }
                )
            out.save_episode()
            print(f"Saved episode {episode}, {out.num_frames} frames total", flush=True)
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
    )
    write_json(out.root / "meta/robomimic.json", meta)


if __name__ == "__main__":
    main()
