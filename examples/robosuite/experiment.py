"""Train SFP on Square MH, record rollouts and evaluate a grid of inference settings."""

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

LEROBOT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("train_square.json")


def run(command: list[str], log: Path, env: dict[str, str]) -> None:
    print(f"Running stage, log: {log}", flush=True)
    with log.open("w") as stream:
        subprocess.run(command, cwd=LEROBOT_ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def checkpoint_step(value: str, total_steps: int, save_freq: int) -> int:
    step = total_steps if value == "last" else int(value)
    if not 1 <= step <= total_steps or (step != total_steps and (save_freq <= 0 or step % save_freq)):
        raise ValueError(f"Checkpoint {value} will not be saved with steps={total_steps}, save_freq={save_freq}")
    return step


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New experiment directory")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Training JSON configuration")
    parser.add_argument("--checkpoints", nargs="+", default=["last"], help="Training steps or last")
    parser.add_argument("--n-action-steps", nargs="+", type=int, default=[8])
    parser.add_argument("--integration-steps-per-action", nargs="+", type=int, default=[1])
    parser.add_argument("--record-checkpoint", default="last", help="Training step or last for five rollouts")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    total_steps = config["steps"]
    save_freq = config["save_freq"]
    policy = config["policy"]
    if config.get("resume") or not config.get("save_checkpoint", True):
        parser.error("The training configuration must start a new run and save checkpoints")
    if not all(1 <= steps < policy.get("horizon", 16) for steps in [8, *args.n_action_steps]):
        parser.error("Require 1 <= n_action_steps < horizon, including 8 for recording")
    if min(args.integration_steps_per_action) < 1:
        parser.error("Integration steps must be positive")
    try:
        checkpoints = list(dict.fromkeys(checkpoint_step(c, total_steps, save_freq) for c in args.checkpoints))
        record_step = checkpoint_step(args.record_checkpoint, total_steps, save_freq)
    except ValueError as exc:
        parser.error(str(exc))

    dataset_root = LEROBOT_ROOT / config["dataset"]["root"]
    if not dataset_root.is_dir():
        parser.error(f"Dataset directory does not exist: {dataset_root}")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    training_dir = output / "training"
    config["output_dir"] = str(training_dir)
    config_path = output / "train.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(LEROBOT_ROOT / "src"), env.get("PYTHONPATH")]))
    env["MUJOCO_GL"] = "egl"
    env["PYTHONUNBUFFERED"] = "1"
    run(
        [
            sys.executable,
            "-c",
            "from lerobot.scripts.lerobot_train import main; main()",
            f"--config_path={config_path}",
        ],
        output / "train.log",
        env,
    )

    # The trainer pads checkpoint identifiers to at least six digits.
    checkpoint_width = max(6, len(str(total_steps)))
    model_dir = "pretrained_model_ema" if config.get("ema", {}).get("enable") else "pretrained_model"
    models = {
        step: training_dir / "checkpoints" / f"{step:0{checkpoint_width}d}" / model_dir
        for step in dict.fromkeys([record_step, *checkpoints])
    }
    for model in models.values():
        if not model.is_dir():
            raise FileNotFoundError(f"Expected saved model: {model}")

    def evaluate(
        step: int, actions: int, integration: int, episodes: int, folder: Path, record: bool = False
    ) -> dict:
        folder.mkdir()
        report = folder / "eval.json"
        command = [
            sys.executable,
            "-m",
            "examples.robosuite.evaluate",
            "--dataset-root", str(dataset_root),
            "--model", str(models[step]),
            "--episodes", str(episodes),
            "--max-steps", "400",
            "--seed", "0",
            "--n-action-steps", str(actions),
            "--integration-steps-per-action", str(integration),
            "--output", str(report),
        ]
        if record:
            command.extend(["--record-dir", str(folder / "episodes")])
        run(command, folder / "eval.log", env)
        return json.loads(report.read_text())

    evaluate(
        record_step, 8, policy.get("integration_steps_per_action", 1), 5, output / "recordings", record=True
    )

    evaluations = output / "evaluations"
    evaluations.mkdir()
    fields = [
        "checkpoint",
        "n_action_steps",
        "integration_steps_per_action",
        "mean_min_gripper_handle_distance_m",
        "lift_rate",
        "success_rate",
    ]
    with (evaluations / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for step, actions, integration in itertools.product(
            checkpoints, dict.fromkeys(args.n_action_steps), dict.fromkeys(args.integration_steps_per_action)
        ):
            folder = evaluations / f"{step:0{checkpoint_width}d}_actions{actions}_integration{integration}"
            report = evaluate(step, actions, integration, 50, folder)
            writer.writerow({"checkpoint": step, **{field: report[field] for field in fields[1:]}})
            stream.flush()
    print(f"Experiment complete: {output}", flush=True)


if __name__ == "__main__":
    main()
