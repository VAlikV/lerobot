# Streaming Flow Policy

This experiment uses Lerobot to describe and train policy; Robosuite to set-up environment in MuJoCo; datasets from Robomimic.

Current set-up includes a Panda robot in the `NutAssemblySquare` environment at 20 Hz. The SFP (Streaming Flow Policy) takes the robot's state and input from two 84×84 cameras to predict absolute Cartesian targets for the `OSC_POSE` controller (from the `robosuite` framework). This is a vision-based adaptation of the experiment described in the [SFP paper](https://proceedings.mlr.press/v305/jiang25a.html), where RoboMimic is evaluated using state-based inputs.

## Data Preparation

```bash
MUJOCO_GL=egl python -m examples.robosuite.prepare \
--output-root outputs/square_mh
```

By default, the converter reads a fixed revision of the [Square MH](https://huggingface.co/datasets/kevin-ys-zhang/robomimic_square_mh) dataset. For a local version, use the `--source-root /path/to/snapshot` flag; for a test conversion, use `--episodes 0 1`.

- **Observation at time step t:** Includes measured world-frame XYZ coordinates (in meters) and Euler angles (in radians), derived from the original end-effector (EEF) body quaternion. For consecutive frames, the angle representation is chosen to minimize the difference modulo 2π. The last coordinate, `gripper.open_fraction`, is a continuous gripper open fraction in [0, 1].
- **Action at time step t:** The converter clips and scales the first six components of the original command according to the `OSC_POSE` configuration. The world-frame position increment is added to the measured XYZ coordinates. The orientation increment—represented as a rotation vector—is left-multiplied by the measured EEF body rotation. If the angular increment is zero, the previous target orientation is maintained. The final output is recorded as XYZ coordinates and Euler angles, unwrapped relative to the previous target. The last action coordinate is the commanded opening at the end of this control interval (0 closed, 1 open). The converter reconstructs the Panda actuator setpoint from its initial 0.5 and the recorded command direction. Each 50 ms interval contains 25 physics steps of 0.005 opening fraction, with saturation at the limits. This preserves the closing force when an object blocks the fingers. SFP uses piecewise-linear interpolation between normalized action samples and the slope of each segment as its trajectory derivative.
- **Cameras.** Both cameras are rendered in robosuite with the same camera path as evaluation. At every frame the converter restores the recorded arm joints, finger joints, and square-nut pose from the low-dimensional data, then renders without stepping physics. The generated images are upright RGB uint8 at 84×84 and remain aligned with their original state and action row. This uses the evaluation scene and reconstructs the visible poses from the Hub fields.
- **Episodes.** LeRobot records statistics and indices. The file `meta/robomimic.json` stores the mapping to the original episodes, along with the environment configuration.

## Training and assessment

Run from the LeRobot directory with the checkout on the Python path. Prepare the new dataset in a fresh directory before training.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from lerobot.scripts.lerobot_train import main; main()' \
  --config_path=examples/robosuite/train_square.json \
  > "logs/sfp_square-$(date +%Y%m%d-%H%M%S).log" 2>&1

MUJOCO_GL=egl python -m examples.robosuite.evaluate \
  --dataset-root outputs/square_mh_open_fraction \
  --model outputs/sfp_square_open_fraction/checkpoints/last/pretrained_model_ema \
  --episodes 50 --max-steps 800 --seed 0 --n-action-steps 8 \
  --output outputs/eval_square.json --record-dir outputs/recordings
```

Display the window - `MUJOCO_GL=glx` and `--render`.

### Automated experiments

After preparing the dataset, run the experiment script from the LeRobot directory:

```bash
python -m examples.robosuite.experiment outputs/exp2 \
  --config examples/robosuite/train_square.json \
  --checkpoints 50000 100000 \
  --n-action-steps 4 6 8 \
  --integration-steps-per-action 1 2 4 \
  > /tmp/robosuite-exp2.log 2>&1
```

The script creates a new experiment directory, trains once, and evaluates every combination of
the three lists (18 evaluations in this example). Use `last` to select the final checkpoint.
Requested checkpoint steps must match the training configuration's `save_freq` or final `steps`.
The script uses EMA weights when enabled by the training configuration.

```text
outputs/exp2/
├── train.json                         # Training configuration used for the run
├── train.log
├── training/checkpoints/              # Policy weights and training state
├── recordings/
│   ├── eval.json                      # Five episodes, 800 steps maximum, seed 0
│   ├── eval.log
│   └── episodes/                     # Portable rollouts for playback
└── evaluations/
    ├── summary.csv                    # Metrics for all completed configurations
    └── 050000_actions4_integration1/
        ├── eval.json                  # 50 episodes, 800 steps maximum, seed 0
        └── eval.log
```

The five recorded episodes use the final checkpoint by default, `n_action_steps=8`, and the
training configuration's `integration_steps_per_action`. To record another checkpoint, pass
`--record-checkpoint 50000`. Grid evaluations do not save rollout traces. The default grid is
`--checkpoints last --n-action-steps 8 --integration-steps-per-action 1`.

Play a recorded episode with:

```bash
python -m examples.robosuite.playback outputs/exp2/recordings/episodes/episode_0000
```

### Stage metrics

Each episode reports `min_gripper_handle_distance_m`, the closest 3D distance between the Panda grip site and the SquareNut handle site at reset or after any control step. The `lifted` flag records whether the gripper held the nut with its center at least 5 cm above the tabletop at any sampled instant. A subsequent drop still counts as a lift. Placement uses the environment’s existing success check.

The summary reports the mean of the episode minima in meters (`mean_min_gripper_handle_distance_m`), the fraction of all episodes with a lift (`lift_rate`), and the fraction with successful placement (`success_rate`).

### Runtime Transformation

`control.py` encodes the measured pose in the same way as the converter and passes the most recently sent target through a checkpoint normalizer. On the first timestep, the measured pose is used instead. Frames from the simulator are vertically flipped—following the convention of the original dataset—and converted to CHW format with a value range of [0, 1].

After denormalizing the policy output, the world-space XYZ coordinates are passed directly. The Euler XYZ angles are converted into an end-effector (EEF) body rotation; a constant rotation—from the body to the control site—is applied to the right, and the resulting site orientation is then passed as a world-space rotation vector (rotvec). The continuous Panda gripper accepts a clipped absolute opening fraction and moves its two actuators toward that setpoint at the original finger speed. The clipped setpoint is fed back to SFP. Evaluation selects the original sign-based controller for older datasets and checkpoints with `gripper.pos`. Both must use the same schema.

## Replay

```bash
python -m examples.robosuite.replay --episode 0 --output outputs/replay_square_absolute.json
```

The replay script reconstructs absolute targets from the original data, issues a command for timestep *t*, and compares the result against the observation at *t+1*. The report includes errors for position, orientation, joint angles, and gripper state, as well as a success metric. By default, the reset is approximate. To restore the saved MuJoCo state, provide the `--source-hdf5 /path/to/low_dim_v141.hdf5` argument, using the file from the [original Square MH dataset](https://downloads.cs.stanford.edu/downloads/rt_benchmark/square/mh/low_dim_v141.hdf5).

```bash
SQUARE_SOURCE=/path/to/local/snapshot python -m pytest examples/robosuite/tests -q
```
## Recording Evaluations and Local Playback

Add `--record-dir outputs/square_rollouts` to the evaluation command.
Specify a new directory. You can set `--episodes 2` to record multiple rollouts.

The `episode_0000` subdirectory contains a portable binary scene file (`model.mjb`) along with its assets and XML definition, a `trace.npz` file containing arrays, and an `episode.json` file with the episode result and the MuJoCo version used. Ensure you have the same version of MuJoCo installed locally as was used for the recording.

```bash
python -m examples.robosuite.playback /path/to/episode_0000
python -m examples.robosuite.playback /path/to/episode_0000 --camera free --speed 0.5
```

By default, playback follows the simulation time using the `agentview` camera.
To use the wrist-mounted camera view, specify `--camera robot0_eye_in_hand`; to use wall-clock time, specify `--clock wall`. Once playback finishes, the window remains on the final frame.
