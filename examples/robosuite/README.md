# Streaming Flow Policy

This experiment uses a Panda robot in the `NutAssemblySquare` environment at 20 Hz. The SFP (Streaming Flow Policy) takes the robot's state and input from two 84×84 cameras to predict absolute Cartesian targets for the `OSC_POSE` controller (from the `robosuite` framework). This is a vision-based adaptation of the experiment described in the [SFP paper](https://proceedings.mlr.press/v305/jiang25a.html), where RoboMimic is evaluated using state-based inputs.

## Data Preparation

```bash
python -m examples.robosuite.prepare \
--output-root outputs/square_mh_absolute_cartesian
```

By default, the converter reads a fixed revision of the [Square MH](https://huggingface.co/datasets/kevin-ys-zhang/robomimic_square_mh) dataset. For a local version, use the `--source-root /path/to/snapshot` flag; for a test conversion, use `--episodes 0 1`.

- **Observation at time step t:** Includes measured world-frame XYZ coordinates (in meters) and Euler angles (in radians), derived from the original end-effector (EEF) body quaternion. For consecutive frames, the angle representation is chosen to minimize the difference modulo 2π. The gripper state is encoded as +1 (open) or −1 (closed); for the first frame, a threshold of 0.055 m is used to determine the open/closed state, while subsequent frames inherit the sign of the previous non-zero command.
- **Action at time step t:** The converter clips and scales the first six components of the original command according to the `OSC_POSE` configuration. The world-frame position increment is added to the measured XYZ coordinates. The orientation increment—represented as a rotation vector—is left-multiplied by the measured EEF body rotation. If the angular increment is zero, the previous target orientation is maintained. The final output is recorded as XYZ coordinates and Euler angles, unwrapped relative to the previous target. The gripper sign is inverted, following the Panda convention.
- **Cameras.** Raw video is decoded based on timestamps into RGB uint8 format and saved as images. The 84×84 resolution and the order `agentview`, `robot0_eye_in_hand` are preserved.
- **Episodes.** LeRobot records statistics and indices. The file `meta/robomimic.json` stores the mapping to the original episodes, along with the environment configuration. ## Training and assessment

```bash
lerobot-train\ 
--dataset.repo_id=local/square_mh_absolute_cartesian \ 
--dataset.root=outputs/square_mh_absolute_cartesian \ 
--policy.type=streaming_flow_matching --policy.imitation=action \ 
--policy.action_reset_from_state=true --policy.device=cuda \ 
--policy.variant=deterministic --policy.n_obs_steps=2 --policy.horizon=16 \ 
--policy.n_action_steps=8 --policy.integration_steps_per_action=1 \ 
--policy.resize_shape='[84,84]' --policy.sigma=0.1 --policy.stabilizing_gain=1 \ 
--policy.optimizer_lr=1e-4 --policy.optimizer_weight_decay=1e-6 \ 
--policy.scheduler_warmup_steps=500 --ema.enable=true --ema.power=0.75 \ 
--batch_size=32 --steps=100000 --save_freq=5000 --seed=0 \ 
--env_eval_freq=0 --policy.push_to_hub=false --output_dir=outputs/sfp_square

MUJOCO_GL=egl python -m examples.robosuite.evaluate \ 
--dataset-root outputs/square_mh_absolute_cartesian \ 
--model outputs/sfp_square/checkpoints/last/pretrained_model_ema \ 
--episodes 50 --max-steps 400 --seed 0 --output outputs/eval_square.json
```

Display the window - `MUJOCO_GL=glx` and `--render`.

### Runtime Transformation

`control.py` encodes the measured pose in the same way as the converter and passes the most recently sent target through a checkpoint normalizer. On the first timestep, the measured pose is used instead. Frames from the simulator are vertically flipped—following the convention of the original dataset—and converted to CHW format with a value range of [0, 1].

After denormalizing the policy output, the world-space XYZ coordinates are passed directly. The Euler XYZ angles are converted into an end-effector (EEF) body rotation; a constant rotation—from the body to the control site—is applied to the right, and the resulting site orientation is then passed as a world-space rotation vector (rotvec). The gripper target value is discretized and inverted for the Panda robot; if the value is zero, the previous command is maintained. `env.step` receives seven values ​​in `OSC_POSE` mode with `control_delta=False`. The target pose—expressed in dataset units and with the gripper state already discretized—is returned to the SFP history.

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