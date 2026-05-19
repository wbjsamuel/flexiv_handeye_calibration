# Flexiv Hand-Eye and External Camera Calibration

This package calibrates a bimanual Flexiv Rizon4s setup with three Intel RealSense D435 cameras:

- left wrist D435 mounted on the left robot TCP
- right wrist D435 mounted on the right robot TCP
- one static external D435

The internal output files follow the Reactive Diffusion Policy convention from `data/calibration`: every `A_to_B_transform.json` maps homogeneous points from frame `A` into frame `B`. The RDP export writes raw 4x4 JSON arrays matching `data/calibration/v6`.

## Hardware TODOs

Copy `configs/calibration.example.yaml` to `configs/calibration.local.yaml` and replace these placeholders:

- `TODO_LEFT_RIZON4S_SERIAL`
- `TODO_RIGHT_RIZON4S_SERIAL`
- `TODO_LEFT_WRIST_D435_SERIAL`
- `TODO_RIGHT_WRIST_D435_SERIAL`
- `TODO_EXTERNAL_D435_SERIAL`

Also verify the two robot IP pairs, the three camera frame names, and the optional `flange_to_tcp` transforms.

The default frame names intentionally match RDP v6:

- `world`
- `left_robot_base`
- `right_robot_base`
- `left_robot_tcp`
- `right_robot_tcp`
- `left_wrist_camera`
- `right_wrist_camera`
- `external_camera`

## Install

```bash
cd flexiv_handeye_calibration
uv sync --extra hardware
```

This project expects Flexiv RDK 1.9 Python bindings. If your lab installs the
RDK wheel outside PyPI, install it into the uv-managed environment:

```bash
uv pip install /path/to/flexivrdk-1.9*.whl
```

Install or verify Flexiv RDK 1.9 according to the Flexiv RDK manual:

https://www.flexiv.com/software/rdk/manual/index.html

The adapter connects with `Robot(serial_number)` and reads `tcp_pose` as
`[x, y, z, qw, qx, qy, qz]`, which is the RDK 1.9 convention.

## Calibration Target

Use a rigid ChArUco board by default. The board dimensions in `configs/calibration.local.yaml` must match the printed target exactly. A plain chessboard is also supported by setting:

```yaml
calibration_target:
  type: chessboard
```

Mount the board rigidly for each capture:

- wrist hand-eye: keep the calibration board fixed in the workspace and move the wrist camera around it
- external camera: attach the calibration board rigidly to one TCP, move that robot through diverse poses while the static external camera observes it

## Capture

Use at least 20 diverse poses per camera. Rotate the wrist/TCP across roll, pitch, yaw, and translate over the workspace. Avoid nearly identical views.

```bash
uv run flexiv-calib-capture --config configs/calibration.local.yaml --camera left_wrist --samples 25
uv run flexiv-calib-capture --config configs/calibration.local.yaml --camera right_wrist --samples 25
uv run flexiv-calib-capture --config configs/calibration.local.yaml --camera external --robot left --samples 25
```

The capture command saves color images and `samples.json` under `data/captures/<camera>/`.

By default, capture is manual: the script reads the RDK robot state at each
sample, but it does not move the robot. To let the script move the robot, fill
`capture.left_waypoints` or `capture.right_waypoints` with collision-free poses
and pass `--use-waypoints`:

```bash
uv run flexiv-calib-capture --config configs/calibration.local.yaml --camera left_wrist --samples 25 --use-waypoints
```

Automatic waypoint capture uses Flexiv RDK 1.9 primitive execution. Review every
waypoint at low speed before unattended capture.

## Solve

```bash
uv run flexiv-calib-solve --config configs/calibration.local.yaml --mode eye-in-hand --samples data/captures/left_wrist/samples.json
uv run flexiv-calib-solve --config configs/calibration.local.yaml --mode eye-in-hand --samples data/captures/right_wrist/samples.json
uv run flexiv-calib-solve --config configs/calibration.local.yaml --mode external --samples data/captures/external/samples.json
```

Expected outputs include:

- `left_wrist_camera_to_left_robot_tcp_transform.json`
- `left_robot_tcp_to_left_wrist_camera_transform.json`
- `right_wrist_camera_to_right_robot_tcp_transform.json`
- `right_robot_tcp_to_right_wrist_camera_transform.json`
- `external_camera_to_left_robot_base_transform.json`
- `left_robot_base_to_external_camera_transform.json`

The external camera example references the left robot base because `--robot left` was used during external capture. Use `--robot right` if the calibration board is attached to the right robot.

## Automatic Validation

Validation is automatic and uses Flexiv RDK to move the robot through
`validation.left_waypoints` or `validation.right_waypoints`. These validation
poses should be collision-free and different from the calibration capture poses.

For each waypoint, the validator:

1. commands the robot with RDK primitive motion
2. captures a RealSense D435 image
3. detects the calibration target
4. reads the fresh robot TCP pose
5. computes translation and rotation residuals against the solved transform
6. writes `validation_report.json`

```bash
uv run flexiv-calib-validate \
  --config configs/calibration.local.yaml \
  --camera left_wrist \
  --mode eye-in-hand \
  --fail-on-error

uv run flexiv-calib-validate \
  --config configs/calibration.local.yaml \
  --camera external \
  --mode external \
  --robot left \
  --fail-on-error
```

The pass/fail thresholds are configured in:

```yaml
validation:
  max_mean_translation_error_m: 0.01
  max_mean_rotation_error_deg: 2.0
```

Use `scripts/validate_all.sh` after filling the validation waypoints.

## World/Base Transforms

RDP v6 also requires:

- `world_to_left_robot_base_transform.json`
- `world_to_right_robot_base_transform.json`

Choose a stable `world` frame for the workspace, usually the task/table frame used by your dataset. Then write the two measured transforms:

```bash
uv run flexiv-calib-write-transform \
  --source world \
  --target left_robot_base \
  --translation 0.0 0.0 0.0 \
  --quaternion-xyzw 0.0 0.0 0.0 1.0 \
  --output data/calibration/world/world_to_left_robot_base_transform.json

uv run flexiv-calib-write-transform \
  --source world \
  --target right_robot_base \
  --translation 0.0 0.6 0.0 \
  --quaternion-xyzw 0.0 0.0 0.0 1.0 \
  --output data/calibration/world/world_to_right_robot_base_transform.json
```

Replace the example translations and rotations with surveyed values. These two files are required because RDP v6 stores both robot bases in the shared world frame.

## Export For RDP

```bash
uv run flexiv-calib-export-rdp --config configs/calibration.local.yaml
```

This writes the five RDP v6 calibration items into `data/calibration/rdp/v6/`:

- `world_to_right_robot_base_transform.json`
- `external_camera_to_right_robot_base_transform.json`
- `world_to_left_robot_base_transform.json`
- `left_wrist_camera_to_left_robot_tcp_transform.json`
- `external_camera_to_left_robot_base_transform.json`

The right-base external-camera transform is derived from `external_camera_to_left_robot_base_transform.json` plus the two `world_to_*_robot_base` transforms.

## Quality Checks

- Mean reprojection error should usually be below 1 px for a good printed target and well-focused D435 color stream.
- Automatic validation mean translation and rotation errors should stay below the thresholds in `validation`.
- Use at least 15 accepted samples; 20-30 is better.
- For wrist cameras, keep the fixed target visible from strongly different robot wrist orientations.
- For the external camera, keep the board rigidly attached to the TCP and visible over the useful task workspace.
- Re-run calibration whenever a camera mount, TCP definition, RealSense resolution, or robot base changes.

## Development

```bash
uv sync
uv run python -m unittest discover -s tests
```
