#!/usr/bin/env bash
set -euo pipefail
uv run flexiv-calib-validate --config configs/calibration.local.yaml --camera left_wrist --mode eye-in-hand --fail-on-error
uv run flexiv-calib-validate --config configs/calibration.local.yaml --camera right_wrist --mode eye-in-hand --fail-on-error
uv run flexiv-calib-validate --config configs/calibration.local.yaml --camera external --mode external --robot left --fail-on-error

