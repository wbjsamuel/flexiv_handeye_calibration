#!/usr/bin/env bash
set -euo pipefail
uv run flexiv-calib-capture --config configs/calibration.local.yaml --camera left_wrist --samples 25
