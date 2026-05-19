#!/usr/bin/env bash
set -euo pipefail
uv run flexiv-calib-capture --config configs/calibration.local.yaml --camera right_wrist --samples 25
