#!/usr/bin/env bash
set -euo pipefail
uv run flexiv-calib-capture --config configs/calibration.local.yaml --camera external --robot left --samples 25
