#!/usr/bin/env bash
set -euo pipefail
uv run flexiv-calib-solve --config configs/calibration.local.yaml --mode eye-in-hand --samples data/captures/left_wrist/samples.json
uv run flexiv-calib-solve --config configs/calibration.local.yaml --mode eye-in-hand --samples data/captures/right_wrist/samples.json
uv run flexiv-calib-solve --config configs/calibration.local.yaml --mode external --samples data/captures/external/samples.json
uv run flexiv-calib-export-rdp --config configs/calibration.local.yaml
