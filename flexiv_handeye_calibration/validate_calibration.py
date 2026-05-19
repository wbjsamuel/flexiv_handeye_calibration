from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import cv2
import numpy as np

from .board import detect_target_pose
from .capture_dataset import _build_robot
from .config import camera_config, load_config, require_no_todos
from .realsense import RealSenseD435
from .transforms import (
    compose,
    invert_transform,
    pose_to_transform,
    read_json_transform,
    rotation_angle_rad,
)


def _waypoints(config: dict[str, Any], robot_name: str) -> list[np.ndarray]:
    key = f"{robot_name}_waypoints"
    waypoints = config.get("validation", {}).get(key, [])
    return [pose_to_transform(waypoint[:3], waypoint[3:]) for waypoint in waypoints]


def _transform_path(config: dict[str, Any], camera_name: str, robot_name: str, mode: str) -> Path:
    calibration_dir = Path(config["outputs"]["calibration_dir"])
    camera_frame = config["cameras"][camera_name]["frame"]
    robot = config["robots"][robot_name]
    if mode == "eye-in-hand":
        return calibration_dir / camera_name / f"{camera_frame}_to_{robot['tcp_frame']}_transform.json"
    if mode == "external":
        return calibration_dir / camera_name / f"{camera_frame}_to_{robot['base_frame']}_transform.json"
    raise ValueError(f"Unsupported validation mode {mode}")


def _target_to_tcp_path(config: dict[str, Any], camera_name: str, robot_name: str) -> Path:
    tcp_frame = config["robots"][robot_name]["tcp_frame"]
    return Path(config["outputs"]["calibration_dir"]) / camera_name / f"calibration_target_to_{tcp_frame}_transform.json"


def _rotation_deg(transform: np.ndarray) -> float:
    return float(np.rad2deg(rotation_angle_rad(transform[:3, :3])))


def _residual(predicted: np.ndarray, measured: np.ndarray) -> dict[str, float]:
    delta = compose(invert_transform(predicted), measured)
    return {
        "translation_error_m": float(np.linalg.norm(delta[:3, 3])),
        "rotation_error_deg": _rotation_deg(delta),
    }


def _validate_eye_in_hand(samples: list[dict[str, Any]], camera_to_tcp: np.ndarray) -> dict[str, Any]:
    target_to_base_estimates = [
        compose(np.asarray(sample["tcp_to_base"]), camera_to_tcp, np.asarray(sample["target_to_camera"]))
        for sample in samples
    ]
    reference = _average_transforms(target_to_base_estimates)
    residuals = [_residual(reference, estimate) for estimate in target_to_base_estimates]
    return {"reference_target_to_base": reference.tolist(), "residuals": residuals}


def _validate_external(
    samples: list[dict[str, Any]],
    camera_to_base: np.ndarray,
    target_to_tcp: np.ndarray,
) -> dict[str, Any]:
    base_to_camera = invert_transform(camera_to_base)
    residuals = []
    for sample in samples:
        tcp_to_base = np.asarray(sample["tcp_to_base"], dtype=float)
        measured_target_to_camera = np.asarray(sample["target_to_camera"], dtype=float)
        predicted_target_to_camera = compose(base_to_camera, tcp_to_base, target_to_tcp)
        residuals.append(_residual(predicted_target_to_camera, measured_target_to_camera))
    return {"residuals": residuals}


def _average_transforms(transforms: list[np.ndarray]) -> np.ndarray:
    rotations = np.stack([transform[:3, :3] for transform in transforms], axis=0)
    u, _, vh = np.linalg.svd(rotations.mean(axis=0))
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh
    translation = np.stack([transform[:3, 3] for transform in transforms], axis=0).mean(axis=0)
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def _summarize(residuals: list[dict[str, float]], config: dict[str, Any]) -> dict[str, Any]:
    translation_errors = [item["translation_error_m"] for item in residuals]
    rotation_errors = [item["rotation_error_deg"] for item in residuals]
    max_mean_translation = float(config["validation"].get("max_mean_translation_error_m", 0.01))
    max_mean_rotation = float(config["validation"].get("max_mean_rotation_error_deg", 2.0))
    summary = {
        "sample_count": len(residuals),
        "mean_translation_error_m": mean(translation_errors),
        "max_translation_error_m": max(translation_errors),
        "mean_rotation_error_deg": mean(rotation_errors),
        "max_rotation_error_deg": max(rotation_errors),
        "max_mean_translation_error_m": max_mean_translation,
        "max_mean_rotation_error_deg": max_mean_rotation,
    }
    summary["passed"] = (
        summary["mean_translation_error_m"] <= max_mean_translation
        and summary["mean_rotation_error_deg"] <= max_mean_rotation
    )
    return summary


def validate(args: argparse.Namespace) -> Path:
    config = load_config(args.config)
    require_no_todos(config, allow_todos=args.allow_todos)
    camera_cfg = camera_config(config, args.camera)
    robot_name = args.robot or camera_cfg.get("mounted_on_robot")
    if robot_name is None:
        raise ValueError("External validation requires --robot")

    waypoints = _waypoints(config, robot_name)
    if not waypoints:
        raise ValueError(f"No validation.{robot_name}_waypoints configured")
    if args.samples is not None:
        waypoints = waypoints[: args.samples]

    width, height = camera_cfg.get("color_resolution", [1280, 720])
    camera = RealSenseD435(camera_cfg["serial_number"], width, height, camera_cfg.get("fps", 30))
    robot = _build_robot(config, robot_name)
    robot.enable()
    robot.wait_until_operational()

    output_dir = Path(args.output_dir or config["validation"]["output_dir"]) / args.camera
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    transform = read_json_transform(args.transform or _transform_path(config, args.camera, robot_name, args.mode))
    target_to_tcp = None
    if args.mode == "external":
        target_to_tcp = read_json_transform(args.target_to_tcp or _target_to_tcp_path(config, args.camera, robot_name))

    samples: list[dict[str, Any]] = []
    camera.start()
    intrinsics = camera.get_intrinsics()
    try:
        for index, waypoint in enumerate(waypoints):
            print(f"[{index + 1}/{len(waypoints)}] Moving robot '{robot_name}' to validation waypoint...")
            robot.move_cartesian_pose(waypoint, max_linear_vel=args.max_linear_vel)
            time.sleep(args.settle_time_s)
            color = camera.read_color()
            detection = detect_target_pose(
                color,
                intrinsics.matrix,
                intrinsics.dist_coeffs,
                config["calibration_target"],
            )
            if detection is None:
                print("  target not detected; validation sample skipped")
                continue
            state = robot.get_state()
            image_name = f"{index:04d}.png"
            cv2.imwrite(str(images_dir / image_name), color)
            samples.append(
                {
                    "index": index,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "camera": args.camera,
                    "robot": robot_name,
                    "image": str(Path("images") / image_name),
                    "tcp_to_base": state.tcp_to_base.tolist(),
                    "target_to_camera": detection.target_to_camera.tolist(),
                    "reprojection_error_px": detection.reprojection_error_px,
                }
            )
            print(f"  accepted; reprojection error {detection.reprojection_error_px:.3f}px")
    finally:
        camera.stop()

    if not samples:
        raise RuntimeError("No valid validation samples captured")
    if args.mode == "eye-in-hand":
        validation = _validate_eye_in_hand(samples, transform)
    else:
        validation = _validate_external(samples, transform, target_to_tcp)
    summary = _summarize(validation["residuals"], config)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "camera": args.camera,
        "robot": robot_name,
        "transform": str(args.transform or _transform_path(config, args.camera, robot_name, args.mode)),
        "target_to_tcp": str(args.target_to_tcp or _target_to_tcp_path(config, args.camera, robot_name))
        if args.mode == "external"
        else None,
        "summary": summary,
        "validation": validation,
        "samples": samples,
    }
    output_path = output_dir / "validation_report.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote validation report to {output_path}")
    print(
        "PASS" if summary["passed"] else "FAIL",
        f"mean translation={summary['mean_translation_error_m']:.4f}m",
        f"mean rotation={summary['mean_rotation_error_deg']:.2f}deg",
    )
    if not summary["passed"] and args.fail_on_error:
        raise SystemExit(2)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automatically validate calibration with RDK waypoint motion.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--camera", required=True, choices=["left_wrist", "right_wrist", "external"])
    parser.add_argument("--mode", required=True, choices=["eye-in-hand", "external"])
    parser.add_argument("--robot", help="Robot used for validation. Required for external camera.")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--transform", help="Override camera transform JSON path")
    parser.add_argument("--target-to-tcp", help="Override calibration_target_to_<tcp> transform path for external mode")
    parser.add_argument("--output-dir")
    parser.add_argument("--settle-time-s", type=float, default=0.5)
    parser.add_argument("--max-linear-vel", type=float, default=0.04)
    parser.add_argument("--fail-on-error", action="store_true")
    parser.add_argument("--allow-todos", action="store_true")
    return parser


def main() -> None:
    validate(build_parser().parse_args())


if __name__ == "__main__":
    main()

