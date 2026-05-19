from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .board import detect_target_pose
from .config import camera_config, load_config, require_no_todos, robot_config
from .flexiv_robot import FlexivRizon4s
from .realsense import RealSenseD435
from .transforms import pose_to_transform


def _build_robot(config: dict, robot_name: str) -> FlexivRizon4s:
    robot = robot_config(config, robot_name)
    flange_to_tcp_cfg = robot.get("flange_to_tcp", {})
    flange_to_tcp = pose_to_transform(
        flange_to_tcp_cfg.get("translation_m", [0.0, 0.0, 0.0]),
        flange_to_tcp_cfg.get("quaternion_xyzw", [0.0, 0.0, 0.0, 1.0]),
    )
    return FlexivRizon4s(robot["serial_number"], flange_to_tcp=flange_to_tcp)


def _waypoint_sequence(config: dict, robot_name: str) -> list[np.ndarray]:
    key = f"{robot_name}_waypoints"
    waypoints = config.get("capture", {}).get(key, [])
    return [pose_to_transform(waypoint[:3], waypoint[3:]) for waypoint in waypoints]


def capture(args: argparse.Namespace) -> Path:
    config = load_config(args.config)
    require_no_todos(config, allow_todos=args.allow_todos)
    camera_cfg = camera_config(config, args.camera)
    robot_name = args.robot or camera_cfg.get("mounted_on_robot")
    if robot_name is None:
        raise ValueError("External camera capture still needs --robot to record moving calibration target poses")

    width, height = camera_cfg.get("color_resolution", [1280, 720])
    camera = RealSenseD435(camera_cfg["serial_number"], width, height, camera_cfg.get("fps", 30))
    robot = _build_robot(config, robot_name)
    output_dir = Path(args.output_dir or config["capture"]["output_dir"]) / args.camera
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    camera.start()
    intrinsics = camera.get_intrinsics()
    samples: list[dict] = []
    try:
        if args.use_waypoints:
            waypoints = _waypoint_sequence(config, robot_name)
            if not waypoints:
                raise ValueError(f"No capture.{robot_name}_waypoints configured")
            robot.enable()
            robot.wait_until_operational()
            sample_plan = list(enumerate(waypoints[: args.samples]))
            print(f"Capturing {len(sample_plan)} waypoint samples for camera '{args.camera}'.")
        else:
            sample_plan = [(index, None) for index in range(args.samples)]
            print(f"Capturing {args.samples} manual samples for camera '{args.camera}'. Press Enter per sample.")

        for index, waypoint in sample_plan:
            if waypoint is None:
                input(f"[{index + 1}/{args.samples}] Move to a diverse pose with target visible, then press Enter...")
            else:
                print(f"[{index + 1}/{len(sample_plan)}] Moving robot '{robot_name}' to configured waypoint...")
                robot.move_cartesian_pose(waypoint, max_linear_vel=args.max_linear_vel)
            time.sleep(float(args.settle_time_s))
            color = camera.read_color()
            detection = detect_target_pose(
                color,
                intrinsics.matrix,
                intrinsics.dist_coeffs,
                config["calibration_target"],
            )
            if detection is None:
                print("  target not detected; sample skipped")
                continue
            state = robot.get_state()
            image_name = f"{index:04d}.png"
            cv2.imwrite(str(images_dir / image_name), color)
            sample = {
                "index": index,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "camera": args.camera,
                "robot": robot_name,
                "image": str(Path("images") / image_name),
                "tcp_to_base": state.tcp_to_base.tolist(),
                "target_to_camera": detection.target_to_camera.tolist(),
                "reprojection_error_px": detection.reprojection_error_px,
                "robot_state": state.raw_state,
            }
            samples.append(sample)
            print(f"  accepted; reprojection error {detection.reprojection_error_px:.3f}px")
    finally:
        camera.stop()

    dataset = {
        "camera": args.camera,
        "robot": robot_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "intrinsics": intrinsics.to_json(),
        "samples": samples,
    }
    output_path = output_dir / "samples.json"
    output_path.write_text(json.dumps(dataset, indent=2) + "\n")
    print(f"Wrote {len(samples)} samples to {output_path}")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture Flexiv/RealSense calibration samples.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--camera", required=True, choices=["left_wrist", "right_wrist", "external"])
    parser.add_argument("--robot", help="Robot used for this capture. Required for external camera.")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output-dir")
    parser.add_argument("--settle-time-s", type=float, default=0.5)
    parser.add_argument(
        "--use-waypoints",
        action="store_true",
        help="Command robot motion through Flexiv RDK 1.9 using capture.<robot>_waypoints.",
    )
    parser.add_argument("--max-linear-vel", type=float, default=0.05)
    parser.add_argument("--allow-todos", action="store_true")
    return parser


def main() -> None:
    capture(build_parser().parse_args())


if __name__ == "__main__":
    main()
