from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

import cv2
import numpy as np

from .config import camera_config, load_config
from .transforms import compose, invert_transform, make_transform, write_json_transform


def _load_dataset(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    if "samples" not in data:
        raise ValueError(f"{path} does not contain calibration samples")
    return data


def _split_rt(transforms: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    return [t[:3, :3] for t in transforms], [t[:3, 3] for t in transforms]


def _solve_eye_in_hand(samples: list[dict[str, Any]]) -> np.ndarray:
    tcp_to_base = [np.asarray(sample["tcp_to_base"], dtype=float) for sample in samples]
    target_to_camera = [np.asarray(sample["target_to_camera"], dtype=float) for sample in samples]
    rotations_gripper_to_base, translations_gripper_to_base = _split_rt(tcp_to_base)
    rotations_target_to_cam, translations_target_to_cam = _split_rt(target_to_camera)
    rotation_cam_to_tcp, translation_cam_to_tcp = cv2.calibrateHandEye(
        rotations_gripper_to_base,
        translations_gripper_to_base,
        rotations_target_to_cam,
        translations_target_to_cam,
        method=cv2.CALIB_HAND_EYE_TSAI,
    )
    return make_transform(rotation_cam_to_tcp, translation_cam_to_tcp.reshape(3))


def _solve_external_camera(samples: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Estimate camera_to_base and target_to_tcp for a static external camera.

    For each sample:
        T_base_tcp_i * T_tcp_target = T_base_camera * T_camera_target_i
    """
    target_to_camera = [np.asarray(sample["target_to_camera"], dtype=float) for sample in samples]
    tcp_to_base = [np.asarray(sample["tcp_to_base"], dtype=float) for sample in samples]
    base_to_tcp = [invert_transform(transform) for transform in tcp_to_base]

    if not hasattr(cv2, "calibrateRobotWorldHandEye"):
        raise RuntimeError("External camera calibration requires OpenCV calibrateRobotWorldHandEye")

    method = getattr(cv2, "CALIB_ROBOT_WORLD_HAND_EYE_SHAH", 0)
    rotation_base_to_target, translation_base_to_target, _, _ = cv2.calibrateRobotWorldHandEye(
        [transform[:3, :3] for transform in target_to_camera],
        [transform[:3, 3] for transform in target_to_camera],
        [transform[:3, :3] for transform in base_to_tcp],
        [transform[:3, 3] for transform in base_to_tcp],
        method=method,
    )
    base_to_target = make_transform(rotation_base_to_target, translation_base_to_target.reshape(3))
    camera_to_base_estimates = [
        invert_transform(compose(target_to_camera_i, base_to_target))
        for target_to_camera_i in target_to_camera
    ]
    camera_to_base = _average_transforms(camera_to_base_estimates)
    target_to_tcp_estimates = [
        compose(invert_transform(tcp_to_base_i), invert_transform(camera_to_base), target_to_camera_i)
        for tcp_to_base_i, target_to_camera_i in zip(tcp_to_base, target_to_camera)
    ]
    target_to_tcp = _average_transforms(target_to_tcp_estimates)
    return camera_to_base, target_to_tcp


def _average_transforms(transforms: list[np.ndarray]) -> np.ndarray:
    rotations = np.stack([transform[:3, :3] for transform in transforms], axis=0)
    u, _, vh = np.linalg.svd(rotations.mean(axis=0))
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh
    translation = np.stack([transform[:3, 3] for transform in transforms], axis=0).mean(axis=0)
    return make_transform(rotation, translation)


def _metadata(dataset: dict[str, Any], mode: str) -> dict[str, Any]:
    errors = [float(sample.get("reprojection_error_px", np.nan)) for sample in dataset["samples"]]
    finite_errors = [error for error in errors if np.isfinite(error)]
    return {
        "mode": mode,
        "sample_count": len(dataset["samples"]),
        "mean_reprojection_error_px": mean(finite_errors) if finite_errors else None,
        "camera": dataset.get("camera"),
        "robot": dataset.get("robot"),
        "intrinsics": dataset.get("intrinsics"),
    }


def solve(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    dataset = _load_dataset(args.samples)
    samples = dataset["samples"]
    if len(samples) < args.min_samples:
        raise ValueError(f"Need at least {args.min_samples} samples, found {len(samples)}")

    camera_name = dataset.get("camera") or args.camera
    if not camera_name:
        raise ValueError("Camera name missing; pass --camera")
    cam_cfg = camera_config(config, camera_name)
    robot_name = dataset.get("robot") or args.robot or cam_cfg.get("mounted_on_robot")
    if not robot_name:
        raise ValueError("Robot name missing; pass --robot")

    camera_frame = cam_cfg["frame"]
    base_frame = config["robots"][robot_name]["base_frame"]
    tcp_frame = config["robots"][robot_name]["tcp_frame"]
    output_dir = Path(args.output_dir or config["outputs"]["calibration_dir"]) / camera_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "eye-in-hand":
        camera_to_tcp = _solve_eye_in_hand(samples)
        tcp_to_camera = invert_transform(camera_to_tcp)
        metadata = _metadata(dataset, args.mode)
        write_json_transform(output_dir / f"{camera_frame}_to_{tcp_frame}_transform.json", camera_frame, tcp_frame, camera_to_tcp, metadata)
        write_json_transform(output_dir / f"{tcp_frame}_to_{camera_frame}_transform.json", tcp_frame, camera_frame, tcp_to_camera, metadata)
    elif args.mode == "external":
        camera_to_base, target_to_tcp = _solve_external_camera(samples)
        metadata = _metadata(dataset, args.mode)
        write_json_transform(output_dir / f"{camera_frame}_to_{base_frame}_transform.json", camera_frame, base_frame, camera_to_base, metadata)
        write_json_transform(output_dir / f"{base_frame}_to_{camera_frame}_transform.json", base_frame, camera_frame, invert_transform(camera_to_base), metadata)
        write_json_transform(output_dir / f"calibration_target_to_{tcp_frame}_transform.json", "calibration_target", tcp_frame, target_to_tcp, metadata)
    else:
        raise ValueError(f"Unsupported mode {args.mode}")

    print(f"Wrote calibration results to {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Solve hand-eye/external camera calibration.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--samples", required=True, help="Path to samples.json from flexiv-calib-capture")
    parser.add_argument("--mode", required=True, choices=["eye-in-hand", "external"])
    parser.add_argument("--camera")
    parser.add_argument("--robot")
    parser.add_argument("--output-dir")
    parser.add_argument("--min-samples", type=int, default=10)
    return parser


def main() -> None:
    solve(build_parser().parse_args())


if __name__ == "__main__":
    main()
