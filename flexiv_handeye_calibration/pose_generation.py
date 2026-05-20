from __future__ import annotations

from typing import Any

import numpy as np

from .transforms import compose, make_transform, pose_to_transform


def euler_xyz_deg_to_matrix(euler_xyz_deg: list[float]) -> np.ndarray:
    rx, ry, rz = np.deg2rad(np.asarray(euler_xyz_deg, dtype=float))
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rot_z @ rot_y @ rot_x


def relative_motion_to_transform(motion: dict[str, Any]) -> np.ndarray:
    translation = motion.get("translation_m", [0.0, 0.0, 0.0])
    euler_xyz_deg = motion.get("euler_xyz_deg", [0.0, 0.0, 0.0])
    return make_transform(euler_xyz_deg_to_matrix(euler_xyz_deg), translation)


def origin_pose(config: dict[str, Any], robot_name: str) -> np.ndarray:
    robot = config["robots"][robot_name]
    pose = robot.get("origin_pose")
    if pose is None:
        raise ValueError(f"robots.{robot_name}.origin_pose is required for generated robot motion")
    return pose_to_transform(pose["translation_m"], pose["quaternion_xyzw"])


def relative_motions(config: dict[str, Any], phase: str, robot_name: str) -> list[dict[str, Any]]:
    phase_config = config.get(phase, {})
    robot_key = f"{robot_name}_relative_movements"
    motions = phase_config.get(robot_key)
    if motions is None:
        motions = phase_config.get("relative_movements", [])
    if not motions:
        raise ValueError(f"No {phase}.{robot_key} or {phase}.relative_movements configured")
    return motions


def generate_tcp_poses(config: dict[str, Any], phase: str, robot_name: str) -> list[np.ndarray]:
    origin = origin_pose(config, robot_name)
    poses = []
    for motion in relative_motions(config, phase, robot_name):
        poses.append(compose(origin, relative_motion_to_transform(motion)))
    return poses

