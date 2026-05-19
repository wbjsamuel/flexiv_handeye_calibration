from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def as_transform(matrix: Iterable[Iterable[float]]) -> np.ndarray:
    transform = np.asarray(matrix, dtype=float)
    if transform.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 transform, got shape {transform.shape}")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError("Transform bottom row must be [0, 0, 0, 1]")
    return transform


def make_transform(rotation: np.ndarray, translation: Iterable[float]) -> np.ndarray:
    rotation = np.asarray(rotation, dtype=float)
    translation = np.asarray(translation, dtype=float).reshape(3)
    if rotation.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 rotation matrix, got {rotation.shape}")
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def invert_transform(transform: Iterable[Iterable[float]]) -> np.ndarray:
    transform = as_transform(transform)
    inverse = np.eye(4, dtype=float)
    rotation = transform[:3, :3]
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ transform[:3, 3]
    return inverse


def compose(*transforms: Iterable[Iterable[float]]) -> np.ndarray:
    result = np.eye(4, dtype=float)
    for transform in transforms:
        result = result @ as_transform(transform)
    return result


def rotation_angle_rad(rotation: Iterable[Iterable[float]]) -> float:
    rotation = np.asarray(rotation, dtype=float)
    if rotation.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 rotation matrix, got {rotation.shape}")
    cos_angle = (np.trace(rotation) - 1.0) / 2.0
    return float(np.arccos(np.clip(cos_angle, -1.0, 1.0)))


def quat_xyzw_to_matrix(quat_xyzw: Iterable[float]) -> np.ndarray:
    x, y, z, w = np.asarray(quat_xyzw, dtype=float)
    norm = np.linalg.norm([x, y, z, w])
    if norm == 0.0:
        raise ValueError("Quaternion norm is zero")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def matrix_to_quat_xyzw(rotation: Iterable[Iterable[float]]) -> list[float]:
    matrix = np.asarray(rotation, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 rotation matrix, got {matrix.shape}")

    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    else:
        axis = int(np.argmax(np.diag(matrix)))
        if axis == 0:
            scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            w = (matrix[2, 1] - matrix[1, 2]) / scale
            x = 0.25 * scale
            y = (matrix[0, 1] + matrix[1, 0]) / scale
            z = (matrix[0, 2] + matrix[2, 0]) / scale
        elif axis == 1:
            scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            w = (matrix[0, 2] - matrix[2, 0]) / scale
            x = (matrix[0, 1] + matrix[1, 0]) / scale
            y = 0.25 * scale
            z = (matrix[1, 2] + matrix[2, 1]) / scale
        else:
            scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            w = (matrix[1, 0] - matrix[0, 1]) / scale
            x = (matrix[0, 2] + matrix[2, 0]) / scale
            y = (matrix[1, 2] + matrix[2, 1]) / scale
            z = 0.25 * scale

    quat = np.asarray([x, y, z, w], dtype=float)
    quat /= np.linalg.norm(quat)
    return quat.tolist()


def pose_to_transform(translation_m: Iterable[float], quaternion_xyzw: Iterable[float]) -> np.ndarray:
    return make_transform(quat_xyzw_to_matrix(quaternion_xyzw), translation_m)


def transform_to_pose(transform: Iterable[Iterable[float]]) -> dict[str, list[float]]:
    transform = as_transform(transform)
    return {
        "translation_m": transform[:3, 3].astype(float).tolist(),
        "quaternion_xyzw": matrix_to_quat_xyzw(transform[:3, :3]),
    }


def rodrigues_to_transform(rvec: Iterable[float], tvec: Iterable[float]) -> np.ndarray:
    import cv2

    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
    return make_transform(rotation, np.asarray(tvec, dtype=float).reshape(3))


def read_json_transform(path: str | Path) -> np.ndarray:
    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        return as_transform(data)
    if "transform" in data:
        return as_transform(data["transform"])
    if "matrix" in data:
        return as_transform(data["matrix"])
    raise KeyError(f"{path} does not contain a 'transform' matrix")


def write_json_transform(
    path: str | Path,
    source_frame: str,
    target_frame: str,
    transform: Iterable[Iterable[float]],
    metadata: dict[str, Any] | None = None,
) -> None:
    transform = as_transform(transform)
    pose = transform_to_pose(transform)
    payload: dict[str, Any] = {
        "source_frame": source_frame,
        "target_frame": target_frame,
        "convention": "A_to_B: p_B = transform @ p_A_homogeneous",
        "transform": transform.astype(float).tolist(),
        **pose,
    }
    if metadata:
        payload["metadata"] = metadata
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_raw_matrix_transform(path: str | Path, transform: Iterable[Iterable[float]]) -> None:
    transform = as_transform(transform)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(transform.astype(float).tolist()) + "\n")
