from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .transforms import rodrigues_to_transform


@dataclass(frozen=True)
class DetectionResult:
    target_to_camera: np.ndarray
    image_points: np.ndarray
    object_points: np.ndarray
    reprojection_error_px: float


def _aruco_dictionary(cv2: Any, name: str) -> Any:
    aruco = cv2.aruco
    if not hasattr(aruco, name):
        raise ValueError(f"OpenCV aruco dictionary '{name}' is not available")
    return aruco.getPredefinedDictionary(getattr(aruco, name))


def _mean_reprojection_error(
    object_points: np.ndarray,
    image_points: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> float:
    import cv2

    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
    projected = projected.reshape(-1, 2)
    image_points = image_points.reshape(-1, 2)
    return float(np.linalg.norm(projected - image_points, axis=1).mean())


def detect_target_pose(
    color_bgr: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    target_config: dict[str, Any],
) -> DetectionResult | None:
    """Detect the calibration target and return T_camera_target."""
    import cv2

    target_type = str(target_config.get("type", "charuco")).lower()
    gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)

    if target_type == "charuco":
        aruco = cv2.aruco
        dictionary = _aruco_dictionary(cv2, target_config.get("aruco_dictionary", "DICT_4X4_50"))
        squares = (int(target_config["squares_x"]), int(target_config["squares_y"]))
        if hasattr(aruco, "CharucoBoard_create"):
            board = aruco.CharucoBoard_create(
                squares[0],
                squares[1],
                float(target_config["square_length_m"]),
                float(target_config["marker_length_m"]),
                dictionary,
            )
        else:
            board = aruco.CharucoBoard(
                squares,
                float(target_config["square_length_m"]),
                float(target_config["marker_length_m"]),
                dictionary,
            )
        corners, ids, _ = aruco.detectMarkers(gray, dictionary)
        if ids is None or len(ids) == 0:
            return None
        _, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
            corners, ids, gray, board, camera_matrix, dist_coeffs
        )
        if charuco_ids is None or len(charuco_ids) < 6:
            return None
        object_points = board.getChessboardCorners()[charuco_ids.flatten()].astype(np.float32)
        image_points = charuco_corners.reshape(-1, 2).astype(np.float32)
        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None
        return DetectionResult(
            target_to_camera=rodrigues_to_transform(rvec, tvec),
            image_points=image_points,
            object_points=object_points,
            reprojection_error_px=_mean_reprojection_error(
                object_points, image_points, rvec, tvec, camera_matrix, dist_coeffs
            ),
        )

    if target_type == "chessboard":
        pattern = tuple(int(v) for v in target_config["chessboard_inner_corners"])
        square = float(target_config["chessboard_square_size_m"])
        ok, corners = cv2.findChessboardCorners(gray, pattern)
        if not ok:
            return None
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        object_points = np.zeros((pattern[0] * pattern[1], 3), np.float32)
        object_points[:, :2] = np.mgrid[0 : pattern[0], 0 : pattern[1]].T.reshape(-1, 2)
        object_points *= square
        image_points = corners.reshape(-1, 2).astype(np.float32)
        ok, rvec, tvec = cv2.solvePnP(object_points, image_points, camera_matrix, dist_coeffs)
        if not ok:
            return None
        return DetectionResult(
            target_to_camera=rodrigues_to_transform(rvec, tvec),
            image_points=image_points,
            object_points=object_points,
            reprojection_error_px=_mean_reprojection_error(
                object_points, image_points, rvec, tvec, camera_matrix, dist_coeffs
            ),
        )

    raise ValueError(f"Unsupported calibration_target.type '{target_type}'")
