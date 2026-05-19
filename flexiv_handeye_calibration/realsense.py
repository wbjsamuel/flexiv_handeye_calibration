from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CameraIntrinsics:
    matrix: np.ndarray
    dist_coeffs: np.ndarray
    width: int
    height: int

    def to_json(self) -> dict[str, Any]:
        return {
            "camera_matrix": self.matrix.astype(float).tolist(),
            "dist_coeffs": self.dist_coeffs.reshape(-1).astype(float).tolist(),
            "width": int(self.width),
            "height": int(self.height),
        }


class RealSenseD435:
    def __init__(self, serial_number: str, width: int = 1280, height: int = 720, fps: int = 30):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise ImportError("Install pyrealsense2 or use recorded images instead.") from exc

        self._rs = rs
        self.serial_number = serial_number
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_device(serial_number)
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.profile = None

    def start(self) -> None:
        self.profile = self.pipeline.start(self.config)

    def stop(self) -> None:
        self.pipeline.stop()

    def get_intrinsics(self) -> CameraIntrinsics:
        if self.profile is None:
            raise RuntimeError("Call start() before reading intrinsics")
        rs = self._rs
        stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = stream.get_intrinsics()
        matrix = np.array(
            [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
            dtype=float,
        )
        return CameraIntrinsics(
            matrix=matrix,
            dist_coeffs=np.asarray(intr.coeffs, dtype=float),
            width=int(intr.width),
            height=int(intr.height),
        )

    def read_color(self, timeout_ms: int = 5000) -> np.ndarray:
        frames = self.pipeline.wait_for_frames(timeout_ms)
        color = frames.get_color_frame()
        if not color:
            raise RuntimeError("RealSense color frame is empty")
        return np.asanyarray(color.get_data())

