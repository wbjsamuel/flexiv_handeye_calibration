from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .transforms import compose, pose_to_transform


@dataclass
class RobotState:
    tcp_to_base: np.ndarray
    raw_state: dict[str, Any]


class FlexivRizon4s:
    """Small adapter around Flexiv RDK.

    Flexiv RDK 1.9 connects by robot serial number. The TCP pose reported by
    RobotStates.tcp_pose is [x, y, z, qw, qx, qy, qz] in the world/base frame.
    """

    def __init__(self, serial_number: str, flange_to_tcp: np.ndarray | None = None):
        self.serial_number = serial_number
        self.flange_to_tcp = flange_to_tcp if flange_to_tcp is not None else np.eye(4)
        self._module = None
        self.robot = self._create_robot()

    def _create_robot(self) -> Any:
        errors: list[str] = []
        for module_name in ("flexivrdk", "flexiv_rdk"):
            try:
                module = __import__(module_name)
            except ImportError as exc:
                errors.append(str(exc))
                continue
            for attr in ("Robot", "RobotClient"):
                if hasattr(module, attr):
                    self._module = module
                    return getattr(module, attr)(self.serial_number)
        raise ImportError(
            "Could not import Flexiv RDK Python bindings. Install flexivrdk==1.9.x from the Flexiv RDK manual. "
            f"Tried flexivrdk/flexiv_rdk: {errors}"
        )

    def enable(self) -> None:
        for name in ("Enable", "enable"):
            if hasattr(self.robot, name):
                getattr(self.robot, name)()
                return

    def wait_until_operational(self, poll_s: float = 1.0) -> None:
        import time

        for name in ("operational", "Operational"):
            if hasattr(self.robot, name):
                while not getattr(self.robot, name)():
                    time.sleep(poll_s)
                return

    def get_state(self) -> RobotState:
        state = self._read_state_object()
        raw = _object_to_dict(state)
        pose = _extract_pose(raw)
        flange_to_base = _pose_array_to_transform(pose)
        tcp_to_base = compose(flange_to_base, self.flange_to_tcp)
        return RobotState(tcp_to_base=tcp_to_base, raw_state=raw)

    def _read_state_object(self) -> Any:
        if hasattr(self.robot, "states"):
            return self.robot.states()
        if hasattr(self.robot, "get_robot_states"):
            return self.robot.get_robot_states()
        if hasattr(self.robot, "GetRobotStates"):
            return self.robot.GetRobotStates()
        raise AttributeError("Flexiv robot object does not expose a known state method")

    def move_cartesian_pose(self, tcp_to_base: np.ndarray, max_linear_vel: float = 0.05) -> None:
        """Move with RDK 1.9 NRT primitive execution using MoveL.

        This is intentionally only called when capture is run with
        --use-waypoints. Manual capture reads states but never commands motion.
        """
        import time

        if self._module is None:
            raise RuntimeError("Flexiv RDK module was not loaded")
        if hasattr(self._module, "Mode") and hasattr(self.robot, "SwitchMode"):
            self.robot.SwitchMode(self._module.Mode.NRT_PRIMITIVE_EXECUTION)
        elif hasattr(self.robot, "switch_mode"):
            self.robot.switch_mode("NRT_PRIMITIVE_EXECUTION")

        xyz = tcp_to_base[:3, 3].astype(float).tolist()
        rpy_deg = _rotation_matrix_to_euler_zyx_deg(tcp_to_base[:3, :3])
        coord = self._make_coord(xyz, rpy_deg)
        if hasattr(self.robot, "ExecutePrimitive"):
            self.robot.ExecutePrimitive("MoveL", {"target": coord, "vel": float(max_linear_vel)})
        elif hasattr(self.robot, "execute_primitive"):
            self.robot.execute_primitive("MoveL", {"target": coord, "vel": float(max_linear_vel)})
        else:
            raise AttributeError("Flexiv RDK robot object does not expose ExecutePrimitive")

        while not self._reached_target():
            time.sleep(0.2)

    def _make_coord(self, xyz: list[float], rpy_deg: list[float]) -> Any:
        if self._module is not None and hasattr(self._module, "Coord"):
            return self._module.Coord(xyz, rpy_deg, ["WORLD", "WORLD_ORIGIN"])
        return {"position": xyz, "euler_zyx_deg": rpy_deg, "reference": ["WORLD", "WORLD_ORIGIN"]}

    def _reached_target(self) -> bool:
        states = None
        for name in ("primitive_states", "primitiveStates", "PrimitiveStates"):
            if hasattr(self.robot, name):
                attr = getattr(self.robot, name)
                states = attr() if callable(attr) else attr
                break
        if states is None:
            return True
        value = states.get("reachedTarget", states.get("reached_target", False))
        if isinstance(value, tuple) and len(value) == 2:
            value = value[1]
        return bool(value)


def _object_to_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    result: dict[str, Any] = {}
    for name in dir(value):
        if name.startswith("_"):
            continue
        try:
            attr = getattr(value, name)
        except Exception:
            continue
        if callable(attr):
            continue
        result[name] = attr
    return result


def _extract_pose(state: dict[str, Any]) -> list[float]:
    for key in ("tcp_pose", "tcpPose", "T_TCP_BASE", "flange_pose", "flangePose"):
        value = state.get(key)
        if value is not None:
            array = np.asarray(value, dtype=float).reshape(-1)
            if array.size in (7, 16):
                return array.tolist()
    available = ", ".join(sorted(state.keys()))
    raise KeyError(f"Could not find TCP pose in Flexiv state. Available fields: {available}")


def _pose_array_to_transform(pose: list[float]) -> np.ndarray:
    array = np.asarray(pose, dtype=float).reshape(-1)
    if array.size == 16:
        return array.reshape(4, 4)
    if array.size != 7:
        raise ValueError(f"Expected 7-vector pose or 4x4 matrix, got {array.size} values")
    # Flexiv RDK 1.9 uses [x, y, z, qw, qx, qy, qz], while the rest of this
    # package stores quaternions as [qx, qy, qz, qw].
    quat_xyzw = [array[4], array[5], array[6], array[3]]
    return pose_to_transform(array[:3], quat_xyzw)


def _rotation_matrix_to_euler_zyx_deg(rotation: np.ndarray) -> list[float]:
    # Returns [rot_x, rot_y, rot_z] in degrees for Flexiv Coord. The primitive
    # manual describes these as Euler ZYX angles around X/Y/Z axes.
    sy = float(np.sqrt(rotation[0, 0] * rotation[0, 0] + rotation[1, 0] * rotation[1, 0]))
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(rotation[2, 1], rotation[2, 2])
        y = np.arctan2(-rotation[2, 0], sy)
        z = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        x = np.arctan2(-rotation[1, 2], rotation[1, 1])
        y = np.arctan2(-rotation[2, 0], sy)
        z = 0.0
    return np.rad2deg([x, y, z]).astype(float).tolist()
