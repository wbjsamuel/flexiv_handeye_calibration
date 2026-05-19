from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

TODO_PREFIX = "TODO_"


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping")
    return config


def find_todos(value: Any, prefix: str = "") -> list[str]:
    todos: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            todos.extend(find_todos(child, child_prefix))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            todos.extend(find_todos(child, f"{prefix}[{index}]"))
    elif isinstance(value, str) and value.startswith(TODO_PREFIX):
        todos.append(f"{prefix}: {value}")
    return todos


def require_no_todos(config: dict[str, Any], allow_todos: bool = False) -> None:
    todos = find_todos(config)
    if todos and not allow_todos:
        formatted = "\n  - ".join(todos)
        raise ValueError(f"Fill in calibration config TODOs first:\n  - {formatted}")


def camera_config(config: dict[str, Any], camera_name: str) -> dict[str, Any]:
    try:
        camera = config["cameras"][camera_name]
    except KeyError as exc:
        raise KeyError(f"Unknown camera '{camera_name}'. Available: {list(config.get('cameras', {}))}") from exc
    if not isinstance(camera, dict):
        raise ValueError(f"cameras.{camera_name} must be a mapping")
    return camera


def robot_config(config: dict[str, Any], robot_name: str) -> dict[str, Any]:
    try:
        robot = config["robots"][robot_name]
    except KeyError as exc:
        raise KeyError(f"Unknown robot '{robot_name}'. Available: {list(config.get('robots', {}))}") from exc
    if not isinstance(robot, dict):
        raise ValueError(f"robots.{robot_name} must be a mapping")
    return robot

