from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .transforms import compose, invert_transform, read_json_transform, write_raw_matrix_transform


def export(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    calibration_dir = Path(args.calibration_dir or config["outputs"]["calibration_dir"])
    rdp_dir = Path(args.output_dir or config["outputs"]["rdp_dir"]) / "v6"
    rdp_dir.mkdir(parents=True, exist_ok=True)

    required = _rdp_v6_transforms(calibration_dir)
    for filename, transform in required.items():
        write_raw_matrix_transform(rdp_dir / filename, transform)
    print(f"Wrote {len(required)} RDP v6 raw-matrix transform files to {rdp_dir}")


def _load_required(calibration_dir: Path, relative_path: str):
    path = calibration_dir / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Missing required calibration item: {path}")
    return read_json_transform(path)


def _rdp_v6_transforms(calibration_dir: Path) -> dict[str, object]:
    world_to_left_base = _load_required(
        calibration_dir, "world/world_to_left_robot_base_transform.json"
    )
    world_to_right_base = _load_required(
        calibration_dir, "world/world_to_right_robot_base_transform.json"
    )
    left_wrist_to_left_tcp = _load_required(
        calibration_dir, "left_wrist/left_wrist_camera_to_left_robot_tcp_transform.json"
    )
    external_to_left_base = _load_required(
        calibration_dir, "external/external_camera_to_left_robot_base_transform.json"
    )

    external_to_world = compose(invert_transform(world_to_left_base), external_to_left_base)
    external_to_right_base = compose(world_to_right_base, external_to_world)

    return {
        "world_to_right_robot_base_transform.json": world_to_right_base,
        "external_camera_to_right_robot_base_transform.json": external_to_right_base,
        "world_to_left_robot_base_transform.json": world_to_left_base,
        "left_wrist_camera_to_left_robot_tcp_transform.json": left_wrist_to_left_tcp,
        "external_camera_to_left_robot_base_transform.json": external_to_left_base,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Copy solved transforms into an RDP-style data/calibration directory."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--calibration-dir")
    parser.add_argument("--output-dir")
    return parser


def main() -> None:
    export(build_parser().parse_args())


if __name__ == "__main__":
    main()
