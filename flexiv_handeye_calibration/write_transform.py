from __future__ import annotations

import argparse
from pathlib import Path

from .transforms import pose_to_transform, read_json_transform, write_json_transform


def write_transform(args: argparse.Namespace) -> None:
    if args.matrix_json:
        transform = read_json_transform(args.matrix_json)
    else:
        if args.translation is None or args.quaternion_xyzw is None:
            raise ValueError("Provide either --matrix-json or both --translation and --quaternion-xyzw")
        transform = pose_to_transform(args.translation, args.quaternion_xyzw)

    output = Path(args.output)
    write_json_transform(output, args.source, args.target, transform, {"source": "manual"})
    print(f"Wrote {args.source}_to_{args.target} transform to {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Write a manually measured transform into the internal calibration format."
    )
    parser.add_argument("--source", required=True, help="Source frame A in A_to_B")
    parser.add_argument("--target", required=True, help="Target frame B in A_to_B")
    parser.add_argument("--output", required=True)
    parser.add_argument("--matrix-json", help="Existing raw 4x4 JSON array or internal transform JSON")
    parser.add_argument("--translation", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--quaternion-xyzw", type=float, nargs=4, metavar=("QX", "QY", "QZ", "QW"))
    return parser


def main() -> None:
    write_transform(build_parser().parse_args())


if __name__ == "__main__":
    main()

