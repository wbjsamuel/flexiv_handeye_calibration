import unittest

import numpy as np

from flexiv_handeye_calibration.transforms import (
    compose,
    invert_transform,
    pose_to_transform,
    transform_to_pose,
)
from flexiv_handeye_calibration.pose_generation import generate_tcp_poses


class TransformTests(unittest.TestCase):
    def test_invert_transform_round_trip(self):
        transform = pose_to_transform([0.1, -0.2, 0.3], [0.1, 0.2, 0.3, 0.9])
        identity = compose(transform, invert_transform(transform))
        np.testing.assert_allclose(identity, np.eye(4), atol=1e-9)

    def test_pose_round_trip_normalizes_quaternion(self):
        transform = pose_to_transform([1.0, 2.0, 3.0], [0.0, 0.0, 0.5, 0.5])
        pose = transform_to_pose(transform)
        rebuilt = pose_to_transform(pose["translation_m"], pose["quaternion_xyzw"])
        np.testing.assert_allclose(rebuilt, transform, atol=1e-9)

    def test_generate_tcp_poses_applies_relative_motion_to_origin(self):
        config = {
            "robots": {
                "left": {
                    "origin_pose": {
                        "translation_m": [1.0, 2.0, 3.0],
                        "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                    }
                }
            },
            "capture": {
                "relative_movements": [
                    {"translation_m": [0.1, 0.2, 0.3], "euler_xyz_deg": [0.0, 0.0, 0.0]}
                ]
            },
        }
        poses = generate_tcp_poses(config, "capture", "left")
        self.assertEqual(len(poses), 1)
        np.testing.assert_allclose(poses[0][:3, 3], [1.1, 2.2, 3.3], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
