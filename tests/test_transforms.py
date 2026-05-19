import unittest

import numpy as np

from flexiv_handeye_calibration.transforms import (
    compose,
    invert_transform,
    pose_to_transform,
    transform_to_pose,
)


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


if __name__ == "__main__":
    unittest.main()
