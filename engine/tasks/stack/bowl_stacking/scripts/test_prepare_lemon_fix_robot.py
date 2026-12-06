"""Independent coordinate/tool regression checks for fix_robot supervision."""
import unittest

import numpy as np

from prepare_lemon_fix_robot import convert_actions, encode, poses


class RobotConversionTest(unittest.TestCase):
    def test_noncommuting_base_camera_marker_and_tool(self):
        base_camera = np.array([[0., -1., 0., .4], [1., 0., 0., -.2],
                                [0., 0., 1., .8], [0., 0., 0., 1.]])
        marker_camera = np.array([[1., 0., 0., .1], [0., 0., -1., .3],
                                  [0., 1., 0., .2], [0., 0., 0., 1.]])
        tool = np.array([[0., 0., 1., .01], [1., 0., 0., .02],
                         [0., 1., 0., .16], [0., 0., 0., 1.]])
        marker_grasp = np.array([[0., 1., 0., .2], [0., 0., 1., .1],
                                 [1., 0., 0., .5], [0., 0., 0., 1.]])
        source = np.r_[encode(marker_grasp), 1.].astype(np.float32)[None]
        base_marker = base_camera @ np.linalg.inv(marker_camera)
        result = convert_actions(source, base_marker, tool)
        # Compose named coordinate edges and verify an off-origin tool point,
        # which detects wrong multiplication order or a duplicated tool offset.
        point = np.array([.03, -.04, .06, 1.])
        expected = base_camera @ np.linalg.solve(marker_camera, marker_grasp @ point)
        actual = poses(result)[0] @ tool @ point
        np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0)
        np.testing.assert_allclose(np.linalg.inv(base_camera) @ poses(result)[0] @ tool,
                                   np.linalg.solve(marker_camera, marker_grasp), atol=2e-7)
        np.testing.assert_array_equal(result[:, 9], source[:, 9])

    def test_per_episode_marker_transform_and_invalid_grasp_preservation(self):
        source = np.array([[.1, .2, .3, 1, 0, 0, 1, 0, 0, 0],
                           [.1, .2, .3, 1, 0, 0, 1, 0, 0, 1],
                           [np.nan] * 9 + [0]], dtype=np.float32)
        transforms = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
        transforms[1, :3, 3] = [.4, -.5, .6]
        tool = np.eye(4)
        tool[2, 3] = .16
        result = convert_actions(source, transforms, tool)
        np.testing.assert_allclose(result[:2, :3], [[.1, .2, .14], [.5, -.3, .74]], atol=1e-7)
        self.assertTrue(np.isnan(result[2, :9]).all())
        np.testing.assert_array_equal(result[:, 9], source[:, 9])


if __name__ == '__main__':
    unittest.main()
