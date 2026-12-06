import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from postprocess_head_marker import filter_marker_trajectory, transform_trajectory, verify_result
from best_post_process.filtering import FilterConfig


class MovingHeadMarkerTests(unittest.TestCase):
    def inputs(self):
        count = 18
        time_s = np.arange(count) / 15
        geometry = dict(frame_index=np.arange(count), head_marker_valid=np.ones(count, bool))
        transform = np.tile(np.eye(4), (count, 1, 1))
        transform[:, :3, :3] = Rotation.from_euler('xyz', np.c_[.1 * time_s, -.2 * time_s, .3 * time_s]).as_matrix()
        transform[:, :3, 3] = np.c_[.1 * time_s, .02 * time_s, .6 + .03 * time_s]
        geometry['T_head_marker'] = transform
        marker_pose = np.tile(np.eye(4), (count, 1, 1))
        marker_pose[:, :3, 3] = [.2, -.1, .04]
        source = dict(frame_index=np.arange(count), time_s=time_s,
                      zed_image_timestamp_ns=1_000_000_000 + np.rint(time_s * 1e9).astype(np.int64),
                      T_reference_grasp_center=transform @ marker_pose, pose_valid=np.ones(count, bool),
                      grasp_state=np.r_[np.zeros(6), np.ones(6), np.zeros(6)].astype(np.int8),
                      grasp_valid=np.ones(count, bool))
        objects = dict(position_marker_m=np.full((count, 3), np.nan),
                       constraint_valid=np.zeros(count, bool), radius_m=np.zeros(count))
        return source, geometry, objects, marker_pose

    def test_moving_camera_is_removed_before_filtering(self):
        source, geometry, objects, expected = self.inputs()
        actual, valid = transform_trajectory(source, geometry)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        result, selection = filter_marker_trajectory(source, geometry, objects, FilterConfig())
        np.testing.assert_allclose(result['T_marker_grasp'], expected, atol=1e-12)
        self.assertEqual(selection['close_frame_index'], 6)
        self.assertEqual(selection['reopen_frame_index'], 12)
        self.assertEqual(verify_result(result, source, geometry, FilterConfig())['status'], 'passed')

    def test_missing_marker_is_not_filled_as_a_hand_outlier(self):
        source, geometry, objects, _ = self.inputs()
        geometry['head_marker_valid'][3] = False
        geometry['T_head_marker'][3] = np.nan
        result, _ = filter_marker_trajectory(source, geometry, objects, FilterConfig())
        self.assertFalse(result['pose_valid'][3])
        self.assertFalse(result['position_repaired'][3])
        self.assertTrue(np.isnan(result['T_marker_grasp'][3]).all())
        verify_result(result, source, geometry, FilterConfig())

    def test_reopen_tail_and_gripper_are_preserved(self):
        source, geometry, objects, _ = self.inputs()
        source['T_reference_grasp_center'][13:, 0, 3] += [.04, -.06, .09, -.03, .05]
        result, _ = filter_marker_trajectory(source, geometry, objects, FilterConfig())
        np.testing.assert_array_equal(result['T_marker_grasp'][12:], result['T_marker_grasp_raw'][12:])
        np.testing.assert_array_equal(result['grasp_state'], source['grasp_state'])
        verify_result(result, source, geometry, FilterConfig())


if __name__ == '__main__':
    unittest.main()
