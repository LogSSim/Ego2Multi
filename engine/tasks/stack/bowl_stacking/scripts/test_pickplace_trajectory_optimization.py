import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from pickplace_trajectory_optimization import PickPlaceConfig, optimize_phase, optimize_pick_place


class PickPlaceOptimizationTests(unittest.TestCase):
    def test_reversals_become_monotonic_without_moving_to_target(self):
        time_s = np.arange(7) / 15
        position = np.c_[[.30, .25, .27, .20, .22, .15, .10], np.zeros((7, 2))]
        result, report = optimize_phase(time_s, position, [0, 0, 0], PickPlaceConfig(max_change_m=.03))
        self.assertEqual(report['status'], 'optimized')
        self.assertLessEqual(np.diff(np.linalg.norm(result, axis=1)).max(), 1e-7)
        self.assertLessEqual(np.linalg.norm(result - position, axis=1).max(), .03 + 1e-8)
        np.testing.assert_array_equal(result[[0, -1]], position[[0, -1]])
        self.assertGreater(np.linalg.norm(result[-1]), .09)
        self.assertLess(report['acceleration_rms_after_m_s2'], report['acceleration_rms_before_m_s2'])

    def test_infeasible_endpoint_or_bound_is_not_hidden(self):
        position = np.c_[[.1, .2, .3], np.zeros((3, 2))]
        result, report = optimize_phase(np.arange(3) / 15, position, [0, 0, 0])
        self.assertFalse(report['accepted'])
        self.assertEqual(report['status'], 'infeasible_bounds_or_fixed_endpoints')
        np.testing.assert_array_equal(result, position)
        self.assertGreater(report['after']['increasing_pairs'], 0)

    def inputs(self):
        count = 18
        time_s = np.arange(count) / 15
        poses = np.tile(np.eye(4), (count, 1, 1))
        poses[:, :3, :3] = Rotation.from_euler('xyz', np.c_[time_s, -.2 * time_s, .3 * time_s]).as_matrix()
        poses[:, :3, 3] = np.c_[np.r_[.3, .24, .26, .2, .18, .1,
                                     .4, .35, .37, .3, .2, .1,
                                     .2, .3, .4, .5, .6, .7], np.zeros((count, 2))]
        return dict(time_s=time_s, frame_index=np.arange(count), poses=poses,
                    pose_valid=np.ones(count, bool), grasp_state=np.repeat([0, 1, 0], 6),
                    grasp_valid=np.ones(count, bool), pick_target_m=[0, 0, 0], place_target_m=[0, 0, 0])

    def test_event_frames_orientation_and_tail_are_exact(self):
        inputs = self.inputs()
        result, report = optimize_pick_place(**inputs)
        self.assertEqual(report['status'], 'passed')
        self.assertGreater(report['changed_frames'], 0)
        np.testing.assert_array_equal(result['T_marker_grasp'][12:], inputs['poses'][12:])
        np.testing.assert_array_equal(result['T_marker_grasp'][:, :3, :3], inputs['poses'][:, :3, :3])
        np.testing.assert_array_equal(result['T_marker_grasp'][[0, 5, 6, 11]], inputs['poses'][[0, 5, 6, 11]])
        np.testing.assert_array_equal(result['grasp_state'], inputs['grasp_state'])
        self.assertEqual(report['exactly_preserved_tail_frames'], 6)

    def test_missing_poses_are_retained_and_never_bridged(self):
        inputs = self.inputs()
        inputs['poses'][3] = np.nan
        inputs['pose_valid'][3] = False
        result, report = optimize_pick_place(**inputs)
        self.assertTrue(np.isnan(result['T_marker_grasp'][3]).all())
        self.assertFalse(result['pose_valid'][3])
        self.assertEqual(report['invalid_pose_frames_retained'], 1)
        self.assertEqual(len([block for block in report['blocks'] if block['phase'] == 'approach']), 2)

    def test_true_time_affects_smoothing(self):
        position = np.c_[[.30, .26, .24, .15, .10], np.zeros((5, 2))]
        config = PickPlaceConfig(max_change_m=.04, smoothing_strength=2.)
        regular, report = optimize_phase(np.arange(5) / 15, position, [0, 0, 0], config)
        irregular, irregular_report = optimize_phase([0, .05, .12, .2, .27], position, [0, 0, 0], config)
        self.assertTrue(report['accepted'])
        self.assertTrue(irregular_report['accepted'])
        self.assertGreater(np.linalg.norm(regular - irregular), 1e-5)

    def test_exact_target_is_not_displaced_or_nonfinite(self):
        position = np.c_[[.1, .04, .0], np.zeros((3, 2))]
        result, report = optimize_phase(np.arange(3) / 15, position, [0, 0, 0])
        self.assertTrue(report['accepted'])
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(result[-1], [0, 0, 0])


if __name__ == '__main__':
    unittest.main()
