import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from validate_marker_actions import validate_actions


def synthetic_actions():
    count = 3
    poses = np.tile(np.eye(4), (count, 1, 1))
    rotations = Rotation.from_euler('xyz', [[.2, .3, .4], [.3, .4, .5], [.4, .5, .6]])
    poses[:, :3, :3] = rotations.as_matrix()
    poses[:, :3, 3] = [[.1, .2, .3], [.11, .2, .3], [.12, .2, .3]]
    states = np.array([0, 1, 1], np.int8)
    six = poses[:, :3, :2].reshape(count, 6)
    return dict(frame_index=np.arange(count), time_s=np.arange(count) * .1,
                head_image_timestamp_ns=1_000_000_000 + np.arange(count) * 100_000_000,
                pose_valid=np.ones(count, bool), grasp_valid=np.ones(count, bool),
                action_valid=np.ones(count, bool), grasp_state=states,
                T_marker_grasp=poses, position_marker_m=poses[:, :3, 3],
                rotation_matrix=poses[:, :3, :3], quaternion_xyzw=rotations.as_quat(),
                rpy_xyz_rad=rotations.as_euler('xyz'), rotation_6d=six,
                action=np.c_[poses[:, :3, 3], six, states],
                metadata_json=np.asarray(json.dumps(dict(coordinate_frame='desk_marker',
                    controlled_frame='grasp_center_not_flange', position_units='metres',
                    robot_base_or_flange_calibration_applied=False))))


class MarkerActionValidationTests(unittest.TestCase):
    def test_nontrivial_rotation_and_retained_invalid_frame(self):
        data = synthetic_actions()
        data['pose_valid'][1] = data['action_valid'][1] = False
        for key in ('T_marker_grasp', 'position_marker_m', 'rotation_matrix',
                    'quaternion_xyzw', 'rpy_xyz_rad', 'rotation_6d'):
            data[key][1] = np.nan
        data['action'][1, :9] = np.nan
        result = validate_actions(data)
        self.assertEqual(result['frames'], 3)
        self.assertEqual(result['valid_actions'], 2)

    def test_nonfinite_valid_pose_is_rejected(self):
        data = synthetic_actions()
        data['position_marker_m'][1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            validate_actions(data)

    def test_whole_column_rotation_encoding_is_rejected(self):
        data = synthetic_actions()
        data['rotation_6d'] = data['rotation_matrix'][:, :, :2].transpose(0, 2, 1).reshape(-1, 6)
        data['action'][:, 3:9] = data['rotation_6d']
        with self.assertRaises(AssertionError):
            validate_actions(data)

    def test_non_orthogonal_matrix_is_rejected(self):
        data = synthetic_actions()
        data['T_marker_grasp'][1, :3, 0] *= 2
        data['rotation_6d'] = data['T_marker_grasp'][:, :3, :2].reshape(-1, 6)
        data['action'][:, 3:9] = data['rotation_6d']
        with self.assertRaises(AssertionError):
            validate_actions(data)

    def test_false_action_validity_is_rejected(self):
        data = synthetic_actions()
        data['action_valid'][1] = False
        with self.assertRaises(AssertionError):
            validate_actions(data)


if __name__ == '__main__':
    unittest.main()
