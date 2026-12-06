"""Physical stereo-baseline and marker-rendering invariants."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lemon_multiview_data import camera_poses, invert_poses, save_archive
from preprocess.EmbodimentCleanRGB import render_virtual_gripper
from stereo_rgbd_utils import stereo_depth_pair
from prepare_lemon_multiview import fatal_cuda_error


class GeometryTests(unittest.TestCase):
    def test_poisoned_cuda_context_requires_new_process(self):
        self.assertTrue(fatal_cuda_error(RuntimeError('CUDA error: an illegal memory access was encountered')))
        self.assertTrue(fatal_cuda_error(RuntimeError('CUDA failure 700: illegal memory access')))
        self.assertFalse(fatal_cuda_error(ValueError('Source SHA256 mismatch')))
        self.assertFalse(fatal_cuda_error(RuntimeError('CUDA out of memory')))

    def test_right_camera_centre_and_point_coordinates(self):
        marker_left = np.eye(4)
        marker_left[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        marker_left[:3, 3] = [.2, -.3, .4]
        poses, state = camera_poses(invert_poses(marker_left)[None], .063)
        np.testing.assert_allclose(poses[0, 1, :3, 3], [.2, -.237, .4], atol=1e-12)
        point = np.array([.4, .1, 1.2, 1.])
        left = np.linalg.inv(poses[0, 0]) @ point
        right = np.linalg.inv(poses[0, 1]) @ point
        np.testing.assert_allclose(right[:3], left[:3] - [.063, 0, 0], atol=1e-12)
        np.testing.assert_allclose(state[0, 9:12], poses[0, 1, :3, 3], atol=1e-7)
        np.testing.assert_array_equal(state[0, 12:], poses[0, 1, :3, :2].reshape(6))

    def test_missing_marker_stays_invalid(self):
        source = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
        source[1] = np.nan
        poses, encoding = camera_poses(source, .063)
        self.assertTrue(np.isfinite(encoding[0]).all())
        self.assertFalse(np.isfinite(encoding[1]).all())
        self.assertFalse(np.isfinite(poses[1]).all())

    def test_marker_grasp_render_equals_camera_grasp_render(self):
        rgb = np.zeros((180, 320, 3), np.uint8)
        k = np.array([[180., 0, 160], [0, 180., 90], [0, 0, 1]])
        marker_camera = np.eye(4)
        marker_camera[:3, 3] = [.25, .125, .5]
        marker_state = np.r_[.375, .25, 1.5, np.eye(3)[:, :2].reshape(6), 0.]
        camera_state = marker_state.copy()
        camera_state[:3] -= marker_camera[:3, 3]
        a, da = render_virtual_gripper(rgb, marker_state, k, marker_camera, np.eye(4))
        b, db = render_virtual_gripper(rgb, camera_state, k, np.eye(4), np.eye(4))
        self.assertTrue(da['gripper_rendered'] and db['gripper_rendered'])
        np.testing.assert_array_equal(a, b)

    def test_stereo_depth_is_not_left_depth_copy(self):
        z = np.zeros((4, 12), np.float32)
        z[1, 8] = 1.
        k = np.array([[10., 0, 6], [0, 10., 2], [0, 0, 1]])
        left, right = stereo_depth_pair(z, k, k, .2, output_hw=z.shape)
        self.assertEqual(left[1, 8], 1.)
        self.assertEqual(right[1, 6], 1.)
        self.assertEqual(right[1, 8], 0.)

    def test_npz_roundtrip_preserves_nan_bits_and_int64_times(self):
        arrays = dict(time=np.array([1794280664726626421], np.int64),
                      pose=np.array([np.nan, .90], np.float64),
                      metadata_json=np.asarray(json.dumps({'right_depth_is_derived': True})))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'sample.npz'
            self.assertEqual(len(save_archive(p, arrays)), 64)
            with np.load(p, allow_pickle=False) as z:
                for key, value in arrays.items():
                    self.assertEqual(z[key].tobytes(), value.tobytes())


if __name__ == '__main__':
    unittest.main()
