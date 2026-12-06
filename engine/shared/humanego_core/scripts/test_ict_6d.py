"""Geometry and policy contract checks for the single-left full-SE(3) ICT run."""
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ict_6d_data import build_ict, poses_from_actions, train_statistics
from ict_6d_policy import make_policy
from prepare_ict_object_6d import (CausalObjectOrientations, angle_deg,
                                   plane_rotation, register_surface)
from training.FlowMatchingDataloader import FlowMatchingDataloader


def pose(xyz, rvec):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(rvec).as_matrix()
    out[:3, 3] = xyz
    return out


class ICT6DTests(unittest.TestCase):
    def setUp(self):
        self.mean = np.array([.3, -.2, .1])
        self.std = np.array([.2, .1, .3])
        self.hand = pose([.3, .2, .1], [.2, -.3, .1])
        self.objects = np.stack([pose([.5, -.1, .1], [.1, .2, .4]),
                                  pose([.4, .1, -.02], [.15, -.1, .6])])

    def test_matches_official_full_pose_builder(self):
        official = FlowMatchingDataloader.__new__(FlowMatchingDataloader)
        official.pos_mean, official.pos_std = self.mean, self.std
        official.single_hand, official.single_hand_side = True, 'left'
        official.ict_dim, official.max_ict = 20, 8
        official.hand_entity_key, official.use_object_tokens = 'hands', True
        d = dict(metadata=dict(anchor_key='ring'), entities=dict(
            hands=dict(left=dict(T_hand_to_world=self.hand.tolist(), grasp=1.)),
            objects=dict(lemon=dict(T_obj_to_world=self.objects[0].tolist()),
                         ring=dict(T_obj_to_world=self.objects[1].tolist()))))
        expected, _, expected_mask = official._build_ict(d, np.eye(4))
        actual, actual_mask = build_ict(self.hand, self.objects, [True, True], 1., self.mean, self.std)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
        np.testing.assert_array_equal(actual_mask, expected_mask)

    def test_full_relative_pose_invariant_to_global_frame_change(self):
        original, _ = build_ict(self.hand, self.objects, [True, True], 0., self.mean, self.std)
        global_change = pose([.8, -.2, .3], [.3, -.5, .7])
        changed, _ = build_ict(global_change@self.hand, global_change@self.objects,
                               [True, True], 0., self.mean, self.std)
        np.testing.assert_allclose(changed[:3, 10:19], original[:3, 10:19], atol=2e-6)

    def test_object_rotation_changes_both_pose_and_relation_channels(self):
        original, _ = build_ict(self.hand, self.objects, [True, True], 0., self.mean, self.std)
        objects = self.objects.copy()
        objects[0, :3, :3] = Rotation.from_rotvec([.4, -.3, .2]).as_matrix()@objects[0, :3, :3]
        changed, _ = build_ict(self.hand, objects, [True, True], 0., self.mean, self.std)
        self.assertGreater(np.linalg.norm(changed[2, 4:10]-original[2, 4:10]), .1)
        self.assertGreater(np.linalg.norm(changed[2, 13:19]-original[2, 13:19]), .1)

    def test_missing_object_is_whole_masked_not_identity_pose(self):
        tokens, mask = build_ict(self.hand, self.objects, [False, True], 0., self.mean, self.std)
        self.assertEqual(mask.tolist(), [True, True, False, False, False, False, False, False])
        np.testing.assert_array_equal(tokens[2], 0.)

    def test_rotation_codec_preserves_interleaved_columns(self):
        action = np.r_[self.hand[:3, 3], self.hand[:3, :2].reshape(6), 1.][None]
        np.testing.assert_allclose(poses_from_actions(action)[0], self.hand, atol=2e-7)

    def test_plane_uses_depth_normal_and_rejects_foreground(self):
        rng = np.random.default_rng(1)
        xy = rng.uniform(-.1, .1, (650, 2))
        normal = np.array([.12, .60, -.79]); normal /= np.linalg.norm(normal)
        z = (.65*normal[2]-xy@normal[:2])/normal[2]
        points = np.c_[xy, z]+rng.normal(0, .0003, (650, 3))
        points[:150, 2] -= .06
        marker_z = Rotation.from_rotvec([.25, 0, 0]).apply(normal)
        measured, info = plane_rotation(points, marker_z, np.array([1., 0, 0]))
        self.assertLess(np.degrees(np.arccos(np.clip(measured[:, 2]@normal, -1, 1))), .5)
        self.assertGreater(info['marker_normal_difference_deg'], 10.)
        self.assertFalse(info['axial_yaw_observable'])

    def test_icp_recovers_known_rigid_transform(self):
        rng = np.random.default_rng(4)
        points = rng.normal(size=(650, 3))*[.035, .015, .008]+[0, 0, .6]
        expected = pose([.004, -.002, .003], [.035, -.02, .015])
        current = points@expected[:3, :3].T+expected[:3, 3]
        rotation, translation, _ = register_surface(points, current)
        self.assertLess(angle_deg(rotation@expected[:3, :3].T), .15)
        np.testing.assert_allclose(translation, expected[:3, 3], atol=.0005)

    def test_estimation_prefix_is_independent_of_future_frames(self):
        rng = np.random.default_rng(8)
        points = rng.normal(size=(650, 3))*[.03, .014, .004]+[0, 0, .65]
        frames = [points@Rotation.from_rotvec([0, 0, .01*i]).as_matrix().T for i in range(6)]
        def run(values):
            tracker = CausalObjectOrientations()
            return [tracker.lemon(p)[0] for p in values]
        np.testing.assert_allclose(run(frames)[:3], run(frames[:3]), atol=1e-12)

    def test_missing_anchor_disables_bias_per_example(self):
        model = make_policy(dict(horizon=8, max_ict=8, image_size=[240, 320]))
        bias = model._generate_spatial_bias(torch.tensor([[float('nan'), float('nan')], [.4, .5]]), 8, 300)
        self.assertTrue(torch.isfinite(bias).all())
        self.assertEqual(float(bias[:8].abs().max()), 0.)
        self.assertGreater(float(bias[8:].abs().max()), 0.)


if __name__ == '__main__':
    unittest.main()
