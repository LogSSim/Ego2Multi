#!/usr/bin/env python3
"""Absolute policy checks supplementing dataset/label regression coverage."""
from __future__ import annotations

import inspect
import unittest

import numpy as np

from act_rgb_absolute_policy import (ACTRGBAbsolutePolicy, decode_absolute_actions,
                                    normalize_absolute_actions, rotation6_to_matrix)


class AbsolutePolicyTests(unittest.TestCase):
    def test_rejects_relative_actions_depth_and_camera19_before_loading_vendor(self):
        for config in (dict(action_encoding='current_flange_relative_delta'),
                       dict(action_encoding='delta'),dict(delta_decode='p_current+delta'),
                       dict(delta_translation_frame='robot_base'),
                       dict(delta_rotation_definition='R_current.T@R_future'),
                       dict(output_reference_frame='camera'),dict(state_dim=19),
                       dict(use_camera_extrinsics=True),dict(use_depth=True)):
            with self.subTest(config=config),self.assertRaises(ValueError):
                ACTRGBAbsolutePolicy(config,pretrained=False)

    def test_runtime_decode_signature_excludes_current_pose_and_denormalizes_only_XYZ(self):
        self.assertEqual(list(inspect.signature(ACTRGBAbsolutePolicy.decode_actions).parameters),
                         ['raw_actions','stats'])
        stats=dict(pos_mean=[.3,-.4,.7],pos_std=[.1,.2,.3])
        future=np.array([[.4,.5,.6,1,0,0,1,0,0,.2],
                         [.1,.2,.3,0,-1,1,0,0,0,.9]],np.float32)
        encoded=normalize_absolute_actions(future,stats)
        np.testing.assert_array_equal(encoded[:,3:],future[:,3:])
        np.testing.assert_allclose(decode_absolute_actions(encoded,stats),future,atol=5e-8)
        np.testing.assert_allclose(ACTRGBAbsolutePolicy.decode_actions(encoded,stats),future,atol=5e-8)

    def test_direct_rotation_projection_handles_zero_collinear_and_extreme_values(self):
        values=np.array([[0,0,0,0,0,0],[1,1,0,0,0,0],
                         [1e300,1e300,-1e300,-1e300,1e300,1e300]],np.float64)
        matrices=rotation6_to_matrix(values)
        np.testing.assert_allclose(matrices.swapaxes(-1,-2)@matrices,
                                   np.broadcast_to(np.eye(3),(3,3,3)),atol=1e-14)
        np.testing.assert_allclose(np.linalg.det(matrices),1.,atol=1e-14)
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            rotation6_to_matrix(np.full((1,6),np.nan))


if __name__=='__main__':
    unittest.main(verbosity=2)
