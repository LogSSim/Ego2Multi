"""Checks for transform direction, depth sampling and offline-observation disclosure."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from extract_lemon_head_depth import resize_depth
from prepare_lemon_close090_act_rgbd import VERSION, encode_camera
from train_our_data_act_rgb_standard import RGBEpisodeDataset, read_rgb_episode
from train_our_data_act import normalization


class LemonRGBDTests(unittest.TestCase):
    def test_camera_pose_is_inverse_with_interleaved_rotation_columns(self):
        matrix=np.eye(4)[None].copy()
        matrix[0,:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
        matrix[0,:3,3]=[1,2,3]
        state,transform=encode_camera(matrix)
        np.testing.assert_array_equal(state[0],[-2,1,-3,0,1,-1,0,0,0])
        np.testing.assert_allclose(transform@matrix,np.eye(4)[None],atol=1e-12)

    def test_invalid_camera_rows_remain_invalid(self):
        matrix=np.tile(np.eye(4),(2,1,1));matrix[1]=np.nan
        state,_=encode_camera(matrix)
        self.assertTrue(np.isfinite(state[0]).all());self.assertTrue(np.isnan(state[1]).all())

    def test_depth_nearest_sampling_keeps_holes_and_does_not_average(self):
        depth=np.array([[1,np.nan,2,3],[9,9,9,9],[0,2,5,.05],[9,9,9,9]],np.float32)
        np.testing.assert_array_equal(resize_depth(depth,(2,2)),[[1,2],[0,0]])

    def test_offline_proxies_require_explicit_opt_in_and_windows_use_only_current_state(self):
        n=12
        pose=np.tile(np.array([.1,.2,.3,1,0,0,1,0,0,0],np.float32),(n,1))
        camera=np.tile(np.array([.4,.5,.6,1,0,0,1,0,0],np.float32),(n,1))
        description=dict(target_version=VERSION,current_state_causal=False,state_uses_future_frames=True,
                         observation_timing='same_frame',offline_observation_reason='Temporally regularized demo fit')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'episode_test.npz'
            np.savez_compressed(path,rgb=np.zeros((n,2,3,3),np.uint8),depth=np.ones((n,2,3),np.float32),
                state_action10=pose,target_action10=pose,camera_state9=camera,frame_index=np.arange(n),
                time_s=np.arange(n)/15,valid=np.ones(n,bool),metadata_json=np.asarray(json.dumps(description)))
            with self.assertRaisesRegex(ValueError,'causal observations'):
                read_rgb_episode(path,[2,3],VERSION,True)
            loaded=read_rgb_episode(path,[2,3],VERSION,True,allow_offline_observations=True)
            stats=normalization([loaded]);config=dict(use_depth=True,horizon=8,sample_stride=1,max_delta_time_s=.1)
            dataset=RGBEpisodeDataset([loaded],config,stats);before=dataset[0]
            loaded['camera_state9'][1:,:3]+=100;loaded['rgb'][1:]=255
            loaded['state_action10'][1:,:3]-=100;after=dataset[0]
            np.testing.assert_array_equal(before['state'],after['state'])
            np.testing.assert_array_equal(before['rgb'],after['rgb'])
            self.assertEqual(before['state'].shape,(19,))


if __name__=='__main__':unittest.main()
