"""Geometric regression checks for postprocess labels and stereo depth."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from prepare_postprocessed_act_rgbd import map_actions, check_actions
from stereo_rgbd_utils import project_left_depth_to_right, stereo_depth_pair


class PostprocessRGBDTests(unittest.TestCase):
    def test_baseline_disparity_depends_on_depth(self):
        k = np.array([[20., 0., 10.], [0., 20., 1.], [0., 0., 1.]])
        for z in (.5, 1., 2.):
            depth = np.zeros((3, 21), np.float32)
            depth[1, 14] = z
            right = project_left_depth_to_right(depth,k,k,.1)
            expected_u = round(14 - 20*.1/z)
            self.assertEqual(np.count_nonzero(right),1)
            self.assertEqual(right[1,expected_u],z)

    def test_distinct_intrinsics_zbuffer_and_invalid_depth(self):
        kl = np.array([[10.,0.,4.],[0.,10.,1.],[0.,0.,1.]])
        kr = np.array([[20.,0.,2.],[0.,10.,1.],[0.,0.,1.]])
        depth = np.zeros((3,12),np.float32)
        # These points both map to right pixel 6; nearer depth must win.
        depth[1,7],depth[1,8] = 1.,.5
        depth[0,0]=np.nan
        right=project_left_depth_to_right(depth,kl,kr,.1)
        self.assertEqual(right[1,6],.5)
        self.assertEqual(np.count_nonzero(right),1)

    def test_depth_masks_remove_both_views(self):
        k=np.array([[10.,0.,4.],[0.,10.,1.],[0.,0.,1.]])
        depth=np.ones((3,12),np.float32)
        mask=np.ones_like(depth,dtype=np.uint8)
        left,right=stereo_depth_pair(depth,k,k,.1,output_hw=depth.shape,left_mask=mask,right_mask=mask)
        self.assertFalse(left.any());self.assertFalse(right.any())

    def test_full_pose_tool_conversion_and_invalid_labels(self):
        camera=np.broadcast_to(np.eye(4),(2,4,4)).copy()
        camera[0,:3,:3]=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        camera[:,2,3]=.8
        tool=np.eye(4);tool[0,3]=.1
        base=np.eye(4);base[0,3]=.4
        valid=np.array([True,False]);states=np.array([1,0])
        flange,action=map_actions(camera,states,valid,base,tool)
        check_actions(camera,states,valid,base,tool,flange,action)
        np.testing.assert_allclose(action[0,:3],[.4,-.1,.8],atol=1e-7)
        self.assertEqual(action[0,9],1)
        self.assertTrue(np.isnan(action[1]).all())

    def test_saved_split_rejects_overlap_and_missing_episodes(self):
        import json
        from train_our_data_act_rgb_standard import load_episode_split
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'split.json'
            good=dict(train=['a'],validation=['b'],test=['c'])
            path.write_text(json.dumps(good))
            self.assertEqual(load_episode_split(path,['a','b','c'],[1,1,1]),good)
            for bad in (dict(train=['a'],validation=['a'],test=['c']),
                        dict(train=['a'],validation=['b'],test=['d'])):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):load_episode_split(path,['a','b','c'])


if __name__=='__main__':unittest.main()
