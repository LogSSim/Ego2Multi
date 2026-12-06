"""Geometric and data-isolation tests for the pilot, independent of its dataset."""
from copy import deepcopy
import unittest
import numpy as np

from optimize_skill_marker_pilot import (
    BASES, CHILDREN, PARENTS, action_data, optimize, palm_frames, projection,
)
from build_skill_marker_pilot import gripper_segments


def fixture():
    n = 12
    offsets = np.array([[.028,.018,-.012],[.035,.073,0],[.012,.081,.003],[-.011,.077,0],[-.028,.068,-.002]])
    lengths = np.tile([.031,.023,.022], 5)
    joints = np.zeros((n,21,3),np.float32)
    joints[:,0] = np.c_[.01*np.sin(np.arange(n)*.15),np.zeros(n),np.full(n,.7)]
    for f,b in enumerate(BASES):
        joints[:,b] = joints[:,0]+offsets[f]
        for k in range(3):
            direction = np.array([.1,.95,-.2]) if f else np.array([.75,.6,-.15])
            joints[:,b+k+1] = joints[:,b+k]+lengths[f*3+k]*direction/np.linalg.norm(direction)
    R = palm_frames(joints)
    local = np.einsum('nji,nkj->nki', R, joints-joints[:,:1])
    cal = dict(bone_lengths_m=lengths, palm_base_offsets_m=local[0,BASES])
    K = np.array([[700,0,640],[0,700,360],[0,0,1]],float)
    stereo = dict(left_uv=projection(joints,K),right_uv=projection(joints,K,.06),
        left_valid=np.ones((n,21),bool),stereo_valid=np.ones((n,21),bool),
        left_scores=np.ones((n,21)),right_scores=np.ones((n,21)),sigma_z_m=np.full((n,21),.01),
        stereo_points_camera_m=joints.copy(),camera_matrix_left=K,camera_matrix_right=K,stereo_baseline_m=np.array(.06))
    T = np.broadcast_to(np.eye(4),(n,4,4)).copy();T[:,:3,3]=[.1,.2,.7]
    fit = dict(keypoints_camera_m_standard21=joints.copy(),frame_index=np.arange(n),
               zed_image_timestamp_ns=np.arange(n,dtype=np.int64)*66666667)
    d = dict(name='synthetic',role='head',episode='synthetic',times=np.arange(n)/15.,original=joints,
        rotation0=R,fit=fit,stereo=stereo,normal=dict(grasp_state=np.zeros(n,np.int8)),
        geometry=dict(head_marker_valid=np.ones(n,bool),T_head_marker=T))
    return d,cal


class PilotTests(unittest.TestCase):
    def test_hidden_observations_and_cached_fit_cannot_leak_into_validation(self):
        a,cal=fixture();b=deepcopy(a);hidden=np.arange(len(a['times']))%5==2
        b['fit']['keypoints_camera_m_standard21'] += np.array([.2,-.1,.5])
        b['stereo']['left_uv'][hidden] += 300
        b['stereo']['right_uv'][hidden] -= 300
        b['stereo']['stereo_points_camera_m'][hidden] += 1
        x,_,_=optimize([a],cal,4,'cpu',holdout=True)
        y,_,_=optimize([b],cal,4,'cpu',holdout=True)
        np.testing.assert_array_equal(x['synthetic'],y['synthetic'])

    def test_fixed_bones_survive_pose_optimization(self):
        d,cal=fixture();d['stereo']['left_uv'][:,4,1]+=10
        x,_,_=optimize([d],cal,4,'cpu')
        measured=np.linalg.norm(x['synthetic'][:,CHILDREN]-x['synthetic'][:,PARENTS],axis=-1)
        np.testing.assert_allclose(measured,np.broadcast_to(cal['bone_lengths_m'],measured.shape),atol=1e-7,rtol=0)

    def test_marker_gap_is_not_filled_and_normal_center_uses_same_skeleton(self):
        d,cal=fixture();d['geometry']['head_marker_valid'][5]=False
        p,_,_=action_data(d,d['original'],cal)
        self.assertFalse(p['action_valid'][5]);self.assertTrue(np.isnan(p['T_marker_grasp'][5]).all())
        valid=p['pose_valid']
        np.testing.assert_allclose(p['position_marker_m'][valid],p['keypoints_marker_m_standard21'][valid][:,[4,8]].mean(1),atol=1e-7)
        np.testing.assert_allclose(p['aperture_m'],np.linalg.norm(d['original'][:,4]-d['original'][:,8],axis=-1))
        self.assertEqual(p['quality_weight'][5],0)

    def test_3d_virtual_gripper_and_rgb_renderer_use_identical_geometry(self):
        from preprocess.EmbodimentCleanRGB import CleanRGBConfig,render_virtual_gripper
        cfg=CleanRGBConfig();T=np.eye(4);T[:3,3]=[0,.05,.8];K=np.array([[180,0,160],[0,180,90],[0,0,1.]])
        action=np.r_[T[:3,3],T[:3,:2].reshape(6),0]
        segments=gripper_segments(T,0,True,cfg)
        points=np.concatenate([np.linspace(a,b,cfg.points_per_segment) for a,b in segments])
        _,diagnostic=render_virtual_gripper(np.zeros((180,320,3),np.uint8),action,K,np.eye(4),np.eye(4),cfg)
        np.testing.assert_allclose(diagnostic['gripper_uv'],projection(points,K),atol=1e-10)


if __name__=='__main__':
    unittest.main()
