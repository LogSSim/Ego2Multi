"""Personal anatomy must be immutable during motion and validation must be isolated."""
from copy import deepcopy
import unittest
import numpy as np
import torch
from smplx.lbs import batch_rodrigues

from fit_nn_v4_depth_kinematics import mano_model
from fit_skill_marker_personal_mano import fit,rest_profile,calibration_rows,INTERNAL_SEGMENTS
from test_skill_marker_pilot import fixture
from optimize_skill_marker_pilot import PARENTS,CHILDREN,projection


def example(model):
    d,_=fixture();n=len(d['times']);beta=np.zeros(10,np.float32)
    root=torch.eye(3).reshape(1,1,3,3).repeat(n,1,1,1)
    angles=torch.zeros(n,15,3);angles[:,13,2]=torch.linspace(0,.7,n)
    pose=batch_rodrigues(angles.reshape(-1,3)).reshape(n,15,3,3)
    with torch.no_grad():
        out=model(global_orient=root,hand_pose=pose,betas=torch.zeros(n,10),pose2rot=False)
        j=(out.joints-out.joints[:,:1]).numpy()*[-1,1,1]+d['original'][:,:1]
    d['original']=j;d['fit']['keypoints_camera_m_standard21']=j.copy()
    d['mano_pose']=pose.numpy();d['mano_root']=root.numpy();d['mano_beta']=np.zeros((n,10))
    s=d['stereo'];s['stereo_points_camera_m']=j.copy();s['left_uv']=projection(j,s['camera_matrix_left'])
    s['right_uv']=projection(j,s['camera_matrix_right'],float(s['stereo_baseline_m']))
    s['patch_zncc']=np.ones((n,21))
    profile=dict(mano_betas=beta,metric_scale=1.,**rest_profile(model,beta,1.,'cpu'))
    return d,profile


class PersonalMANOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);cls.model=mano_model('cpu')
        for p in cls.model.parameters():p.requires_grad_(False)

    def test_pose_fit_preserves_personal_shape_and_internal_bones(self):
        d,profile=example(self.model)
        result,after,_=fit(self.model,[d],{d['name']:np.arange(len(d['times']))},profile,3,'cpu')
        np.testing.assert_array_equal(after['mano_betas'],profile['mano_betas'])
        self.assertEqual(after['metric_scale'],profile['metric_scale'])
        j=result[d['name']]['joints'];lengths=np.linalg.norm(j[:,CHILDREN]-j[:,PARENTS],axis=-1)
        expected=np.broadcast_to(profile['bone_lengths_m'],lengths.shape)
        np.testing.assert_allclose(lengths[:,INTERNAL_SEGMENTS],expected[:,INTERNAL_SEGMENTS],atol=2e-7,rtol=0)

    def test_hidden_landmarks_and_old_fit_do_not_enter_validation(self):
        d,profile=example(self.model);other=deepcopy(d);hidden=np.arange(len(d['times']))%5==2
        other['fit']['keypoints_camera_m_standard21']+=.5
        other['stereo']['left_uv'][hidden]+=1000;other['stereo']['right_uv'][hidden]-=1000
        other['stereo']['stereo_points_camera_m'][hidden]+=1
        rows={d['name']:np.arange(len(d['times']))}
        a,_,_=fit(self.model,[d],rows,profile,3,'cpu',holdout=True)
        b,_,_=fit(self.model,[other],rows,profile,3,'cpu',holdout=True)
        np.testing.assert_array_equal(a[d['name']]['joints'],b[d['name']]['joints'])

    def test_calibration_excludes_grip_and_unreliable_thumb(self):
        d,_=example(self.model)
        # Set a clearly open calibration pose independently of estimator outputs.
        d['original'][:,4]=d['original'][:,0]+[.15,0,0]
        d['original'][:,8]=d['original'][:,0]+[-.15,0,0]
        d['normal']['grasp_state'][2]=1
        d['stereo']['stereo_valid'][4,3]=False
        rows=calibration_rows(d)
        self.assertTrue(len(rows)>0);self.assertNotIn(2,rows);self.assertNotIn(4,rows)


if __name__=='__main__':unittest.main()
