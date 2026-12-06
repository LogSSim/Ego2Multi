"""Frame handedness, equivariance, degeneracy and rotation-only action contract."""
import json
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from review_hawor_gripper_orientation import frames_from_joints, replace_rotation


def hand():
    j=np.zeros((3,21,3))
    j[:,0]=[0,-.1,0];j[:,2]=[-.03,0,0];j[:,5]=[.03,0,0]
    j[:,4]=[-.02,.08,0];j[:,8]=[.02,.08,0]
    return j


class OrientationTest(unittest.TestCase):
    def test_frame_is_rigid_equivariant_and_scale_invariant(self):
        j=hand();r,v,_=frames_from_joints(j,np.ones(3,bool))
        np.testing.assert_allclose(r,np.tile(np.eye(3),(3,1,1)))
        q=Rotation.from_euler('xyz',[.3,-.7,1.2]).as_matrix()
        transformed=(2*j)@q.T+np.array([.1,-.4,.7])
        rr,vv,_=frames_from_joints(transformed,v)
        np.testing.assert_array_equal(vv,v)
        np.testing.assert_allclose(rr,np.tile(q,(3,1,1)),atol=1e-12)

    def test_mirrored_left_hand_still_has_proper_rotation(self):
        j=hand();j[:,:,0]*=-1
        r,v,_=frames_from_joints(j,np.ones(3,bool))
        np.testing.assert_allclose(r[:,0,0],-1)
        np.testing.assert_allclose(r[:,1,1],1)
        np.testing.assert_allclose(r[:,2,2],-1)
        np.testing.assert_allclose(np.linalg.det(r),1)
        self.assertTrue(v.all())

    def test_degenerate_frame_is_invalid_not_filled(self):
        j=hand();j[1,8]=j[1,4]
        r,v,_=frames_from_joints(j,np.ones(3,bool))
        np.testing.assert_array_equal(v,[True,False,True])
        self.assertTrue(np.isnan(r[1]).all())
        np.testing.assert_allclose(r[[0,2]],np.tile(np.eye(3),(2,1,1)))

    def test_changes_only_rotation_and_relevant_validity(self):
        r=np.tile(np.eye(3),(3,1,1));T=np.tile(np.eye(4),(3,1,1))
        xyz=np.arange(9).reshape(3,3)/100;T[:,:3,3]=xyz
        source=dict(T_marker_grasp=T,position_marker_m=xyz.copy(),rotation_matrix=r,
            rotation_6d=r[:,:,:2].reshape(3,6),action=np.c_[xyz,r[:,:,:2].reshape(3,6),[0,1,1]],
            pose_valid=np.ones(3,bool),action_valid=np.ones(3,bool),grasp_state=np.array([0,1,1]),
            frame_index=np.arange(3),time_s=np.arange(3)/10,metadata_json=np.asarray('{}'))
        q=Rotation.from_euler('xyz',[[.2,0,0],[.3,.1,0],[.2,.1,.3]]).as_matrix()
        original={k:v.copy() for k,v in source.items()}
        out=replace_rotation(source,q,np.ones(3,bool),'test')
        for key in source:np.testing.assert_array_equal(source[key],original[key])
        for key in ['position_marker_m','grasp_state','frame_index','time_s']:
            np.testing.assert_array_equal(out[key],source[key])
        np.testing.assert_array_equal(out['action'][:,[0,1,2,9]],source['action'][:,[0,1,2,9]])
        np.testing.assert_allclose(out['action'][:,3:9].reshape(3,3,2),q[:,:,:2])
        np.testing.assert_allclose(Rotation.from_quat(out['quaternion_xyzw']).as_matrix(),q,atol=1e-12)
        self.assertFalse(json.loads(str(out['metadata_json']))['original_rotation_preserved'])

    def test_no_observed_orientation_preserves_invalid_sequence(self):
        xyz=np.ones((3,3));rot=np.tile(np.eye(3),(3,1,1));pose=np.tile(np.eye(4),(3,1,1))
        pose[:,:3,3]=xyz
        source=dict(T_marker_grasp=pose,position_marker_m=xyz,rotation_matrix=rot,
            rotation_6d=rot[:,:,:2].reshape(3,6),action=np.c_[xyz,rot[:,:,:2].reshape(3,6),[0,1,1]],
            pose_valid=np.ones(3,bool),action_valid=np.ones(3,bool),grasp_state=np.array([0,1,1]),
            metadata_json=np.asarray('{}'))
        result=replace_rotation(source,np.full((3,3,3),np.nan),np.zeros(3,bool),'missing')
        self.assertFalse(result['action_valid'].any())
        self.assertFalse(result['pose_valid'].any())
        self.assertTrue(np.isnan(result['rotation_matrix']).all())
        self.assertTrue(np.isnan(result['quaternion_xyzw']).all())
        np.testing.assert_array_equal(result['position_marker_m'],xyz)
        np.testing.assert_array_equal(result['grasp_state'],source['grasp_state'])


if __name__=='__main__':unittest.main()
