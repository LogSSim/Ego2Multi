import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from ict_head_6d_data import build_head_ict, HeadICTDataset
from ict_6d_data import poses_from_actions


class HeadContractTests(unittest.TestCase):
    def setUp(self):
        self.grasp = np.eye(4);self.grasp[:3, 3] = [.1, .2, .3]
        self.camera = np.eye(4);self.camera[:3, 3] = [.3, .1, -.4]
        self.objects = np.stack([np.eye(4),np.eye(4)])
        self.objects[:, :3, 3] = [[.1, .1, .1], [.15, .1, 0]]
        self.mean,self.std = np.array([.1,.2,.1]),np.array([.2,.3,.4])

    def test_current_camera_and_full_relation_are_encoded(self):
        token,mask = build_head_ict(self.grasp,self.camera,self.objects,[True,True],1.,self.mean,self.std)
        self.assertEqual(token.shape,(8,20));self.assertTrue(mask[:4].all());self.assertEqual(token[3,0],5.)
        expected = np.linalg.inv(self.camera)@self.grasp
        np.testing.assert_allclose(token[3,10:13]*self.std+self.mean,expected[:3,3],atol=2e-7)
        np.testing.assert_allclose(token[3,13:19],expected[:3,:2].reshape(6),atol=2e-7)

    def test_relative_camera_geometry_is_frame_covariant(self):
        first,_ = build_head_ict(self.grasp,self.camera,self.objects,[True,True],0.,self.mean,self.std)
        T=np.eye(4);T[:3,:3]=Rotation.from_rotvec([.3,-.4,.1]).as_matrix();T[:3,3]=[.5,.2,-.1]
        changed,_ = build_head_ict(T@self.grasp,T@self.camera,T@self.objects,[True,True],0.,self.mean,self.std)
        np.testing.assert_allclose(first[:4,10:19],changed[:4,10:19],atol=3e-6)

    def test_missing_objects_keep_current_camera_and_gripper(self):
        token,mask = build_head_ict(self.grasp,self.camera,self.objects,[False,False],0.,self.mean,self.std)
        self.assertEqual(mask.tolist(),[True,False,False,True,False,False,False,False])
        np.testing.assert_array_equal(token[1:3],0.)


if __name__=='__main__':
    unittest.main()
