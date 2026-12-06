import unittest
import numpy as np

from skill_marker_pointcloud import cloud_values,verify_cloud,gripper_segments


class MeasuredCloudTests(unittest.TestCase):
    def setUp(self):
        self.depth=np.array([[1.,np.nan,.1,3.],[.8,.9,1.1,1.2],[1.,1.,1.,1.],[1.,1.,1.,1.]],np.float32)
        self.rgb=np.arange(4*4*3,dtype=np.uint8).reshape(4,4,3)
        self.K=np.array([[4.,0,1.5],[0,5.,1.5],[0,0,1.]])
        self.T=np.array([[0.,-1,0,.2],[1.,0,0,-.3],[0,0,1,.1],[0,0,0,1]])
        self.mask=np.array([[0,1],[1,0]],np.uint8)
        self.skeleton=np.full((21,3),np.nan)

    def test_marker_transform_native_rgb_and_same_frame_mask(self):
        original_depth=self.depth.copy();original_rgb=self.rgb.copy()
        points,colors,pixels,local,hidden=cloud_values(self.depth,self.rgb,self.K,self.skeleton,self.T,True,self.mask,100,100)
        rows,columns=pixels.T
        camera=np.c_[(columns-1.5)*self.depth[rows,columns]/4.,(rows-1.5)*self.depth[rows,columns]/5.,self.depth[rows,columns]]
        recovered=points@self.T[:3,:3].T+self.T[:3,3]
        np.testing.assert_allclose(recovered,camera,atol=1e-7)
        np.testing.assert_array_equal(colors,self.rgb[rows,columns])
        np.testing.assert_array_equal(hidden,self.mask[rows//2,columns//2])
        self.assertEqual(len(points),13)
        verify_cloud(points,colors,pixels,hidden,self.depth,self.rgb,self.K,self.T,True,self.mask)
        np.testing.assert_array_equal(self.depth,original_depth)
        np.testing.assert_array_equal(self.rgb,original_rgb)

    def test_missing_marker_keeps_camera_frame_points(self):
        points,colors,pixels,_,hidden=cloud_values(self.depth,self.rgb,self.K,self.skeleton,np.full((4,4),np.nan),False,self.mask,100,100)
        rows,columns=pixels.T
        np.testing.assert_array_equal(points[:,2],self.depth[rows,columns])
        verify_cloud(points,colors,pixels,hidden,self.depth,self.rgb,self.K,self.T,False,self.mask)

    def test_validation_rejects_wrong_frame_color(self):
        points,colors,pixels,_,hidden=cloud_values(self.depth,self.rgb,self.K,self.skeleton,self.T,True,self.mask,100,100)
        colors[0,0]^=1
        with self.assertRaises(AssertionError):verify_cloud(points,colors,pixels,hidden,self.depth,self.rgb,self.K,self.T,True,self.mask)

    def test_gripper_uses_selected_pose_and_saved_dimensions(self):
        config=dict(gripper_open_m=.06,gripper_closed_m=.01,gripper_finger_length_m=.09,gripper_root_depth_m=.07)
        segments=gripper_segments(self.T,0,True,config)
        # Tip separation in the world must preserve the configured opening.
        self.assertAlmostEqual(np.linalg.norm(segments[2,1]-segments[3,1]),.06)
        np.testing.assert_allclose((segments[2,1]+segments[3,1])/2,self.T[:3,3])
        closed=gripper_segments(self.T,1,True,config)
        self.assertAlmostEqual(np.linalg.norm(closed[2,1]-closed[3,1]),.01)
        self.assertIsNone(gripper_segments(self.T,0,False,config))


if __name__=='__main__':unittest.main()
