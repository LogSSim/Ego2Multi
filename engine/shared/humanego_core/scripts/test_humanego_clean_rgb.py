"""Geometry and pixel-preservation regression checks; no hardware/model downloads."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess.EmbodimentCleanRGB import (CleanRGBConfig, CleanImageEngine,
    flange_transform, render_virtual_gripper)
from preprocess.VisualKpts import VisualKptsEngine
from scipy.spatial.transform import Rotation


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.state = np.r_[np.array([.1,.2,.8]),np.eye(3)[:,:2].reshape(-1),0]
        self.K = np.array([[200.,0,160],[0,200,90],[0,0,1]])
        self.rgb = np.zeros((180,320,3),np.uint8)

    def test_interleaved_rotation_and_transform_order(self):
        R = Rotation.from_euler('xyz',[.2,-.3,.4]).as_matrix()
        self.state[3:9] = R[:,:2].reshape(-1)
        base = np.eye(4)
        base[:3,:3] = Rotation.from_euler('z',.3).as_matrix()
        base[:3,3] = [.02,-.01,.05]
        tool = np.eye(4)
        tool[:3,:3] = Rotation.from_euler('x',.2).as_matrix()
        tool[:3,3] = [0,0,.16]
        _, diag = render_virtual_gripper(self.rgb,self.state,self.K,base,tool)
        expected = np.linalg.inv(base) @ flange_transform(self.state) @ tool
        np.testing.assert_allclose(diag['T_camera_pinch_current'],expected,atol=1e-12)
        np.testing.assert_allclose(flange_transform(self.state)[:3,:3],R,atol=1e-12)

    def test_original_humanego_Y_basis_without_reflection(self):
        cfg = CleanRGBConfig()
        _, diag = render_virtual_gripper(self.rgb,self.state,self.K,np.eye(4),np.eye(4),cfg)
        original = VisualKptsEngine()
        from types import SimpleNamespace
        original.cfg = SimpleNamespace(visualkpts_gripper_width_min=cfg.gripper_closed_m,
            visualkpts_gripper_width_max=cfg.gripper_open_m,
            visualkpts_gripper_finger_len=cfg.gripper_finger_length_m,
            visualkpts_gripper_root_depth=cfg.gripper_root_depth_m)
        segments,_ = original._get_segments_3d_oriented_binary({
            'midpoint_pose_opt_world':flange_transform(self.state).reshape(-1).tolist(),
            'grasp_state':0})
        expected=[]
        for a,b in segments:
            line=np.linspace(a,b,cfg.points_per_segment)
            projected=line@self.K.T
            expected.extend((projected[:,:2]/projected[:,2:]).tolist())
        np.testing.assert_allclose(diag['gripper_uv'],expected,atol=1e-12)

    def test_invalid_state_does_not_render_or_fall_back_to_target(self):
        self.state[0]=np.nan
        out,diag=render_virtual_gripper(self.rgb,self.state,self.K,np.eye(4),np.eye(4))
        np.testing.assert_array_equal(out,self.rgb)
        self.assertFalse(diag['gripper_rendered'])

    def test_pixel_preservation_outside_mask_and_protected_object(self):
        # Exercise the actual composite with an adversarial mock LaMa output.
        class Node:
            def __init__(self,name):self.name=name
        class Inpainter:
            def get_inputs(self):return [Node('image'),Node('mask')]
            def run(self,*_):return [np.zeros((1,3,512,512),np.float32)]
        engine=CleanImageEngine.__new__(CleanImageEngine)
        engine.config=CleanRGBConfig()
        engine.inpainter=Inpainter()
        image=np.full((180,320,3),177,np.uint8)
        mask=np.zeros((180,320),np.uint8);mask[40:80,100:150]=255
        protect=np.zeros_like(mask);protect[50:65,120:135]=255
        result,actual=engine.inpaint(image,mask,protect)
        self.assertEqual(int(actual[55,125]),0)
        np.testing.assert_array_equal(result[protect>0],image[protect>0])
        np.testing.assert_array_equal(result[actual==0],image[actual==0])
        self.assertTrue(np.any(result[actual>0]!=image[actual>0]))


if __name__=='__main__':
    unittest.main()
