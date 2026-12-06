import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from humanego_head_1118_data import Head1118Dataset, official, reference_transform, strict_starts, split_episodes, training_statistics


class Head1118Tests(unittest.TestCase):
    def test_split_is_recording_level_49_1(self):
        names=[f'episode_{i:02d}' for i in range(50)]
        split=split_episodes(names,names[17])
        self.assertEqual([len(split[k]) for k in ['train','validation']],[49,1])
        self.assertFalse(set(split['train'])&set(split['validation']))
        self.assertEqual(sorted(sum(split.values(),[])),names)

    def test_windows_never_cross_missing_frames_timestamps_or_ids(self):
        valid=np.ones(12,bool);ids=np.arange(12);times=np.arange(12,dtype=np.int64)*66666667
        np.testing.assert_array_equal(np.flatnonzero(strict_starts(valid,ids,times,2)),np.arange(10))
        valid[3]=False;ids[8:]+=1;times[6:]+=200000000
        np.testing.assert_array_equal(np.flatnonzero(strict_starts(valid,ids,times,2)),[0,8,9])

    def test_reference_changes_full_se3_and_round_trips(self):
        camera=np.eye(4);camera[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];camera[:3,3]=[.2,-.1,.3]
        grasp=np.eye(4);grasp[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]];grasp[:3,3]=[.4,.3,1.]
        np.testing.assert_array_equal(reference_transform(camera,'head_marker_ICT')@grasp,grasp)
        in_camera=reference_transform(camera,'head_obj_ICT')@grasp
        np.testing.assert_allclose(camera@in_camera,grasp,atol=1e-12)
        self.assertFalse(np.allclose(in_camera[:3,:3],grasp[:3,:3]))

    def test_official_loader_left_rgb_tokens_and_snapshot_camera_targets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);all_data=root/'preprocess/all_data'
            base_camera=np.eye(4);base_camera[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];base_camera[:3,3]=[.2,-.1,0]
            ring=np.eye(4);ring[:3,3]=[.1,.2,1.]
            K=np.array([[30,0,20],[0,30,15],[0,0,1.]])
            poses=[]
            for row in range(5):
                frame=all_data/f'{row:05d}';frame.mkdir(parents=True)
                image=frame/'rgb_WoArm_WArmObjKpts.png'
                rgb=np.full((60,80,3),[37,81,145],np.uint8);cv2.imwrite(str(image),rgb[:,:,::-1])
                pose=np.eye(4);pose[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]];pose[:3,3]=[.1+.01*row,.1,1.]
                poses.append(pose);camera=base_camera.copy();camera[0,3]+=.03*row
                d=dict(metadata=dict(idx=row,w=80,h=60,k=K.tolist(),c2w=camera.tolist(),anchor_key='obj1',
                     world_transforms=dict(cam0=camera.tolist(),virtual_static_anchor=np.eye(4).tolist()),
                     complete_valid_future_steps=2 if row<3 else 0),
                     entities=dict(hands=dict(left=dict(T_hand_to_world=pose.tolist(),grasp=row%2)),
                                   objects=dict(obj1=dict(T_obj_to_world=ring.tolist()))),
                     obs=dict(rgb_path=str(image),rgb_WoArm_WArmObjKpts_path=str(image)))
                (frame/'training_data.json').write_text(json.dumps(d))
            kwargs=dict(sessions=[official.MPSSessions(str(root))],image_size=(60,80),pred_horizon=2,
                single_hand=True,single_hand_side='left',enable_augmentation=False,use_pcd_features=False,
                use_aux_obj_dynamics=False,use_aux_visual_foresight=False,use_aux_temporal_contrastive=False,
                use_legacy_image_loading=True)
            marker=Head1118Dataset(frame_mode='anchor_frame',**kwargs)
            camera=Head1118Dataset(frame_mode='camera_frame',**kwargs)
            self.assertEqual(len(marker),3)
            a,b=marker[0],camera[0]
            np.testing.assert_allclose(a['x_rgb'][:,0,0].numpy(),[37/255,81/255,145/255],atol=1e-7)
            self.assertEqual(a['x_ict'][0,0].item(),1.)
            for j in range(2):
                expected=reference_transform(base_camera,'head_obj_ICT')@poses[j+1]
                np.testing.assert_allclose(a['y_action'][j,:3],poses[j+1][:3,3],atol=1e-7)
                np.testing.assert_allclose(b['y_action'][j,:3],expected[:3,3],atol=1e-7)
                np.testing.assert_allclose(b['y_action'][j,3:9],expected[:3,:2].reshape(6),atol=1e-6)
                self.assertEqual(a['y_action'][j,9],b['y_action'][j,9])
            # Object-to-hand relation is intrinsic to ICT, independent of chosen global reference.
            np.testing.assert_allclose(a['x_ict'][1,10:19],b['x_ict'][1,10:19],atol=1e-6)
            p=(np.linalg.inv(base_camera)@ring)[:3,3];uv=K@p
            np.testing.assert_allclose(b['anchor_uv'],uv[:2]/uv[2]/[80,60],atol=1e-7)
            stats=training_statistics(marker)
            np.testing.assert_allclose(stats['pos']['mean'],np.mean([p[:3,3] for p in poses[:3]],axis=0),atol=1e-7)


if __name__=='__main__':unittest.main()
