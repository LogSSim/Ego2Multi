"""Check geometry, current-row conditioning, and missing-observation semantics."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from extract_skill_marker_conditions import ObjectPositionEstimator, ring_center_on_marker_plane
from train_skill_marker_ours import RGBEpisodeDataset, normalization
from sync_our_data_act_swanlab import cloud_config


def demonstration():
    n=24
    action=np.zeros((n,10),np.float32)
    action[:,3:9]=np.eye(3)[:,:2].reshape(6)
    action[:,0]=np.arange(n)*.01
    camera=np.tile(np.r_[np.zeros(3),np.eye(3)[:,:2].reshape(6)],(n,2)).astype(np.float32)
    return dict(name='test',valid=np.ones(n,bool),frame_index=np.arange(n),time_s=np.arange(n)/15,
        state_action10=action,target_action10=action.copy(),camera_state9=camera,
        rgb=np.zeros((n,2,6,8,3),np.uint8),depth=np.ones((n,2,6,8),np.float32),
        object_position6=np.broadcast_to([.1,.2,.3,.4,.5,0],(n,6)).copy().astype(np.float32),
        object_valid2=np.ones((n,2),bool))


class Conditions(unittest.TestCase):
    def test_ring_projection_with_rotated_translated_camera(self):
        K=np.array([[800.,0,640],[0,810,360],[0,0,1]])
        T=np.eye(4)
        T[:3,:3]=Rotation.from_euler('xyz',[160,12,-18],degrees=True).as_matrix()
        T[:3,3]=[.15,-.1,1.]
        for marker in ([.1,-.2,0],[-.2,.13,0]):
            camera=T[:3,:3]@marker+T[:3,3]
            pixel=K@camera
            np.testing.assert_allclose(ring_center_on_marker_plane(pixel[:2]/pixel[2],K,T),camera,atol=1e-10)

    def test_ring_parallel_or_behind_camera_is_invalid(self):
        K=np.eye(3);T=np.eye(4);T[2,3]=-1
        with self.assertRaises(ValueError):ring_center_on_marker_plane([0,0],K,T)
        T[:3,:3]=Rotation.from_euler('y',90,degrees=True).as_matrix()
        with self.assertRaises(ValueError):ring_center_on_marker_plane([0,0],K,T)

    def test_missing_marker_does_not_invoke_detector_or_hold_objects(self):
        estimator=ObjectPositionEstimator.__new__(ObjectPositionEstimator)
        positions,flags,_,_=estimator.estimate(None,None,None,np.full((4,4),np.nan))
        self.assertFalse(flags.any())
        np.testing.assert_array_equal(positions,np.zeros(6))

    def test_statistics_ignore_invalid_object_values_and_invalid_actions(self):
        episode=demonstration()
        episode['object_position6'][0,:3]=10000
        episode['object_valid2'][0,0]=False
        episode['object_position6'][1]=20000
        episode['valid'][1]=False
        stats=normalization([episode])
        np.testing.assert_allclose(stats['object_mean'],[.1,.2,.3,.4,.5,0],atol=1e-6)
        self.assertEqual(stats['object_valid_train_counts'],[22,23])

    def test_only_current_positions_enter_input_future_positions_cannot_leak(self):
        original=demonstration();stats=normalization([original])
        config=dict(horizon=8,sample_stride=1,max_delta_time_s=.1,use_depth=True)
        baseline=RGBEpisodeDataset([original],config,stats)[0]
        changed=deepcopy(original)
        changed['object_position6'][1:]=1e6
        changed['object_valid2'][1:]=False
        comparison=RGBEpisodeDataset([changed],config,stats)[0]
        np.testing.assert_array_equal(baseline['state'],comparison['state'])
        np.testing.assert_array_equal(baseline['target'],comparison['target'])
        changed['object_position6'][0,:3]=[.4,.5,.6]
        current=RGBEpisodeDataset([changed],config,stats)[0]
        self.assertEqual(tuple(current['state'].shape),(36,))
        self.assertGreater(float((current['state'][28:31]-baseline['state'][28:31]).abs().sum()),1)
        np.testing.assert_array_equal(current['state'][:28],baseline['state'][:28])

    def test_missing_position_is_normalized_zero_with_separate_validity(self):
        episode=demonstration();stats=normalization([episode])
        episode['object_valid2'][0]=[False,True]
        episode['object_position6'][0,:3]=10000
        item=RGBEpisodeDataset([episode],dict(horizon=8,sample_stride=1,max_delta_time_s=.1,use_depth=True),stats)[0]
        np.testing.assert_array_equal(item['state'][28:31],np.zeros(3))
        np.testing.assert_array_equal(item['state'][34:36],[0,1])

    def test_unresolved_action_frame_splits_future_windows(self):
        episode=demonstration();stats=normalization([episode]);episode['valid'][10]=False
        dataset=RGBEpisodeDataset([episode],dict(horizon=8,sample_stride=1,max_delta_time_s=.1,use_depth=True),stats)
        for _,frame in dataset.samples:self.assertNotIn(10,range(frame,frame+9))

    def test_swanlab_records_marker_and_base_actions_with_object_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'dataset.json').write_text(json.dumps({k:dict(episodes=n,frames=n*100,windows=n*90)
                for k,n in [('train',48),('validation',1),('test',1)]}))
            for marker in (True,False):
                source=dict(dataset_variant='skill_marker_ours_targets_v1' if marker else 'skill_fix_robot_ours_targets_v1',
                    output_reference_frame='desk_marker' if marker else 'robot_base',current_state='offline ours demonstration',
                    visual_input='ours current RGB',state_dim=36,image_size=[180,320],horizon=8,
                    use_depth=True,camera_names=['head_left','head_right'] if marker else ['fix_left','fix_right'],
                    batch_size=64,epochs=2000)
                (root/'config.json').write_text(json.dumps(source));config=cloud_config(root)
                self.assertIn('validity2',config['input_schema']['state_fields'])
                self.assertFalse(config['normal_labels_only'])
                self.assertIn('marker grasp centre' if marker else 'robot-base flange',config['output_schema']['fields'])
                self.assertEqual(config['training_schedule']['target_steps'],2000)


if __name__=='__main__':unittest.main()
