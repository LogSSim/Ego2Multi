#!/usr/bin/env python3
"""Independent invariants for HumanEgo RGB/state10 -> absolute future ACT.

These checks deliberately use moving/nonidentity current poses and independent
future poses, so a delta encoder or anchor-based decoder cannot pass silently.
No perception models, images from later frames, robot SDK, or GPU are needed.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train_our_data_act_humanego_rgb_absolute as trainer
from act_rgb_absolute_policy import decode_absolute_actions


VARIANT = 'humanego_lama_virtual_gripper_v1'


def rotation(axis, angle):
    """Independent Rodrigues construction; no policy rotation helper reuse."""
    axis = np.asarray(axis,float)
    axis /= np.linalg.norm(axis)
    x,y,z = axis
    cross = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)*np.cos(angle) + (1-np.cos(angle))*np.outer(axis,axis) + np.sin(angle)*cross


def fixture(n=20):
    state = np.zeros((n,10),np.float32)
    future = np.zeros_like(state)
    for i in range(n):
        state[i,:3] = [.55+i*.003,-.42+i*.004,.11+i*.002]
        future[i,:3] = [.18+i*.008,.23-i*.005,.39+i*.003]
        observed_rotation = rotation([1,0,0],.8+i*.03) @ rotation([0,1,0],-.6)
        future_rotation = rotation([0,0,1],-.9+i*.07) @ rotation([1,0,0],.4)
        state[i,3:9] = observed_rotation[:,:2].reshape(6)
        future[i,3:9] = future_rotation[:,:2].reshape(6)
        state[i,9] = i%2
        future[i,9] = (i//3)%2
    rgb = np.broadcast_to(np.arange(n,dtype=np.uint8)[:,None,None,None],(n,2,3,3)).copy()
    return dict(name='episode_synthetic',rgb=rgb,state_action10=state,target_action10=future,
                valid=np.ones(n,bool),frame_index=np.arange(n),time_s=np.arange(n)/15.)


def config():
    return dict(horizon=8,sample_stride=1,max_delta_time_s=.10,state_dim=10,use_depth=False)


def description():
    return dict(target_version='nn_v5',current_state_causal=True,
                visual_preprocessing=dict(id=VARIANT,render_uses_future_target=False,
                    target_state_labels_modified=False,runtime_contract=dict(id=VARIANT,uses_future=False,uses_depth=False)))


def saved_episode(path,data):
    # allow_pickle=False will fail if any forbidden payload is deserialized.
    poison = np.array([object()],dtype=object)
    np.savez(path,**{key:data[key] for key in trainer.READ_FIELDS},
        metadata_json=json.dumps(description()),depth=poison,camera_state9=poison,
        camera_matrix=poison,T_base_zed=poison,T_flange_pinch_open=poison)


class AbsoluteHumanEgoTests(unittest.TestCase):
    def test_all_eight_future_labels_are_direct_absolute_and_anchor_independent(self):
        data = fixture()
        stats = trainer.absolute_normalization([data],config())
        sample = trainer.RGBAbsoluteEpisodeDataset([data],config(),stats)[0]
        truth = data['target_action10'][1:9]
        expected = truth.copy()
        expected[:,:3] = (truth[:,:3]-np.array(stats['pos_mean']))/np.array(stats['pos_std'])
        np.testing.assert_allclose(sample['target'].numpy(),expected,atol=3e-7,rtol=0)
        np.testing.assert_array_equal(sample['target'].numpy()[:,3:],truth[:,3:])
        # Both XYZ and SO(3) anchors change substantially, with frozen train stats.
        moved = copy.deepcopy(data)
        moved['state_action10'][0,:3] = [-4,5,6]
        moved['state_action10'][0,3:9] = rotation([1,1,1],2.1)[:,:2].reshape(6)
        moved['state_action10'][0,9] = 1-data['state_action10'][0,9]
        second = trainer.RGBAbsoluteEpisodeDataset([moved],config(),stats)[0]
        torch.testing.assert_close(sample['target'],second['target'],atol=0,rtol=0)
        self.assertFalse(torch.equal(sample['state'],second['state']))
        decoded = decode_absolute_actions(sample['target'].numpy(),stats)
        np.testing.assert_allclose(decoded,truth,atol=1e-7,rtol=0)
        # Explicitly show this is a nonidentity/noncommuting test configuration.
        observed = np.column_stack((data['state_action10'][0,3:9].reshape(3,2),[0,0,0]))
        observed[:,2] = np.cross(observed[:,0],observed[:,1])
        absolute = np.column_stack((truth[0,3:9].reshape(3,2),[0,0,0]))
        absolute[:,2] = np.cross(absolute[:,0],absolute[:,1])
        self.assertGreater(np.linalg.norm(observed.T@absolute-absolute),.5)

    def test_normalization_uses_only_valid_train_absolute_positions(self):
        train = fixture()
        train['valid'][-1] = False
        train['state_action10'][-1,:3] = 1e6
        train['target_action10'][-1,:3] = -1e6
        heldout = fixture(); heldout['target_action10'][:,:3] = 1e8
        original = copy.deepcopy(train)
        expected = np.concatenate([train[key][train['valid'],:3]
            for key in ('state_action10','target_action10')])
        stats = trainer.absolute_normalization([train],config())
        np.testing.assert_allclose(stats['pos_mean'],expected.mean(0),atol=1e-8,rtol=0)
        np.testing.assert_allclose(stats['pos_std'],np.maximum(expected.std(0),.01),atol=1e-8,rtol=0)
        self.assertFalse(any('delta' in key or 'camera' in key for key in stats))
        self.assertLess(max(abs(np.asarray(stats['pos_mean']))),1)
        self.assertFalse(np.allclose(stats['pos_mean'],trainer.absolute_normalization([train,heldout],config())['pos_mean']))
        for key in ('state_action10','target_action10'):
            np.testing.assert_array_equal(train[key],original[key])

    def test_current_model_input_has_no_future_observation_or_target_leak(self):
        data = fixture(); stats = trainer.absolute_normalization([data],config())
        first = trainer.RGBAbsoluteEpisodeDataset([data],config(),stats)[0]
        changed = copy.deepcopy(data)
        changed['rgb'][1:] = 255
        changed['state_action10'][1:,:3] = -100
        changed['target_action10'][1:,:3] += [2,3,4]
        changed['target_action10'][1:,3:9] = rotation([1,0,1],1.9)[:,:2].reshape(6)
        changed['target_action10'][1:,9] = 1-changed['target_action10'][1:,9]
        second = trainer.RGBAbsoluteEpisodeDataset([changed],config(),stats)[0]
        for key in ('rgb','state','hold'):
            torch.testing.assert_close(first[key],second[key],atol=0,rtol=0)
        self.assertFalse(torch.equal(first['target'],second['target']))
        self.assertEqual(first['state'].shape,(10,))
        self.assertEqual(first['rgb'].shape,(1,3,2,3))
        self.assertNotIn('anchor',first)

        class Spy:
            def __call__(self,*args,**kwargs):
                self.args,self.kwargs = args,kwargs
                return {}
        spy = Spy()
        trainer.forward_batch(spy,first,training=False)
        self.assertEqual(len(spy.args),2)
        self.assertIs(spy.args[0],first['rgb']); self.assertIs(spy.args[1],first['state'])
        self.assertEqual(spy.kwargs,{})
        trainer.forward_batch(spy,first,training=True)
        self.assertEqual(set(spy.kwargs),{'actions','real'})

    def test_reader_and_reference_audit_ignore_poison_depth_and_camera_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'episode_synthetic.npz'
            saved_episode(path,fixture())
            with np.load(path,allow_pickle=False) as archive:
                archive_type = type(archive)
            original_getitem = archive_type.__getitem__
            forbidden = {'depth','camera_state9','camera_matrix','T_base_zed','T_flange_pinch_open'}
            accessed = []
            def checked(archive,key):
                accessed.append(key)
                if key in forbidden:
                    raise AssertionError(f'Forbidden network payload access: {key}')
                return original_getitem(archive,key)
            with patch.object(archive_type,'__getitem__',checked):
                loaded = trainer.read_rgb_episode(path,[2,3],VARIANT)
                audit = trainer.verify_preprocessed_contract({path.stem:loaded},Path(directory))
            self.assertFalse(forbidden.intersection(accessed))
            self.assertTrue(audit['all_nonvisual_arrays_bitwise_preserved'])
            self.assertEqual(audit['action_encoding'],'absolute_base_flange')
            self.assertEqual(set(loaded)-set(trainer.READ_FIELDS),{'name','path','metadata'})

    def test_evaluation_denormalizes_direct_prediction_without_current_pose_composition(self):
        data = fixture(); stats = trainer.absolute_normalization([data],config())
        # A deliberately far-away, rotated current pose makes accidental anchor
        # addition or relative rotation composition visibly wrong.
        data['state_action10'][:,:3] += [10,-20,30]
        data['state_action10'][:,3:9] = rotation([1,1,0],2.4)[:,:2].reshape(6)
        dataset = trainer.RGBAbsoluteEpisodeDataset([data],config(),stats)
        class FakePolicy:
            def eval(self):
                return self
        def perfect(model,batch):
            return dict(actions=batch['target'],kl=torch.tensor(0.))
        with patch.object(trainer,'forward_batch',perfect):
            metrics,hold,arrays = trainer.evaluate(FakePolicy(),trainer.loader(dataset,4,0),stats,
                                                  torch.device('cpu'),return_arrays=True)
        truth = np.stack([data['target_action10'][frame+np.arange(1,9)] for _,frame in dataset.samples])
        np.testing.assert_allclose(arrays['pred_absolute'],truth,atol=1e-7,rtol=0)
        np.testing.assert_array_equal(arrays['pred_absolute'][...,3:],truth[...,3:])
        self.assertLess(metrics['all']['position_mm_max'],.001)
        self.assertEqual(metrics['all']['grasp']['accuracy'],1.)
        self.assertGreater(hold['all']['position_mm_mean'],10000)

    def test_windows_exclude_invalid_rows_and_time_gaps_without_padding(self):
        data = fixture(n=35); data['valid'][12] = False
        data['time_s'][25:] += 1
        stats = trainer.absolute_normalization([data],config())
        dataset = trainer.RGBAbsoluteEpisodeDataset([data],config(),stats)
        expected = []
        for frame in range(len(data['valid'])-8):
            section = slice(frame,frame+9)
            if data['valid'][section].all() and (np.diff(data['time_s'][section])<=.1).all():
                expected.append((0,frame))
        self.assertEqual(dataset.samples,expected)
        for i in range(len(dataset)):
            self.assertTrue(dataset[i]['real'].all())
            self.assertEqual(dataset[i]['target'].shape,(8,10))


if __name__ == '__main__':
    unittest.main(verbosity=2)
