#!/usr/bin/env python3
"""CPU regression checks for the processed-shard merge and its rejection gates."""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import merge_humanego_rgb_shards as merge
from preprocess.HumanEgoZED import UNCHANGED_FIELDS, array_sha, sha, write_json


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='humanego-merge-test-')
        self.root = Path(self.temporary.name)
        self.source = self.root/'original_episodes'
        self.source.mkdir()
        self.shards = [self.root/'shard0',self.root/'shard1']
        self.output = self.root/'merged'
        self.names = ['episode_test_00','episode_test_01']
        frozen = self.root/'frozen_source.py'
        frozen.write_text('# frozen synthetic test fixture\n')
        self.manifest = [dict(path=str(frozen),sha256=sha(frozen),bytes=frozen.stat().st_size)]
        code_sha = hashlib.sha256(json.dumps(self.manifest,sort_keys=True).encode()).hexdigest()
        contract = dict(id=merge.IDENTIFIER,uses_future=False,uses_depth=False,config={},provenance={})
        split = dict(train=self.names[:1],validation=self.names[1:],test=[])
        for episode,(name,shard) in enumerate(zip(self.names,self.shards)):
            (shard/'episodes').mkdir(parents=True)
            (shard/'diagnostics').mkdir()
            (shard/'comparisons'/name).mkdir(parents=True)
            n,h,w = 8,18,32
            rgb = np.full((n,h,w,3),30+episode,np.uint8)
            state = np.tile(np.array([.1,.2,.3,1,0,0,1,0,0,0],np.float32),(n,1))
            target = state.copy(); target[:,:3] += .01
            base = dict(rgb=rgb,depth=np.zeros((n,h,w),np.float32),
                state_action10=state,target_action10=target,camera_state9=np.zeros((n,9),np.float32),
                frame_index=np.arange(n),time_s=np.arange(n)/15,zed_image_timestamp_ns=np.arange(n),
                valid=np.ones(n,bool),state_valid=np.ones(n,bool),target_valid=np.ones(n,bool),
                camera_matrix=np.eye(3),original_camera_matrix=np.eye(3),T_base_zed=np.eye(4),
                T_flange_pinch_open=np.eye(4),metadata_json=np.array(json.dumps(dict(
                    target_version='nn_v5',current_state_causal=True,state_uses_future_frames=False))))
            original_path = self.source/(name+'.npz')
            np.savez_compressed(original_path,**base)
            out = {k:v for k,v in base.items() if k != 'depth'}
            rendered = rgb.copy(); rendered[:,0,0] = 150
            mask = np.zeros((n,h,w),np.uint8); mask[:,0,0] = 255
            protected = np.zeros_like(mask); protected[:,-1,-1] = 255
            out.update(rgb=rendered,arm_removal_mask=mask,protected_object_mask=protected,
                metadata_json=np.array(json.dumps(dict(target_version='nn_v5',current_state_causal=True,
                    state_uses_future_frames=False,visual_preprocessing=dict(id=merge.IDENTIFIER,
                    runtime_contract=contract,source_code_manifest_sha256=code_sha,
                    source_prepared_sha256=sha(original_path),source_rgb_sha256=array_sha(rgb),
                    render_uses_future_target=False,target_state_labels_modified=False,depth_deserialized=False)))))
            processed_path = shard/'episodes'/(name+'.npz')
            np.savez_compressed(processed_path,**out)
            video_path = shard/'comparisons'/(name+'.mp4')
            writer = cv2.VideoWriter(str(video_path),cv2.VideoWriter_fourcc(*'mp4v'),15.,(w*2,h*2))
            self.assertTrue(writer.isOpened())
            for i in range(n):
                writer.write(cv2.resize(rgb[i],(w*2,h*2)))
            writer.release()
            for i in (0,n-1):
                cv2.imwrite(str(shard/'comparisons'/name/f'{i:06d}.png'),rgb[i])
            row = dict(episode=name,frames=n,prepared_path=str(processed_path),
                source_sha256=sha(original_path),output_sha256=sha(processed_path),
                source_rgb_sha256=array_sha(rgb),output_rgb_sha256=array_sha(rendered),
                preserved_payload_sha256={k:array_sha(base[k]) for k in UNCHANGED_FIELDS},
                no_mask_frame_rows=[],large_mask_frame_rows=[],object_protection_missing_frame_rows=[],
                virtual_gripper_not_rendered_frame_rows=[],comparison_video=str(video_path),
                comparison_png_rows=[0,n-1])
            frames = [dict(frame_row=i,frame_index=i,time_s=float(base['time_s'][i]),
                protected_object_pixels_exactly_unchanged=True,engine=dict(
                    protected_object_pixels_unchanged=True,outside_mask_unchanged=True,
                    mask_pixels=1,protected_object_pixels=1)) for i in range(n)]
            write_json(shard/'diagnostics'/(name+'.json'),dict(status='passed',source_sha256=row['source_sha256'],
                output_sha256=row['output_sha256'],summary=row,frames=frames))
            report = dict(status='passed',identifier=merge.IDENTIFIER,runtime_contract=contract,
                source_manifest=self.manifest,depth_arrays_deserialized=False,source_root=str(self.source),
                all_labels_current_state_timestamps_validity_bitwise_equal=True,
                source_code_manifest_sha256=code_sha,episodes_count=1,frames_total=n,episodes=[row])
            qa = dict(status='passed',identifier=merge.IDENTIFIER,runtime_contract=contract,
                source_manifest=self.manifest,depth_arrays_deserialized=False,episodes_count=1,frames_total=n,
                all_episode_payloads_bitwise_verified=True,all_rgb_arrays_saved_and_reread_exact=True,
                all_comparison_videos_fully_decoded=True,labels_and_state_never_modified=True,
                future_labels_never_passed_to_visual_engine=True,
                protected_object_pixels_all_frames_exactly_unchanged=True)
            for filename,value in [('preparation_report.json',report),('contract_qa.json',qa),
                                   ('runtime_contract.json',contract),('source_manifest.json',self.manifest),
                                   ('split.json',split)]:
                write_json(shard/filename,value)

    def tearDown(self):
        self.temporary.cleanup()

    def arguments(self,verify_only=False):
        return argparse.Namespace(shards=self.shards,output=self.output,expected_episodes=2,
                                  expected_frames=16,verify_only=verify_only)

    def run_merge(self,verify_only=False):
        # Synthetic fixtures have no models; production CLI always checks the
        # actual cached models. Every file/array/video QA path is exercised.
        with patch.object(merge,'verify_model_manifest',return_value={'fixture':True}),contextlib.redirect_stdout(io.StringIO()):
            return merge.run(self.arguments(verify_only))

    def test_full_merge_retry_and_no_depth_deserialization(self):
        with np.load(self.source/(self.names[0]+'.npz')) as archive:
            archive_type = type(archive)
        original_getitem = archive_type.__getitem__
        accessed = []
        def checked(archive,key):
            accessed.append(key)
            if key == 'depth':
                raise AssertionError('Depth must never be deserialized')
            return original_getitem(archive,key)
        with patch.object(archive_type,'__getitem__',checked):
            result = self.run_merge()
            second = self.run_merge()
        self.assertEqual(result['status'],'passed')
        self.assertEqual(second['episodes_count'],2)
        self.assertNotIn('depth',accessed)
        self.assertEqual(second['transfer_methods']['reused'],8)
        for shard,name in zip(self.shards,self.names):
            self.assertEqual((shard/'episodes'/(name+'.npz')).stat().st_ino,
                             (self.output/'episodes'/(name+'.npz')).stat().st_ino)
            row = merge.load_json(self.output/'diagnostics'/(name+'.json'))['summary']
            self.assertEqual(row['prepared_path'],str(self.output/'episodes'/(name+'.npz')))

    def test_verify_only_writes_nothing(self):
        self.assertEqual(self.run_merge(True)['status'],'passed')
        self.assertFalse(self.output.exists())

    def test_source_code_change_rejected(self):
        Path(self.manifest[0]['path']).write_text('# changed fixture\n')
        with self.assertRaisesRegex(ValueError,'source changed'):
            self.run_merge()

    def test_overlapping_episode_rejected(self):
        path = self.shards[1]/'preparation_report.json'
        report = merge.load_json(path)
        report['episodes'][0]['episode'] = self.names[0]
        write_json(path,report)
        with self.assertRaisesRegex(ValueError,'overlap'):
            self.run_merge()

    def test_processed_payload_tamper_rejected(self):
        path = self.shards[0]/'episodes'/(self.names[0]+'.npz')
        with np.load(path) as archive:
            data = {k:archive[k] for k in archive.files}
        data['target_action10'][0,0] += 1
        np.savez_compressed(path,**data)
        with self.assertRaisesRegex(ValueError,'Processed episode changed'):
            self.run_merge()

    def test_failed_protected_pixel_gate_rejected(self):
        path = self.shards[0]/'diagnostics'/(self.names[0]+'.json')
        diagnostics = merge.load_json(path)
        diagnostics['frames'][3]['engine']['protected_object_pixels_unchanged'] = False
        write_json(path,diagnostics)
        with self.assertRaisesRegex(ValueError,'Protected/outside pixel QA failed'):
            self.run_merge()


if __name__ == '__main__':
    unittest.main()
