#!/usr/bin/env python3
"""Offline invariants for HumanEgo visual alignment without changing ACT labels."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train_our_data_act_humanego_rgb as aligned
import train_our_data_act_rgb_delta as baseline
from test_act_rgb_delta import example, settings


VARIANT = 'humanego_lama_virtual_gripper_v1'
CONTRACT = dict(id=VARIANT, render_pose_source='state_action10[t]',
                render_uses_future_frames=False,
                deployment='remove robot arm and render same virtual gripper')


def metadata():
    return dict(target_version='nn_v5', current_state_causal=True,
                visual_preprocessing=dict(id=VARIANT, runtime_contract=copy.deepcopy(CONTRACT),
                                          render_uses_future_target=False,
                                          target_state_labels_modified=False))


def save_episode(path, data, description=None, poison=False):
    arrays = {key: data[key] for key in aligned.READ_FIELDS}
    if poison:
        arrays.update(depth=np.array([object()], dtype=object),
                      camera_state9=np.array([object()], dtype=object))
    np.savez(path, **arrays, metadata_json=json.dumps(metadata() if description is None else description))


class AlignedRGBTests(unittest.TestCase):
    def test_reader_ignores_depth_and_extrinsics_and_requires_visual_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'episode_synthetic.npz'
            save_episode(path, example(), poison=True)
            result = aligned.read_rgb_episode(path, [2, 3], VARIANT)
            self.assertNotIn('depth', result)
            self.assertNotIn('camera_state9', result)
            self.assertEqual(result['metadata']['visual_preprocessing']['runtime_contract'], CONTRACT)
            description = metadata()
            description['visual_preprocessing']['id'] = 'raw_rgb'
            save_episode(path, example(), description)
            with self.assertRaisesRegex(ValueError, 'visual preprocessing does not match'):
                aligned.read_rgb_episode(path, [2, 3], VARIANT)
            description = metadata()
            description['visual_preprocessing'].pop('runtime_contract')
            save_episode(path, example(), description)
            with self.assertRaisesRegex(ValueError, 'runtime_contract'):
                aligned.read_rgb_episode(path, [2, 3], VARIANT)
            description = metadata()
            description['visual_preprocessing']['render_uses_future_target'] = True
            save_episode(path, example(), description)
            with self.assertRaisesRegex(ValueError, 'never render a future target'):
                aligned.read_rgb_episode(path, [2, 3], VARIANT)

    def test_ablation_preserves_every_nonvisual_array_bitwise(self):
        data = example()
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            reference, transformed = base / 'reference', base / 'transformed'
            reference.mkdir(); transformed.mkdir()
            path = reference / 'episode_synthetic.npz'
            save_episode(path, data, poison=True)
            changed = copy.deepcopy(data)
            changed['rgb'][:] = 255
            aligned_path = transformed / path.name
            save_episode(aligned_path, changed, poison=True)
            loaded = aligned.read_rgb_episode(aligned_path, [2, 3], VARIANT)
            report = aligned.verify_preprocessed_contract({path.stem: loaded}, reference)
            self.assertTrue(report['all_nonvisual_arrays_bitwise_preserved'])
            for field in ('state_action10', 'target_action10', 'time_s', 'frame_index', 'valid'):
                bad = copy.deepcopy(loaded)
                bad[field].flat[0] = not bad[field].flat[0] if field == 'valid' else bad[field].flat[0] + 1
                with self.assertRaisesRegex(ValueError, f'changed {field}'):
                    aligned.verify_preprocessed_contract({path.stem: bad}, reference)

    def test_shared_contract_and_episode_identity_required(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory)
            episodes = {}
            for index in (1, 2):
                path = reference / f'episode_{index}.npz'
                save_episode(path, example())
                episodes[path.stem] = aligned.read_rgb_episode(path, [2, 3], VARIANT)
            aligned.verify_preprocessed_contract(episodes, reference)
            episodes['episode_2']['metadata']['visual_preprocessing']['runtime_contract']['different'] = True
            with self.assertRaisesRegex(ValueError, 'share one visual runtime contract'):
                aligned.verify_preprocessed_contract(episodes, reference)
            episodes.pop('episode_2')
            with self.assertRaisesRegex(ValueError, 'episode sets differ'):
                aligned.verify_preprocessed_contract(episodes, reference)

    def test_delta_targets_normalization_and_inputs_match_previous_run(self):
        data, config = example(), settings()
        stats = aligned.delta_normalization([data], config)
        self.assertEqual(stats, baseline.delta_normalization([data], config))
        clean = copy.deepcopy(data)
        clean['rgb'][:] = 128
        a = aligned.RGBDeltaEpisodeDataset([clean], config, stats)
        b = baseline.RGBDeltaEpisodeDataset([data], config, stats)
        self.assertEqual(a.samples, b.samples)
        for i in range(len(a)):
            left, right = a[i], b[i]
            for key in left.keys() - {'rgb'}:
                torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
            self.assertFalse(torch.equal(left['rgb'], right['rgb']))
        # Future images, states, and labels never enter the current input.
        changed = copy.deepcopy(clean)
        changed['rgb'][1:] = 255
        changed['state_action10'][1:, :3] = 1234.
        changed['target_action10'][1:, :3] += 2.
        future_changed = aligned.RGBDeltaEpisodeDataset([changed], config, stats)[0]
        for key in ('rgb', 'state', 'anchor', 'hold'):
            torch.testing.assert_close(a[0][key], future_changed[key], atol=0, rtol=0)
        self.assertFalse(torch.equal(a[0]['target'], future_changed['target']))

    def test_evaluation_is_still_decoded_absolute(self):
        data, config = example(), settings()
        stats = aligned.delta_normalization([data], config)
        dataset = aligned.RGBDeltaEpisodeDataset([data], config, stats)
        self.assertTrue(aligned.verify_delta_contract({'train': dataset}, stats)['passed'])

        class FakePolicy:
            config = settings()
            def eval(self):
                return self

        def perfect(model, batch):
            return dict(actions=batch['target'], kl=torch.tensor(0.))

        with patch.object(aligned, 'forward_batch', perfect):
            metrics, hold, arrays = aligned.evaluate(FakePolicy(), aligned.loader(dataset, 4, 0),
                                                    stats, torch.device('cpu'), return_arrays=True)
        self.assertLess(metrics['all']['position_mm_max'], .001)
        self.assertEqual(metrics['all']['grasp']['accuracy'], 1.)
        self.assertGreater(hold['all']['position_mm_mean'], 10.)
        np.testing.assert_allclose(arrays['pred_absolute'], arrays['target_absolute'], atol=2e-7)


if __name__ == '__main__':
    unittest.main(verbosity=2)
