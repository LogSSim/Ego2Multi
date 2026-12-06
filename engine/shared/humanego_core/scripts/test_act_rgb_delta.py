#!/usr/bin/env python3
"""Offline contract regression tests for RGB-only current-flange ACT deltas."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from act_delta_actions import (decode_delta_actions, encode_delta_actions,
                               matrix_to_rotation6, normalize_delta_actions,
                               rotation6_to_matrix)
from train_our_data_act_rgb_delta import (READ_FIELDS, RGBDeltaEpisodeDataset,
                                         delta_normalization, evaluate, loader,
                                         read_rgb_episode, verify_delta_contract)


def rotations(seed, shape):
    random = np.random.default_rng(seed).normal(size=(*shape, 3, 3))
    u, _, v = np.linalg.svd(random)
    result = u @ v
    correction = np.broadcast_to(np.eye(3), result.shape).copy()
    correction[..., 2, 2] = np.linalg.det(result)
    return u @ correction @ v


def example(n=18):
    state = np.zeros((n, 10), np.float32)
    state[:, :3] = np.arange(n)[:, None] * np.array([.003, -.007, .005])
    state[:, 3:9] = matrix_to_rotation6(rotations(23, (n,)))
    state[:, 9] = (np.arange(n) % 6 >= 3)
    target = state.copy()
    target[:, :3] += [.02, -.03, .04]
    target[:, 3:9] = matrix_to_rotation6(rotations(42, (n,)))
    return dict(name='synthetic', rgb=np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None], (n, 2, 3, 3)).copy(),
                state_action10=state, target_action10=target,
                frame_index=np.arange(n), time_s=np.arange(n) / 15.,
                valid=np.ones(n, bool))


def settings(**updates):
    return dict(horizon=3, sample_stride=1, max_delta_time_s=.10,
                state_dim=updates.pop('state_dim', 10), use_depth=False, **updates)


class DeltaActionTests(unittest.TestCase):
    def test_noncommuting_rotations_roundtrip_and_same_anchor(self):
        rng = np.random.default_rng(9)
        anchor = np.zeros((37, 10), np.float64)
        anchor[:, :3] = rng.normal(size=(37, 3))
        anchor[:, 3:9] = matrix_to_rotation6(rotations(17, (37,)))
        absolute = np.zeros((37, 8, 10), np.float64)
        absolute[..., :3] = rng.normal(size=(37, 8, 3))
        absolute[..., 3:9] = matrix_to_rotation6(rotations(18, (37, 8)))
        absolute[..., 9] = rng.normal(size=(37, 8))
        delta = encode_delta_actions(anchor, absolute)
        np.testing.assert_allclose(delta[..., :3], absolute[..., :3] - anchor[:, None, :3], atol=1e-13)
        expected = np.swapaxes(rotation6_to_matrix(anchor[:, 3:9]), -1, -2)[:, None] @ rotation6_to_matrix(absolute[..., 3:9])
        np.testing.assert_allclose(rotation6_to_matrix(delta[..., 3:9]), expected, atol=2e-14)
        np.testing.assert_allclose(decode_delta_actions(anchor, delta), absolute, atol=2e-14)
        # Changing the observation translates *each* horizon by the same amount.
        moved = anchor.copy()
        moved[:, :3] += [2., 3., -4.]
        np.testing.assert_allclose(decode_delta_actions(moved, delta)[..., :3], absolute[..., :3] + [2., 3., -4.], atol=2e-14)
        np.testing.assert_array_equal(delta[..., 9], absolute[..., 9])

    def test_identity_delta_and_degenerate_network_rotation(self):
        anchor = example(1)['state_action10'][0]
        repeated = np.broadcast_to(anchor, (8, 10)).copy()
        delta = encode_delta_actions(anchor, repeated)
        np.testing.assert_allclose(delta[:, :3], 0, atol=0)
        np.testing.assert_allclose(rotation6_to_matrix(delta[:, 3:9]), np.broadcast_to(np.eye(3), (8, 3, 3)), atol=1e-7)
        cases = np.array([[0, 0, 0, 0, 0, 0], [1, 1e20, 1, 1e20, 1, 1e20],
                          [1e300, 1e300, -1e300, -1e300, 1e300, 1e300]], np.float64)
        matrix = rotation6_to_matrix(cases)
        np.testing.assert_allclose(np.swapaxes(matrix, -1, -2) @ matrix,
                                   np.broadcast_to(np.eye(3), (len(cases), 3, 3)), atol=1e-14)
        np.testing.assert_allclose(np.linalg.det(matrix), 1, atol=1e-14)

    def test_rgb_reader_never_deserializes_depth_or_camera_extrinsics(self):
        data = example()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'episode_synthetic.npz'
            # These two payloads cannot be opened with allow_pickle=False.
            np.savez(path, **{key: data[key] for key in READ_FIELDS},
                     depth=np.array([object()], dtype=object),
                     camera_state9=np.array([object()], dtype=object),
                     metadata_json=json.dumps(dict(target_version='nn_v5', current_state_causal=True)))
            result = read_rgb_episode(path, [2, 3], 'nn_v5')
            self.assertNotIn('depth', result)
            self.assertNotIn('camera_state9', result)
            self.assertEqual(result['rgb'].shape, (18, 2, 3, 3))

    def test_causal_input_only_and_optional_pose_only_state(self):
        data, config = example(), settings()
        stats = delta_normalization([data], config)
        original = RGBDeltaEpisodeDataset([data], config, stats)[0]
        changed = copy.deepcopy(data)
        changed['rgb'][1:] = 255
        changed['state_action10'][1:, :3] = 1234.
        changed['target_action10'][1:, :3] += 2.
        mutated = RGBDeltaEpisodeDataset([changed], config, stats)[0]
        torch.testing.assert_close(original['state'], mutated['state'], atol=0, rtol=0)
        torch.testing.assert_close(original['rgb'], mutated['rgb'], atol=0, rtol=0)
        self.assertFalse(torch.equal(original['target'], mutated['target']))
        self.assertEqual(original['state'].shape, (10,))
        pose_only = RGBDeltaEpisodeDataset([data], settings(state_dim=9), stats)[0]
        self.assertEqual(pose_only['state'].shape, (9,))
        self.assertEqual(pose_only['anchor'].shape, (10,))
        self.assertNotIn('depth', original)

    def test_normalization_uses_only_train_valid_future_windows(self):
        train, config = example(), settings()
        train['valid'][5] = False
        train['frame_index'][12:] += 1
        train['time_s'][15:] += 1.
        stats = delta_normalization([train], config)
        expected = []
        for start in range(len(train['valid']) - config['horizon']):
            segment = slice(start, start + config['horizon'] + 1)
            if (train['valid'][segment].all() and
                    (np.diff(train['frame_index'][segment]) == 1).all() and
                    (np.diff(train['time_s'][segment]) <= .10).all()):
                expected.extend(train['target_action10'][start + 1:start + 4, :3] - train['state_action10'][start, :3])
        expected = np.asarray(expected, np.float64)
        np.testing.assert_allclose(stats['delta_pos_mean'], expected.mean(0), atol=0)
        np.testing.assert_allclose(stats['delta_pos_std'], np.maximum(expected.std(0), .01), atol=0)
        self.assertEqual(stats['delta_future_samples'], len(expected))
        holdout = copy.deepcopy(train)
        holdout['state_action10'][:, :3] = 1e6
        # A separate held-out dataset cannot mutate train-only stats.
        RGBDeltaEpisodeDataset([holdout], config, stats)
        self.assertEqual(stats, delta_normalization([train], config))

    def test_evaluation_decodes_before_metrics_and_preserves_plot_schema(self):
        data, config = example(), settings()
        stats = delta_normalization([data], config)
        dataset = RGBDeltaEpisodeDataset([data], config, stats)
        report = verify_delta_contract({'train': dataset}, stats)
        self.assertTrue(report['passed'])

        class FakePolicy:
            config = settings()
            def eval(self):
                return self

        def perfect_prediction(model, batch):
            return dict(actions=batch['target'], kl=torch.tensor(0.))

        with patch('train_our_data_act_rgb_delta.forward_batch', perfect_prediction):
            metric, hold, arrays = evaluate(FakePolicy(), loader(dataset, 4, 0), stats,
                                           torch.device('cpu'), return_arrays=True)
        self.assertLess(metric['all']['position_mm_max'], .001)
        self.assertGreater(hold['all']['position_mm_mean'], 10.)
        self.assertEqual(metric['all']['grasp']['accuracy'], 1.)
        restored = arrays['target'][..., :3] * np.asarray(stats['pos_std']) + np.asarray(stats['pos_mean'])
        np.testing.assert_allclose(restored, arrays['target_absolute'][..., :3], atol=3e-8)
        np.testing.assert_allclose(arrays['pred_absolute'], arrays['target_absolute'], atol=2e-7)
        np.testing.assert_allclose(arrays['hold_absolute'], np.broadcast_to(arrays['anchor'][:, None], arrays['hold_absolute'].shape), atol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
